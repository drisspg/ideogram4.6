"""Compare fused versus eager torchao activation packing on Spark denoiser shapes.

  .venv/bin/python examples/bench_native_quant.py --run --gemm
  .venv/bin/python examples/bench_native_quant.py --run --inputs /path/to/captures

Without captures the inputs are seeded synthetic BF16, not checkpoint activations.
For replay, save one BF16 tensor per shape as M1302_K4608.pt, etc. --gemm adds
one native MLP up/down projection with a fixed synthetic prepacked weight.
Each JSON line reports warm, eager, fixed-input CUDA event intervals (not CUDA
graphs). Samples include host dispatch gaps, packing, swizzling and, for NVFP4,
the dynamic global scale. Weight setup, correctness, H2D and compilation are
excluded. Byte counts are tensor payloads, not measured DRAM traffic.
"""

import argparse
import json
from collections.abc import Callable
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median
from typing import NamedTuple

import torch


class Operand(NamedTuple):
  data: torch.Tensor
  scales: torch.Tensor
  global_scale: torch.Tensor | None

  def payload(self) -> dict[str, int]:
    return {
      "data": self.data.nbytes,
      "blocked_scales": self.scales.nbytes,
      "global_scale": 0 if self.global_scale is None else self.global_scale.nbytes,
    }


def eager_packer(mode: str) -> Callable[[torch.Tensor], Operand]:
  from torchao.prototype.mx_formats.config import ScaleCalculationMode
  from torchao.prototype.mx_formats.mx_tensor import to_mx
  from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor

  from ideogram4.low_precision import _nvfp4_scale

  def mx(x: torch.Tensor) -> Operand:
    scales, data = to_mx(
      x, torch.float8_e4m3fn, 32, ScaleCalculationMode.RCEIL, is_swizzled_scales=True
    )
    return Operand(data, scales, None)

  def nv(x: torch.Tensor) -> Operand:
    global_scale = _nvfp4_scale(x)
    ref = NVFP4Tensor.to_nvfp4(
      x, per_tensor_scale=global_scale, is_swizzled_scales=True
    )
    return Operand(ref.qdata.view(torch.float4_e2m1fn_x2), ref.scale, global_scale)

  return mx if mode == "mxfp8" else nv


def identical(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
  if actual.shape != expected.shape or actual.dtype != expected.dtype:
    raise AssertionError(
      f"{name}: incompatible shape/dtype {actual.shape} {actual.dtype} vs {expected.shape} {expected.dtype}"
    )
  a, b = actual.view(torch.uint8), expected.view(torch.uint8)
  if not torch.equal(a, b):
    raise AssertionError(
      f"{name}: {torch.count_nonzero(a != b).item()}/{b.numel()} bytes differ from eager torchao"
    )


def paired_samples(
  eager: Callable[[], object], fused: Callable[[], object], rounds: int
) -> dict[str, list[float]]:
  cases = [("torchao_eager", eager), ("fused", fused)]
  samples: dict[str, list[float]] = {name: [] for name, _ in cases}
  start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
  for _, fn in cases:
    fn()
  torch.cuda.synchronize()
  start.record()
  end.record()
  end.synchronize()
  for i in range(rounds):
    for name, fn in cases if i % 2 == 0 else reversed(cases):
      start.record()
      fn()
      end.record()
      end.synchronize()
      samples[name].append(1000 * start.elapsed_time(end))
  return samples


def measure(x: torch.Tensor, mode: str, rounds: int, gemm: bool) -> None:
  from ideogram4.low_precision import _NativeBlockLinear, _native_packer

  fused_pack, eager_pack = _native_packer(mode), eager_packer(mode)
  fused, eager = partial(fused_pack, x), partial(eager_pack, x)
  ref, got = eager(), Operand(*fused())
  identical(got.data, ref.data, "quantized data")
  identical(got.scales, ref.scales, "blocked scales including padding")
  if got.global_scale is not None:
    assert ref.global_scale is not None
    identical(
      got.global_scale.reshape(1), ref.global_scale.reshape(1), "per-tensor scale"
    )

  m, k = x.shape
  row = {
    "mode": mode,
    "M": m,
    "K": k,
    "input_bytes": x.nbytes,
    "activation_bytes": got.payload(),
  }

  def emit(phase: str, samples: dict[str, list[float]]) -> None:
    p50 = {name: median(values) for name, values in samples.items()}
    print(
      json.dumps(
        {
          **row,
          "phase": phase,
          "samples_us": samples,
          "p50_us": p50,
          "eager_over_fused": p50["torchao_eager"] / p50["fused"],
        }
      ),
      flush=True,
    )

  emit("quantize", paired_samples(eager, fused, rounds))
  if not gemm:
    return
  n = 12288 if k == 4608 else 4608
  source = torch.nn.Linear(k, n, bias=False, device=x.device, dtype=x.dtype)
  fused_layer = _NativeBlockLinear(source, fused_pack)
  eager_layer = _NativeBlockLinear(source, eager_pack)
  eager_proj, fused_proj = partial(eager_layer, x), partial(fused_layer, x)
  y = eager_proj()
  if not torch.isfinite(y).all().item():
    raise AssertionError("non-finite projection output")
  identical(fused_proj(), y, "projection output")
  weight = Operand(
    fused_layer.qdata, fused_layer.block_scales, fused_layer.tensor_scale
  )
  row.update(N=n, weight_bytes=weight.payload(), output_bytes=y.nbytes)
  emit("quantize+gemm", paired_samples(eager_proj, fused_proj, rounds))


@torch.inference_mode()
def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument(
    "--run", action="store_true", help="enable GPU allocation and timing"
  )
  parser.add_argument(
    "--gemm", action="store_true", help="also time pack + native scaled GEMM"
  )
  parser.add_argument(
    "--mode", nargs="+", choices=["nvfp4", "mxfp8"], default=["nvfp4", "mxfp8"]
  )
  parser.add_argument(
    "--tokens", nargs="+", type=int, choices=[1302, 6422], default=[1302, 6422]
  )
  parser.add_argument(
    "--width", nargs="+", type=int, choices=[4608, 12288], default=[4608, 12288]
  )
  parser.add_argument("--rounds", type=int, default=5)
  parser.add_argument(
    "--inputs", type=Path, help="directory with saved BF16 denoiser activation tensors"
  )
  args = parser.parse_args()
  if not args.run:
    parser.print_help()
    return
  if args.rounds < 1:
    parser.error("--rounds must be positive")
  if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
    parser.error("requires NVIDIA GB10 (SM121)")
  print(
    json.dumps(
      {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "torchao": version("torchao"),
        "triton": version("triton"),
        "input": str(args.inputs) if args.inputs else "synthetic_randn",
        "activation_seed": 0,
        "weight_seed": 1,
        "timing": "eager fixed-input CUDA events; alternating AB/BA",
      }
    ),
    flush=True,
  )
  for m in args.tokens:
    for k in args.width:
      torch.manual_seed(0)
      if args.inputs:
        filename = args.inputs / f"M{m}_K{k}.pt"
        x = torch.load(filename, weights_only=True, map_location="cpu")
        if x.shape not in ((m, k), (1, m, k)) or x.dtype != torch.bfloat16:
          parser.error(f"{filename}: expected BF16 [{m},{k}] or [1,{m},{k}]")
        x = x.reshape(m, k).to("cuda").contiguous()
      else:
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
      for mode in args.mode:
        torch.manual_seed(1)
        measure(x, mode, args.rounds, args.gemm)


if __name__ == "__main__":
  main()
