"""Calibrate GB10 streaming copy and dense GEMMs, then isolate native projections.

Run under a GPU reservation: .venv/bin/python examples/bench_spark_roofline.py --run
Use --mx-up-ab to test shape alternatives, or --trace to record GEMM kernel names.
Fixed-pointer CUDA graph replay (not cold DRAM), default clocks, seeded synthetic
BF16 uniform [-1, 1]. Byte rates count named tensor passes, not hardware traffic.
"""

import argparse
import json
from collections.abc import Callable
from functools import partial
from statistics import median
from typing import NamedTuple

import torch
import torch.nn.functional as F

SAMPLES = 3
REPLAYS = 6


class Stage(NamedTuple):
  name: str
  fn: Callable[[], object]
  algorithmic_bytes: int
  useful_flops: int = 0
  gemm_flops: int = 0


def emit(**row: object) -> None:
  print(json.dumps(row), flush=True)


def measure(stages: list[Stage], **labels: object) -> None:
  """Warm each callable; measure replay only, rotating stage order each round."""
  graphs = []
  for stage in stages:
    for _ in range(3):
      stage.fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
      stage.fn()
    for _ in range(3):
      graph.replay()
    graphs.append(graph)
  torch.cuda.synchronize()

  start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
  elapsed: list[list[float]] = [[] for _ in stages]
  for rnd in range(SAMPLES):
    for j in range(len(stages)):
      i = (j + rnd) % len(stages)
      start.record()
      for _ in range(REPLAYS):
        graphs[i].replay()
      end.record()
      end.synchronize()
      elapsed[i].append(start.elapsed_time(end) * 1000 / REPLAYS)
  for stage, times in zip(stages, elapsed, strict=True):
    us = median(times)
    emit(
      **labels,
      stage=stage.name,
      p50_us=round(us, 3),
      samples_us=[round(t, 3) for t in times],
      algorithmic_bytes=stage.algorithmic_bytes,
      algorithmic_GBs=round(stage.algorithmic_bytes / us / 1e3, 3),
      **(
        dict(
          useful_flops=stage.useful_flops,
          useful_TFLOPs=round(stage.useful_flops / us / 1e6, 3),
          gemm_flops=stage.gemm_flops or stage.useful_flops,
        )
        if stage.useful_flops
        else {}
      ),
    )


def uniform(rows: int, cols: int) -> torch.Tensor:
  return torch.empty(rows, cols, device="cuda", dtype=torch.bfloat16).uniform_(-1, 1)


def bandwidth() -> None:
  # Exceeds L2 even for a single surface. First touch is outside timing.
  src = uniform(8192, 16384)
  dst = torch.empty_like(src)
  measure(
    [Stage("device_copy_read_plus_write", partial(dst.copy_, src), 2 * src.nbytes)],
    payload_bytes=src.nbytes,
  )


def verify_kernel(fn: Callable[[], object], **labels: object) -> None:
  fn()
  torch.cuda.synchronize()
  with torch.profiler.profile(
    activities=[
      torch.profiler.ProfilerActivity.CPU,
      torch.profiler.ProfilerActivity.CUDA,
    ]
  ) as profile:
    fn()
    torch.cuda.synchronize()
  kernels = sorted(
    {
      e.name
      for e in profile.events()
      if e.device_type == torch.autograd.DeviceType.CUDA
    }
  )
  if not kernels:
    raise RuntimeError(f"No CUDA kernel events for {labels}")
  emit(**labels, kernels=kernels)


def compute_roofs(mode: str, trace: bool) -> None:
  from ideogram4.low_precision import _native_packer

  for d in (4096, 8192):
    a, b = uniform(d, d), uniform(d, d)
    bytes_in = a.nbytes + b.nbytes
    if mode == "bf16":
      gemm = partial(torch.mm, a, b.t())
    elif mode == "fp8_row":
      a8, b8 = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn)
      sa = torch.ones((d, 1), dtype=torch.float32, device=a.device)
      sb = torch.ones((1, d), dtype=torch.float32, device=a.device)
      bytes_in = a8.nbytes + b8.nbytes + sa.nbytes + sb.nbytes
      gemm = partial(
        torch._scaled_mm, a8, b8.t(), sa, sb, out_dtype=a.dtype, use_fast_accum=True
      )
    else:
      pack = _native_packer(mode)
      aq, sa, _ = pack(a)
      bq, sb, _ = pack(b)
      bytes_in = aq.nbytes + bq.nbytes + sa.nbytes + sb.nbytes
      gemm = partial(torch._scaled_mm, aq, bq.t(), sa, sb, out_dtype=a.dtype)
    labels = dict(mode=mode, workload="compute_roof", M=d, N=d, K=d)
    measure([Stage("prepacked_gemm", gemm, bytes_in + a.nbytes, 2 * d**3)], **labels)
    if trace and d == 8192:
      verify_kernel(gemm, **labels)


def quack_row_ab(trace: bool, include_flex: bool = False) -> None:
  """Compare native row-FP8 GEMMs with the same packed operands and output type."""
  from ideogram4.checkpoint_fp8 import (
    _has_flex_build,
    flex_backend,
    pack_rows,
    quack_backend,
  )

  if include_flex and not _has_flex_build():
    raise RuntimeError("--flex-row-ab requires the verified Spark nightly build")

  shapes = [(d, d, d) for d in (4096, 8192)]
  for m in (1302, 4096, 6425, 8192, 12033):
    shapes.extend(
      (m, k, n) for k, n in ((4608, 12288), (12288, 4608), (4608, 13824), (4608, 4608))
    )
  for m, k, n in shapes:
    a, sa = pack_rows(uniform(m, k))
    w, sw = pack_rows(uniform(n, k))
    labels = dict(M=m, packed_M=a.shape[0], N=n, K=k, mode="row_fp8")
    gemm, config = quack_backend(a.device)

    def trial() -> torch.Tensor:
      return gemm(
        a,
        w.T,
        sa=sa.view(-1),
        sb=sw.view(-1),
        out_dtype=torch.bfloat16,
        tuned=False,
        config=config,
      )["D"]

    baseline = partial(
      torch._scaled_mm, a, w.T, sa, sw.T, out_dtype=torch.bfloat16, use_fast_accum=True
    )
    torch.testing.assert_close(trial(), baseline(), rtol=0, atol=0)
    size = a.nbytes + w.nbytes + sa.nbytes + sw.nbytes + 2 * a.shape[0] * n
    stages = [
      Stage(name, fn, size, 2 * m * n * k)
      for name, fn in (("torch", baseline), ("quack", trial))
    ]
    if include_flex:
      flex = partial(flex_backend(), a, w.T, sa, sw.T)
      torch.testing.assert_close(flex(), trial(), rtol=0, atol=0)
      stages.append(Stage("flex", flex, size, 2 * m * n * k))
    if trace:
      for stage in stages:
        verify_kernel(stage.fn, stage=stage.name, **labels)
    measure(stages, **labels)


def projections(
  mode: str, kind: str, m: int, k: int, n: int, trace: bool, mx_up_ab: bool
) -> None:
  from ideogram4.low_precision import _NativeBlockLinear, _native_packer, _nvfp4_scale
  from ideogram4.native_quant import quantize_nvfp4, rescale_nvfp4_

  x = uniform(m, k)
  pack = _native_packer(mode)
  source = torch.nn.Linear(k, n, bias=False, device="meta", dtype=x.dtype)
  source.weight = torch.nn.Parameter(uniform(n, k), requires_grad=False)
  layer = _NativeBlockLinear(source, pack)
  activation = layer.pack_input(x)
  assert activation.packed is not None
  aq, sa, gs = activation.packed
  wq, sw, ws = layer.qdata, layer.block_scales, layer.tensor_scale
  gemm = partial(torch._scaled_mm, aq, wq.t(), sa, sw, out_dtype=x.dtype)
  raw = gemm()
  full = partial(layer, x)
  torch.testing.assert_close(full()[:8], layer(activation)[:8], atol=0, rtol=0)
  pack_bytes = x.nbytes + aq.nbytes + sa.nbytes
  gemm_bytes = aq.nbytes + sa.nbytes + wq.nbytes + sw.nbytes + raw.nbytes
  flops = 2 * m * n * k
  stages = []
  epilogue_bytes = 0
  if gs is not None:
    assert ws is not None
    # The reduction reads BF16 once more; the pack kernel also reads its scalar.
    pack_bytes += x.nbytes + 2 * gs.nbytes
    epilogue_bytes = 2 * raw.nbytes + gs.nbytes + ws.nbytes
    # Use unit scales to prevent the isolated in-place stage from decaying to zero.
    unit = torch.ones_like(gs)
    stages.extend(
      [
        Stage("global_amax_scale", partial(_nvfp4_scale, x), x.nbytes + gs.nbytes),
        Stage(
          "pack_with_global_scale_ready",
          partial(quantize_nvfp4, x, gs),
          x.nbytes + aq.nbytes + sa.nbytes + gs.nbytes,
        ),
        Stage(
          "rescale_epilogue", partial(rescale_nvfp4_, raw, unit, unit), epilogue_bytes
        ),
      ]
    )
  stages.extend(
    [
      Stage("activation_pack", partial(layer.pack_input, x), pack_bytes),
      Stage("prepacked_gemm", gemm, gemm_bytes, flops),
      Stage("full_projection", full, pack_bytes + gemm_bytes + epilogue_bytes, flops),
    ]
  )
  labels = dict(mode=mode, workload=kind, M=m, N=n, K=k)
  measure(stages, **labels)
  if trace and kind == "mlp_up":
    verify_kernel(gemm, **labels)
  if mx_up_ab and mode == "mxfp8" and kind == "mlp_up":
    mx_up_alternatives(x, source.weight, full, pack, pack_bytes, gemm_bytes, **labels)


def mx_up_alternatives(
  x: torch.Tensor,
  weight: torch.Tensor,
  full: Callable[[], torch.Tensor],
  pack: Callable[
    [torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
  ],
  pack_bytes: int,
  gemm_bytes: int,
  **labels: object,
) -> None:
  """Compare padded and N-split projections from identical packed operands."""
  from ideogram4.mx_up import CHUNK_ROWS, PADDED_UP_FEATURES, adaptive_mx_up_gemm

  m, k = x.shape
  n = weight.shape[0]
  padded_n = PADDED_UP_FEATURES
  pw, ps, _ = pack(F.pad(weight, (0, 0, 0, padded_n - n)))
  halves = [pack(half) for half in weight.chunk(2)]
  flops = 2 * m * n * k
  y_bytes = m * n * x.element_size()

  def padded() -> torch.Tensor:
    a, sa, _ = pack(x)
    return torch._scaled_mm(a, pw.t(), sa, ps, out_dtype=x.dtype)[:, :n]

  def contiguous() -> torch.Tensor:
    return padded().contiguous()

  def split() -> torch.Tensor:
    a, sa, _ = pack(x)
    return torch.cat(
      [torch._scaled_mm(a, b.t(), sa, sb, out_dtype=x.dtype) for b, sb, _ in halves],
      dim=1,
    )

  def adaptive() -> torch.Tensor:
    a, sa, _ = pack(x)
    return adaptive_mx_up_gemm(a, sa, pw, ps, n)

  aq, sa, _ = pack(x)
  baseline_bytes = pack_bytes + gemm_bytes
  pad_bytes = (
    pack_bytes
    + aq.nbytes
    + sa.nbytes
    + pw.nbytes
    + ps.nbytes
    + m * padded_n * x.element_size()
  )
  split_bytes = baseline_bytes + aq.nbytes + sa.nbytes + 2 * y_bytes
  # Include both sides of a chunk boundary and the final partial chunk.
  sample = torch.tensor([0, CHUNK_ROWS - 1, CHUNK_ROWS, m - 1], device=x.device)
  ref = full().index_select(0, sample).float()
  # Alternative tiles can reorder FP32 accumulation. Allow BF16 rounding at the
  # scale of each output row, not a tolerance proportional to each near-zero value.
  tol = 2 * torch.finfo(x.dtype).eps * ref.abs().amax(dim=1, keepdim=True)
  for fn in (padded, contiguous, split, adaptive):
    if not ((fn().index_select(0, sample).float() - ref).abs() <= tol).all().item():
      raise RuntimeError(f"{fn.__name__} differs from the MXFP8 projection: {labels}")
  measure(
    [
      Stage("baseline_up", full, baseline_bytes, flops),
      Stage("padded_up_view", padded, pad_bytes, flops, 2 * m * padded_n * k),
      Stage(
        "adaptive_up_view",
        adaptive,
        pad_bytes + ((m - 1) // CHUNK_ROWS) * (pw.nbytes + ps.nbytes),
        flops,
        2 * m * padded_n * k,
      ),
      Stage(
        "padded_up_contiguous",
        contiguous,
        pad_bytes + 2 * y_bytes,
        flops,
        2 * m * padded_n * k,
      ),
      Stage("split_up_contiguous", split, split_bytes, flops),
    ],
    **{**labels, "workload": "mlp_up_ab"},
  )


@torch.inference_mode()
def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--run", action="store_true", help="enable GPU allocation and timing"
  )
  parser.add_argument(
    "--trace", action="store_true", help="report kernel names outside timing"
  )
  parser.add_argument(
    "--mx-up-ab", action="store_true", help="test MXFP8 MLP-up N padding and N split"
  )
  parser.add_argument(
    "--quack-row-ab",
    action="store_true",
    help="only compare official row-scaled FP8 GEMM backends (requires the quack extra)",
  )
  parser.add_argument(
    "--flex-row-ab",
    action="store_true",
    help="also compare the compiled FlexGEMM backend (verified nightly + quack extra)",
  )
  args = parser.parse_args()
  if not args.run:
    parser.print_help()
    return
  if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
    parser.error("requires NVIDIA GB10 (SM121)")
  torch.manual_seed(0)
  emit(
    gpu=torch.cuda.get_device_name(),
    torch=torch.__version__,
    cuda=torch.version.cuda,
    seed=0,
    input="synthetic_uniform_BF16[-1,1]",
    timing="warm fixed-pointer CUDA graph replay",
    clocks="default DVFS; not stabilized or locked",
    replays_per_sample=REPLAYS,
    samples=SAMPLES,
    spec_GBs=273,
    byte_model="tensor read+write passes, not measured DRAM transactions",
  )
  if args.quack_row_ab or args.flex_row_ab:
    quack_row_ab(args.trace, include_flex=args.flex_row_ab)
    return
  bandwidth()
  for mode in ("bf16", "fp8_row", "nvfp4", "mxfp8"):
    compute_roofs(mode, args.trace)
  for m in (1302, 6422):
    for kind, k, n in (
      ("mlp_up", 4608, 12288),
      ("mlp_down", 12288, 4608),
      ("attn_qkv", 4608, 13824),
      ("attn_out", 4608, 4608),
    ):
      for mode in ("nvfp4", "mxfp8"):
        projections(mode, kind, m, k, n, args.trace, args.mx_up_ab)


if __name__ == "__main__":
  main()
