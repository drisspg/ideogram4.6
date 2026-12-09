"""Compare BF16 SiLU(w1(x)) * w3(x) on GB10 (SM121), excluding the down projection.

Uses a separate QUACK-capable torch nightly, CuTeDSL and transformer-nuggets.
Tested with torch 2.14.0.dev20260706+cu132 / nvidia-cutlass-dsl 4.6.0.dev0.
  python examples/bench_quack_swiglu.py --compile-only --sweep
  python examples/bench_quack_swiglu.py --sweep

No checkpoint or service is needed. Weight packing, compilation and correctness
checks are outside timings. Numbers are warm fixed-pointer CUDA graph replay,
not end-to-end edit latency. This is not an inference backend selection policy.
"""

import argparse
import os
import random
from collections.abc import Callable
from functools import partial
from importlib.metadata import version
from statistics import median

import torch
import torch.nn.functional as F

K, H = 4608, 12288
Tile = tuple[int, int, bool]  # M, N (before gating), pingpong


def interleave(w1: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
  """QUACK pairs adjacent output channels: gate[0], side[0], gate[1], side[1], ..."""
  return torch.stack((w1, w3), dim=1).flatten(0, 1)


def gated(x: torch.Tensor, w13: torch.Tensor, tile: Tile) -> torch.Tensor:
  from torch._vendor.quack.gemm_act import gemm_gated

  tm, tn, pingpong = tile
  out = x.new_empty(x.shape[0], w13.shape[0] // 2)
  gemm_gated(
    x[None],
    w13[None],
    None,
    None,
    out[None],
    None,
    "swiglu",
    tm,
    tn,
    1,
    1,
    pingpong=pingpong,
    persistent=True,
    is_dynamic_persistent=True,
    max_swizzle_size=8,
    device_capacity_override=(12, 1),
  )
  return out


def eager(x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
  return F.silu(F.linear(x, w1)) * F.linear(x, w3)


def packed(x: torch.Tensor, w13: torch.Tensor) -> torch.Tensor:
  gate, side = F.linear(x, w13).chunk(2, dim=-1)
  return F.silu(gate) * side


def flex_sibling(x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
  from torch._higher_order_ops.flex_gemm import flex_gemm

  side = F.linear(x, w3)
  return flex_gemm(
    torch.mm,
    (x, w1.T),
    lambda acc: F.silu(acc) * side,
    kernel_options={"backend": "QUACK"},
  )


def measure(m: int, tiles: list[Tile]) -> None:
  from transformer_nuggets.utils.benchmark import (
    benchmark_cuda_function_in_microseconds,
  )
  from transformer_nuggets.utils.tracing import cuda_kernel_profiler

  torch.manual_seed(0)
  opts = {"device": "cuda", "dtype": torch.bfloat16}
  x = torch.empty(m, K, **opts).uniform_(-1, 1)
  cat = torch.empty(2 * H, K, **opts).uniform_(-(K**-0.5), K**-0.5)
  w1, w3 = cat.chunk(2)
  w13 = interleave(w1, w3)
  cases: dict[str, Callable[[], torch.Tensor]] = {
    "compiled": partial(torch.compile(eager, fullgraph=True, dynamic=False), x, w1, w3),
    "compiled_packed": partial(
      torch.compile(packed, fullgraph=True, dynamic=False), x, cat
    ),
    "flex_sibling": partial(
      torch.compile(flex_sibling, fullgraph=True, dynamic=False), x, w1, w3
    ),
  }
  for tm, tn, pp in tiles:
    cases[f"gated_{tm}x{tn}_{'pingpong' if pp else 'coop'}"] = partial(
      gated, x, w13, (tm, tn, pp)
    )

  ref = eager(x, w1, w3)
  rows, channels = slice(None, None, max(1, m // 8)), slice(None, None, 193)
  gold = eager(x[rows].double(), w1[channels].double(), w3[channels].double())
  eager_mae = (ref[rows, channels].double() - gold).abs().mean().item()
  # Allow one BF16 relative rounding step beyond the eager-vs-FP64 error.
  limit = eager_mae + torch.finfo(ref.dtype).eps * gold.abs().mean().item()
  print(f"M={m} K={K} H={H} sampled_fp64_mae_eager={eager_mae:.3g} limit={limit:.3g}")
  for name, fn in cases.items():
    got = fn()
    torch.testing.assert_close(got, ref, atol=0.01, rtol=0.025)
    mae = (got[rows, channels].double() - gold).abs().mean().item()
    if not mae <= limit:
      raise AssertionError(f"{name}: sampled FP64 MAE {mae} exceeds {limit}")
    with cuda_kernel_profiler() as trace:
      fn()
    print(
      name,
      f"sampled_fp64_mae={mae:.3g}",
      [n[:100] for n in trace["kernel_names"]],
      flush=True,
    )

  samples: dict[str, list[float]] = {name: [] for name in cases}
  order = list(cases)
  for rnd in range(3):
    random.Random(42 + rnd).shuffle(order)
    for name in order:
      samples[name].append(
        benchmark_cuda_function_in_microseconds(
          cases[name],
          USE_CUDA_GRAPHS=True,
          NUM_ITERS=5,
          CUDAGRAPH_WARMUP_ITERS=1,
        )
      )
  for name, rounds in samples.items():
    print(
      f"M={m} {name}: median {median(rounds):.1f} us; rounds {[round(r, 1) for r in rounds]}"
    )


@torch.inference_mode()
def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument(
    "--tokens",
    nargs="+",
    type=int,
    default=[1302, 6422],
    help="token row counts (default: 1302 6422)",
  )
  parser.add_argument(
    "--sweep",
    action="store_true",
    help="all nine advertised SM12 gated tile/schedule choices; default compares 64x128 and 128x192 cooperative",
  )
  parser.add_argument(
    "--compile-only",
    action="store_true",
    help="compile the gated kernels offline; no GPU allocation or timing",
  )
  args = parser.parse_args()
  if min(args.tokens) <= 0:
    parser.error("token counts must be positive")
  if args.compile_only:
    os.environ.setdefault("QUACK_ARCH", "121")
    os.environ.setdefault("CUTE_DSL_ARCH", "sm_121a")
  try:
    from torch._vendor.quack.cache import compile_only_mode
    from torch._vendor.quack.gemm_config import get_all_configs
  except ImportError as exc:
    parser.error(f"requires a QUACK-capable torch nightly and CuTeDSL: {exc}")
  print(
    "torch",
    torch.__version__,
    "CuTeDSL",
    version("nvidia-cutlass-dsl"),
    "Triton",
    version("triton"),
  )
  tiles: list[Tile] = [(64, 128, False), (128, 192, False)]
  if args.sweep:
    tiles = [
      (c.tile_m, c.tile_n, c.pingpong)
      for c in get_all_configs(epilogue="gated")
      if c.device_capacity == 12
      and (c.cluster_m, c.cluster_n) == (1, 1)
      and not c.swap_ab
    ]
  if args.compile_only:
    with compile_only_mode():
      # The QuACK cache specializes on tile, layouts and dtypes, not runtime M.
      x = torch.empty(args.tokens[0], K, device="meta", dtype=torch.bfloat16)
      w13 = x.new_empty(2 * H, K)
      for tile in tiles:
        gated(x, w13, tile)
    assert not torch.cuda.is_initialized()
    print("Offline compile OK:", tiles)
    return
  if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
    parser.error("requires an SM121 GPU (GB10)")
  print(
    torch.cuda.get_device_name(), "transformer-nuggets", version("transformer-nuggets")
  )
  for m in args.tokens:
    measure(m, tiles)


if __name__ == "__main__":
  main()
