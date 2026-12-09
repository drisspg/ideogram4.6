"""Benchmark the BF16 4.6 gate with w3(x) already computed (not the whole MLP).

Run with a QUACK-capable torch nightly and transformer-nuggets installed:
  python examples/bench_flex_gate.py --tokens 1302
"""

import argparse
from statistics import median

import torch
import torch.nn.functional as F


@torch.inference_mode()
def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--tokens", type=int, default=1302)
  args = parser.parse_args()
  if args.tokens < 1:
    parser.error("--tokens must be positive")
  from torch._higher_order_ops.flex_gemm import flex_gemm
  from transformer_nuggets.utils.benchmark import (
    benchmark_cuda_function_in_microseconds,
  )
  from transformer_nuggets.utils.tracing import cuda_kernel_profiler

  def standard(x, weight, side):
    return F.silu(x @ weight.T) * side

  @torch.compile(fullgraph=True)
  def explicit(x, weight, side):
    return flex_gemm(
      torch.mm,
      (x, weight.T),
      lambda gate: F.silu(gate) * side,
      kernel_options={"backend": "QUACK"},
    )

  torch.manual_seed(0)
  opts = {"device": "cuda", "dtype": torch.bfloat16}
  x = torch.empty(args.tokens, 4608, **opts).uniform_(-1, 1)
  weight = torch.empty(12288, 4608, **opts).uniform_(-(4608**-0.5), 4608**-0.5)
  side = torch.empty(args.tokens, 12288, **opts).uniform_(-1, 1)
  variants = {
    "eager": standard,
    "compiled": torch.compile(standard, fullgraph=True),
    "quack": explicit,
  }
  print(
    torch.__version__, torch.cuda.get_device_name(), "tokens", args.tokens, flush=True
  )
  ref = standard(x, weight, side)
  for name, fn in variants.items():
    got = fn(x, weight, side)
    torch.testing.assert_close(got, ref, atol=0.01, rtol=0.025)
    print(name, "max_abs_vs_eager", (got - ref).abs().max().item(), flush=True)
    with cuda_kernel_profiler() as prof:
      fn(x, weight, side)
    print(name, [kernel[:180] for kernel in prof["kernel_names"]], flush=True)

  times = {name: [] for name in variants}
  names = list(variants)
  for i in range(len(names)):
    for name in names[i:] + names[:i]:
      times[name].append(
        benchmark_cuda_function_in_microseconds(
          variants[name],
          x,
          weight,
          side,
          USE_CUDA_GRAPHS=True,
          NUM_ITERS=25,
        )
      )
  for name, samples in times.items():
    print(f"{name}: median {median(samples):.1f} us; rounds {samples}")


if __name__ == "__main__":
  main()
