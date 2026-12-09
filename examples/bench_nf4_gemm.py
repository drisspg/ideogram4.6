"""Benchmark eager NF4 denoiser projections on reused inputs, excluding weight loading.

Pass --checkpoint PATH/to/transformer for real layer-0 weights. Without it,
use deterministic synthetic NF4 codes and scales with the same weight shapes.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
from collections.abc import Callable
from pathlib import Path

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from bitsandbytes.functional import QuantState, dequantize_4bit, get_4bit_type
from safetensors import safe_open

from ideogram4.nf4_gemm import nf4_linear


SHAPES = {"w1": (12288, 4608), "w2": (4608, 12288)}
Route = Callable[[], torch.Tensor]


def load_weight(
  checkpoint: Path | None, projection: str
) -> tuple[torch.Tensor, QuantState]:
  n, k = SHAPES[projection]
  if checkpoint is None:
    packed = torch.randint(256, (n * k // 2, 1), device="cuda", dtype=torch.uint8)
    state = QuantState(
      absmax=torch.rand(n * k // 64, device="cuda"),
      code=get_4bit_type("nf4", device="cuda"),
      blocksize=64,
      dtype=torch.float32,
      quant_type="nf4",
      shape=torch.Size([n, k]),
    )
    return packed, state

  if (checkpoint / "transformer").is_dir():
    checkpoint = checkpoint / "transformer"
  key = f"layers.0.feed_forward.{projection}.weight"
  index = checkpoint / "diffusion_pytorch_model.safetensors.index.json"
  weight_map = json.loads(index.read_text())["weight_map"]
  tensors = {}
  keys = [name for name in weight_map if name == key or name.startswith(key + ".")]
  for shard in sorted({weight_map[name] for name in keys}):
    with safe_open(str(checkpoint / shard), framework="pt", device="cpu") as handle:
      for name in keys:
        if weight_map[name] == shard:
          tensors[name] = handle.get_tensor(name)
  packed = tensors.pop(key).cuda()
  state = QuantState.from_dict(tensors, device=torch.device("cuda"))
  if (
    state.nested
    or state.quant_type != "nf4"
    or state.blocksize != 64
    or state.shape != (n, k)
  ):
    raise ValueError(
      f"Unsupported NF4 checkpoint metadata for {key}: {state.as_dict()}"
    )
  return packed, state


def accuracy(
  x: torch.Tensor, packed: torch.Tensor, state: QuantState, routes: dict[str, Route]
) -> dict:
  """Check a grid spanning both ends of M and N, retaining the full K reduction."""
  n, k = state.shape
  rows = (
    torch.linspace(0, x.size(0) - 1, min(64, x.size(0)), device="cuda").round().long()
  )
  cols = torch.linspace(0, n - 1, min(128, n), device="cuda").round().long()
  pairs = packed.view(n, k // 2)[cols]
  codes = torch.stack((pairs >> 4, pairs & 15), dim=-1).reshape(len(cols), k).long()
  scales = state.absmax.view(n, k // 64)[cols].repeat_interleave(64, dim=1)
  weights = (state.code[codes] * scales).bfloat16()
  x64, w64 = x[rows].double(), weights.double()
  reference = F.linear(x64, w64)
  dense = routes["dense_bf16"]()[rows[:, None], cols].double()
  dense_error = (dense - reference).abs()
  # Allow one BF16 output ULP plus FP32 reduction-order noise around cancellation.
  slack = torch.finfo(torch.bfloat16).eps * reference.abs() + (
    k**0.5 * torch.finfo(torch.float32).eps * F.linear(x64.abs(), w64.abs())
  )
  metrics = {}
  for name, fn in routes.items():
    result = fn()
    if result.shape != (x.size(0), n) or result.dtype != torch.bfloat16:
      raise AssertionError(f"{name}: unexpected {result.shape=}, {result.dtype=}")
    sample = result[rows[:, None], cols].double()
    error = (sample - reference).abs()
    if not torch.all(error <= slack) or not torch.all(
      (sample - dense).abs() <= slack + dense_error
    ):
      raise AssertionError(
        f"{name} failed sampled FP64/dense gate; max absolute error={error.max().item()}"
      )
    # Mean error relative to dense rounding catches systematic degradation that
    # might still fit within the per-element, cancellation-aware bound above.
    if (
      error.mean()
      > dense_error.mean()
      + torch.finfo(torch.float32).eps * k**0.5 * reference.abs().mean()
    ):
      raise AssertionError(
        f"{name}: mean error {error.mean().item()} exceeds dense BF16 {dense_error.mean().item()}"
      )
    metrics[name] = {
      "rel_l2_vs_fp64": ((sample - reference).norm() / reference.norm()).item(),
      "max_abs_vs_fp64": error.max().item(),
      "rel_l2_vs_dense": ((sample - dense).norm() / dense.norm()).item(),
      "max_abs_vs_dense": (sample - dense).abs().max().item(),
    }
  return metrics


def measure(routes: dict[str, Route], rounds: int, peak_memory: bool) -> dict:
  names = list(routes)
  events = {name: [] for name in names}
  for name in names:
    routes[name]()
  torch.cuda.synchronize()
  for i in range(rounds):
    for name in names[i % len(names) :] + names[: i % len(names)]:
      start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
      start.record()
      routes[name]()
      end.record()
      events[name].append((start, end))
  torch.cuda.synchronize()
  timings = {}
  for name, pairs in events.items():
    samples = [a.elapsed_time(b) for a, b in pairs]
    timings[name] = {"median_ms": statistics.median(samples), "samples_ms": samples}
    if peak_memory:
      torch.cuda.reset_peak_memory_stats()
      baseline = torch.cuda.memory_allocated()
      routes[name]()
      torch.cuda.synchronize()
      timings[name]["incremental_peak_bytes"] = (
        torch.cuda.max_memory_allocated() - baseline
      )
  return timings


@torch.inference_mode()
def bench(
  checkpoint: Path | None, projection: str, m: int, rounds: int, peak_memory: bool
) -> None:
  torch.manual_seed(0)
  packed, state = load_weight(checkpoint, projection)
  bf16_state = copy.copy(state)
  bf16_state.dtype = torch.bfloat16
  dense = dequantize_4bit(packed, bf16_state)
  n, k = state.shape
  x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
  routes = {
    "fused": lambda: nf4_linear(x, packed, state.absmax, state.code),
    "bnb_stock": lambda: bnb.matmul_4bit(x, packed.T, quant_state=state),
    "bnb_bf16_dequant_linear": lambda: F.linear(x, dequantize_4bit(packed, bf16_state)),
    "dense_bf16": lambda: F.linear(x, dense),
  }
  errors = accuracy(x, packed, state, routes)
  timings = measure(routes, rounds, peak_memory)
  print(
    json.dumps(
      {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "bnb": bnb.__version__,
        "source": str(checkpoint) if checkpoint else "synthetic",
        "layer": f"layers.0.feed_forward.{projection}",
        "m": m,
        "n": n,
        "k": k,
        "seed": 0,
        "stock_dequant_dtype": str(state.dtype),
        "dense_weight_bytes": dense.nbytes,
        "packed_weight_bytes": packed.nbytes + state.absmax.nbytes + state.code.nbytes,
        "accuracy_sample_shape": [min(64, m), min(128, n)],
        "accuracy": errors,
        "timings": timings,
      }
    ),
    flush=True,
  )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path)
  parser.add_argument("--layers", nargs="+", choices=SHAPES, default=list(SHAPES))
  parser.add_argument("--tokens", nargs="+", type=int, default=[1302])
  parser.add_argument("--rounds", type=int, default=9)
  parser.add_argument("--peak-memory", action="store_true")
  args = parser.parse_args()
  if args.rounds <= 0 or min(args.tokens) <= 0:
    parser.error("--tokens and --rounds must be positive")
  torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
  for layer in args.layers:
    for tokens in args.tokens:
      bench(args.checkpoint, layer, tokens, args.rounds, args.peak_memory)
