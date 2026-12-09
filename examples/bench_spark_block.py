"""Time one full-width 4.6 denoiser block on synthetic inputs, without model weights."""

from __future__ import annotations

import argparse
import json

import torch
from torch import nn
from torch.utils.benchmark import Timer

from ideogram4.low_precision import TORCHAO_MODES, configure_transformer_precision
from ideogram4.modeling_ideogram4_6 import (
  Ideogram4_6Config,
  Ideogram4_6TransformerBlock,
)


@torch.inference_mode()
def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--mode", choices=TORCHAO_MODES, default="bf16")
  parser.add_argument("--tokens", type=int, default=512, help="Packed sequence length")
  parser.add_argument("--compile-model", action="store_true")
  args = parser.parse_args()
  if args.tokens < 1:
    parser.error("--tokens must be positive")

  cfg = Ideogram4_6Config()
  torch.manual_seed(0)
  dtype = torch.bfloat16
  with torch.device("cuda"):
    block = (
      Ideogram4_6TransformerBlock(
        cfg.emb_dim, cfg.intermediate_size, cfg.num_heads, cfg.norm_eps, cfg.adanln_dim
      )
      .to(dtype)
      .eval()
    )
    x = torch.randn(1, args.tokens, cfg.emb_dim, dtype=dtype)
    condition = torch.randn(1, 1, cfg.adanln_dim, dtype=dtype)
    segments = torch.ones(1, args.tokens, dtype=torch.long)
    phase = torch.randn(1, args.tokens, cfg.emb_dim // cfg.num_heads // 2).repeat(
      1, 1, 2
    )
    inputs = (x, segments, phase.cos().to(dtype), phase.sin().to(dtype), condition)

  reference = block(*inputs).float()
  configure_transformer_precision(nn.ModuleList([block]), args.mode, dtype=dtype)
  if args.compile_model:
    block.compile(dynamic=False)
  result = block(*inputs).float()
  relative_error = (result - reference).norm() / reference.norm()
  if not relative_error.isfinite():
    raise RuntimeError("non-finite block output")

  measurement = Timer(
    "block(*inputs)", globals={"block": block, "inputs": inputs}
  ).blocked_autorange()
  print(
    json.dumps(
      {
        "gpu": torch.cuda.get_device_name(),
        "mode": args.mode,
        "compiled": args.compile_model,
        "tokens": args.tokens,
        "median_block_ms": measurement.median * 1000,
        "relative_l2_vs_bf16": relative_error.item(),
      }
    )
  )


if __name__ == "__main__":
  main()
