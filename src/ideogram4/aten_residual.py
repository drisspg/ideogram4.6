"""Fuse weighted ATen RMSNorm and the BF16 gated residual on stable SM90+.

The reduction and rounding match the pinned ATen CUDA path, not the RMSNorm
implementation in arbitrary PyTorch builds. Keep this module opt-in and lazy.
"""

import torch
import triton
import triton.language as tl

from ideogram4.cuda_support import FP8_CAPABILITY
from ideogram4.modeling_ideogram4_6 import _tensor_has_names

ATEN_TORCH_VERSION = "2.12.0+cu130"
ATEN_BUILD = "7661cd9c6b841b62b7f411aa52ec51f05457263b"
ATEN_CUDA_VERSION = "13.0"
_WIDTH = 4608
_EPS = 1e-5


@triton.jit
def _aten_rms_rstd(X, K: tl.constexpr, EPSILON: tl.constexpr):
  # Stable ATen: four warps, vectors of four, then warp and cross-warp sums.
  # Keep each thread's 36 explicit FP32 FMAs in ATen input order.
  thread = tl.arange(0, 128)
  sum_sq = tl.full((128,), 0, tl.float32)
  for start in tl.static_range(0, K, 512):
    cols = start + tl.arange(0, 512)
    values = tl.load(X + cols).to(tl.float32)
    even, odd = tl.split(tl.reshape(values, (128, 2, 2)))
    x0, x2 = tl.split(even)
    x1, x3 = tl.split(odd)
    sum_sq = tl.fma(x0, x0, sum_sq)
    sum_sq = tl.fma(x1, x1, sum_sq)
    sum_sq = tl.fma(x2, x2, sum_sq)
    sum_sq = tl.fma(x3, x3, sum_sq)
  for shift in tl.static_range(4, -1, -1):
    sum_sq = sum_sq + tl.gather(sum_sq, thread ^ (1 << shift), 0)
  sum_sq = sum_sq + tl.gather(sum_sq, thread ^ 64, 0)
  sum_sq = sum_sq + tl.gather(sum_sq, thread ^ 32, 0)
  total = tl.reshape(tl.gather(sum_sq, tl.full((1,), 0, tl.int32), 0), ())
  return tl.rsqrt(tl.div_rn(total, K) + EPSILON)


@triton.jit(do_not_specialize=["TOKENS", "GATE_BATCH_STRIDE", "GATE_TOKEN_STRIDE"])
def _aten_gated_residual(
  RESIDUAL,
  GATE,
  BRANCH,
  WEIGHT,
  OUT,
  TOKENS,
  GATE_BATCH_STRIDE,
  GATE_TOKEN_STRIDE,
  K: tl.constexpr,
  BLOCK: tl.constexpr,
  EPSILON: tl.constexpr,
):
  row = tl.program_id(0)
  col = tl.arange(0, BLOCK)
  row_offset = row.to(tl.int64) * K
  gate_offset = (row // TOKENS).to(tl.int64) * GATE_BATCH_STRIDE
  gate_offset += (row % TOKENS).to(tl.int64) * GATE_TOKEN_STRIDE
  mask = col < K
  rstd = _aten_rms_rstd(BRANCH + row_offset, K, EPSILON)
  x = tl.load(BRANCH + row_offset + col, mask, other=0).to(tl.float32)
  w = tl.load(WEIGHT + col, mask, other=0).to(tl.float32)
  gate = tl.load(GATE + gate_offset + col, mask, other=0).to(tl.float32)
  residual = tl.load(RESIDUAL + row_offset + col, mask, other=0).to(tl.float32)
  normalized = ((x * rstd) * w).to(tl.bfloat16).to(tl.float32)
  gated = (gate * normalized).to(tl.bfloat16).to(tl.float32)
  tl.store(OUT + row_offset + col, residual + gated, mask)


def is_pinned_aten_build() -> bool:
  return (
    str(torch.__version__) == ATEN_TORCH_VERSION
    and torch.version.git_version == ATEN_BUILD
    and torch.version.cuda == ATEN_CUDA_VERSION
  )


def maybe_aten_gated_residual(
  residual: torch.Tensor,
  gate: torch.Tensor,
  branch: torch.Tensor,
  weight: torch.Tensor,
  eps: float,
) -> torch.Tensor | None:
  """Return None outside the validated CUDA BF16 inference contract, without copies."""
  if (
    not branch.is_cuda
    or not is_pinned_aten_build()
    or not torch.is_inference_mode_enabled()
    or torch.is_autocast_enabled("cuda")
    or torch.compiler.is_compiling()
    or eps != _EPS
  ):
    return None
  if any(
    type(t) not in (torch.Tensor, torch.nn.Parameter)
    or t.device != branch.device
    or t.dtype != torch.bfloat16
    or t.layout != torch.strided
    or t.is_nested
    or t.is_neg()
    or _tensor_has_names(t)
    for t in (residual, gate, branch, weight)
  ):
    return None
  if (
    branch.ndim != 3
    or branch.size(-1) != _WIDTH
    or not branch.numel()
    or residual.shape != branch.shape
    or not (residual.is_contiguous() and branch.is_contiguous())
    or weight.shape != (_WIDTH,)
    or not weight.is_contiguous()
  ):
    return None
  batch, tokens, _ = branch.shape
  if (
    gate.shape not in (branch.shape, (batch, 1, _WIDTH))
    or gate.stride(-1) != 1
    # Preserve ATen's vector-of-four BF16 path for the weighted RMSNorm.
    or branch.data_ptr() % 8
    or weight.data_ptr() % 8
    or torch.cuda.get_device_capability(branch.device) < FP8_CAPABILITY
  ):
    return None
  token_stride = gate.stride(1) if gate.size(1) != 1 else 0
  out = torch.empty_like(branch)
  with torch.cuda.device(branch.device):
    _aten_gated_residual[(batch * tokens,)](
      residual,
      gate,
      branch,
      weight,
      out,
      tokens,
      gate.stride(0),
      token_stride,
      _WIDTH,
      triton.next_power_of_2(_WIDTH),
      _EPS,
      num_warps=4,
      enable_fp_fusion=False,
    )
  return out
