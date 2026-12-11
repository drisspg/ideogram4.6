"""Experimental pre-projection packing for SM90+ denoiser blocks.

Keep eager weighted RMSNorm, then fuse BF16 scale modulation with FP8 row
packing. The eager call preserves PyTorch's CUDA reduction tree, which can
change across builds (e.g. ATen vs. vendored QuACK).
"""

import torch
import torch.nn.functional as F

from ideogram4.cuda_support import FP8_CAPABILITY

try:
  import triton
  import triton.language as tl
except ModuleNotFoundError as exc:
  if exc.name != "triton":
    raise
  triton = None

# Ideogram4_6TransformerBlock's projection input width.
_FEATURES = 4608


if triton is not None:

  @triton.jit(do_not_specialize=["M", "TOKENS", "BATCH_STRIDE", "TOKEN_STRIDE"])
  def _pack_modulated_rows(
    X,
    MOD,
    Q,
    S,
    M,
    TOKENS,
    BATCH_STRIDE,
    TOKEN_STRIDE,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
  ):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    offset = row.to(tl.int64) * K + col
    mod_start = (row // TOKENS).to(tl.int64) * BATCH_STRIDE
    mod_start += (row % TOKENS).to(tl.int64) * TOKEN_STRIDE
    mask = (row < M) & (col < K)
    x = tl.load(X + offset, mask, other=0).to(tl.float32)
    mod = tl.load(MOD + mod_start + col, mask, other=0).to(tl.float32)
    x = (x * mod).to(tl.bfloat16).to(tl.float32)
    # Same NaN propagation and dequantization arithmetic as the row packer.
    amax = tl.max(tl.abs(x).to(tl.uint32, bitcast=True), 0).to(tl.float32, bitcast=True)
    scale = tl.maximum(
      amax * (1.0 / 448.0), 2.0**-126, propagate_nan=tl.PropagateNan.ALL
    )
    q = tl.div_rn(x, scale).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(Q + offset, q, col < K)
    tl.store(S + row, scale)


def maybe_pack_norm_fp8(
  x: torch.Tensor,
  weight: torch.Tensor,
  modulation: torch.Tensor,
  eps: float,
  *,
  tensorwise: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
  """Pack ``F.rms_norm(x, weight.shape, weight, eps) * modulation`` for rowwise FP8.

  On SM90+, accept contiguous BF16 [M,K] or [B,S,K] with K=4608. The
  already-rounded BF16 modulation factor must match x or be [B,1,K],
  with contiguous features. Rows flatten in batch/token order and pad
  to 16. Return None outside this inference-only contract, including on
  explicit tensorwise requests; the caller owns the fallback.
  """
  if (
    tensorwise
    or triton is None
    or not x.is_cuda
    or torch.version.cuda is None
    or torch.compiler.is_compiling()
    or torch.is_autocast_enabled("cuda")
  ):
    return None
  inputs = (x, weight, modulation)
  if any(
    type(t) not in (torch.Tensor, torch.nn.Parameter)
    or t.device != x.device
    or t.dtype != torch.bfloat16
    or t.layout != torch.strided
    or t.is_nested
    or t.is_neg()
    or (torch.is_grad_enabled() and t.requires_grad)
    for t in inputs
  ):
    return None
  if (
    x.ndim not in (2, 3)
    or x.size(-1) != _FEATURES
    or not x.is_contiguous()
    or x.numel() == 0
    or weight.shape != (_FEATURES,)
    or not weight.is_contiguous()
  ):
    return None
  if modulation.shape != x.shape and (
    x.ndim != 3 or modulation.shape != (x.size(0), 1, _FEATURES)
  ):
    return None
  if (
    modulation.stride(-1) != 1
    or torch.cuda.get_device_capability(x.device) < FP8_CAPABILITY
  ):
    return None

  tokens = x.size(-2)
  batch_stride = modulation.stride(0) if x.ndim == 3 else 0
  token_stride = modulation.stride(-2) if modulation.size(-2) != 1 else 0
  rows = x.numel() // _FEATURES
  padded = triton.cdiv(rows, 16) * 16
  normed = F.rms_norm(x, weight.shape, weight, eps)
  q = torch.empty((padded, _FEATURES), device=x.device, dtype=torch.float8_e4m3fn)
  scale = torch.empty((padded, 1), device=x.device, dtype=torch.float32)
  with torch.cuda.device(x.device):
    _pack_modulated_rows[(padded,)](
      normed,
      modulation,
      q,
      scale,
      rows,
      tokens,
      batch_stride,
      token_stride,
      _FEATURES,
      triton.next_power_of_2(_FEATURES),
      enable_fp_fusion=False,
    )
  return q, scale
