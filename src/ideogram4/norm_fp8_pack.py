"""Experimental pre-projection packing for SM121 denoiser blocks.

The conservative path keeps eager weighted RMSNorm, then fuses BF16 scale
modulation with FP8 row packing. The explicit single-launch experiment replays
one ATen reduction tree and is not a substitute for other RMSNorm backends.
"""

import torch
import torch.nn.functional as F

try:
  import triton
  import triton.language as tl
except ModuleNotFoundError as exc:
  if exc.name != "triton":
    raise
  triton = None

# Ideogram4_6TransformerBlock's projection input width.
_FEATURES = 4608
# Pin the stable CUDA build; newer builds can dispatch RMSNorm to vendored QuACK.
_ATEN_RMS_NORM_BUILD = "7661cd9c6b841b62b7f411aa52ec51f05457263b"


if triton is not None:

  @triton.jit
  def _aten_rms_rstd(X, row_offset, valid_row, K: tl.constexpr, EPS):
    # ATen's vectorized CUDA RMSNorm at K=4608: four warps and vectors of four.
    # First accumulate each thread's vectors in input order, then reduce within
    # each warp, then across warps. A flat tl.sum changes the FP32 rounding.
    threads: tl.constexpr = 128
    vector: tl.constexpr = 4
    thread = tl.arange(0, threads)
    sum_sq = tl.full((threads,), 0, tl.float32)
    for start in tl.static_range(0, K, threads * vector):
      for lane in tl.static_range(vector):
        col = start + thread * vector + lane
        x = tl.load(X + row_offset + col, valid_row, other=0).to(tl.float32)
        sum_sq = tl.fma(x, x, sum_sq)
    for shift in tl.static_range(4, -1, -1):
      sum_sq = sum_sq + tl.gather(sum_sq, thread ^ (1 << shift), 0)
    sum_sq = sum_sq + tl.gather(sum_sq, thread ^ 64, 0)
    sum_sq = sum_sq + tl.gather(sum_sq, thread ^ 32, 0)
    total = tl.reshape(tl.gather(sum_sq, tl.full((1,), 0, tl.int32), 0), ())
    return tl.rsqrt(tl.div_rn(total, K) + EPS)

  @triton.jit(do_not_specialize=["M", "TOKENS", "BATCH_STRIDE", "TOKEN_STRIDE", "EPS"])
  def _pack_modulated_rows(
    X,
    W,
    MOD,
    Q,
    S,
    M,
    TOKENS,
    BATCH_STRIDE,
    TOKEN_STRIDE,
    EPS,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    FUSED_RMS: tl.constexpr,
  ):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    row_offset = row.to(tl.int64) * K
    offset = row_offset + col
    mod_start = (row // TOKENS).to(tl.int64) * BATCH_STRIDE
    mod_start += (row % TOKENS).to(tl.int64) * TOKEN_STRIDE
    mask = (row < M) & (col < K)
    x = tl.load(X + offset, mask, other=0).to(tl.float32)
    if FUSED_RMS:
      rstd = _aten_rms_rstd(X, row_offset, row < M, K, EPS)
      w = tl.load(W + col, mask, other=0).to(tl.float32)
      x = ((x * rstd) * w).to(tl.bfloat16).to(tl.float32)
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
  fuse_rms_norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
  """Pack ``F.rms_norm(x, weight.shape, weight, eps) * modulation`` for rowwise FP8.

  On SM121, accept contiguous BF16 [M,K] or [B,S,K] with K=4608. The
  already-rounded BF16 modulation factor must match x or be [B,1,K],
  with contiguous features. Rows flatten in batch/token order and pad
  to 16. Return None outside this inference-only contract, including on
  explicit tensorwise requests; the caller owns the fallback. The separate
  ``fuse_rms_norm`` experiment only accepts the pinned ATen CUDA build,
  vector-aligned inputs and the denoiser epsilon.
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
  if modulation.stride(-1) != 1 or torch.cuda.get_device_capability(x.device) != (
    12,
    1,
  ):
    return None

  if fuse_rms_norm and (
    torch.version.git_version != _ATEN_RMS_NORM_BUILD
    or eps != 1e-5
    or x.data_ptr() % 8 != 0
    or weight.data_ptr() % 8 != 0
  ):
    return None

  tokens = x.size(-2)
  batch_stride = modulation.stride(0) if x.ndim == 3 else 0
  token_stride = modulation.stride(-2) if modulation.size(-2) != 1 else 0
  rows = x.numel() // _FEATURES
  padded = triton.cdiv(rows, 16) * 16
  pack_input = x if fuse_rms_norm else F.rms_norm(x, weight.shape, weight, eps)
  q = torch.empty((padded, _FEATURES), device=x.device, dtype=torch.float8_e4m3fn)
  scale = torch.empty((padded, 1), device=x.device, dtype=torch.float32)
  with torch.cuda.device(x.device):
    _pack_modulated_rows[(padded,)](
      pack_input,
      weight,
      modulation,
      q,
      scale,
      rows,
      tokens,
      batch_stride,
      token_stride,
      eps,
      _FEATURES,
      triton.next_power_of_2(_FEATURES),
      fuse_rms_norm,
      enable_fp_fusion=False,
    )
  return q, scale
