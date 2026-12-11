"""Pack contiguous BF16 rows and their FP32 dequantization scales in one SM90+ launch."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["M"])
def _pack_rows(X, Q, S, M, K: tl.constexpr, BLOCK: tl.constexpr, SWIGLU_UP):
  row = tl.program_id(0)
  col = tl.arange(0, BLOCK)
  offset = row.to(tl.int64) * K + col
  mask = (row < M) & (col < K)
  x = tl.load(X + offset, mask, other=0).to(tl.float32)
  if SWIGLU_UP is not None:
    up = tl.load(SWIGLU_UP + offset, mask, other=0).to(tl.float32)
    # Eager CUDA SiLU divides by 1 + exp(-x), then rounds to BF16 before
    # multiplying by up. The BF16 product, not the FP32 product, sets the scale.
    silu = tl.div_rn(x, 1.0 + libdevice.exp(-x)).to(tl.bfloat16)
    x = (silu.to(tl.float32) * up).to(tl.bfloat16).to(tl.float32)
  # Ordering unsigned magnitude bits propagates NaNs as in torch.aminmax.
  amax = tl.max(tl.abs(x).to(tl.uint32, bitcast=True), 0).to(tl.float32, bitcast=True)
  # ATen's CUDA tensor/scalar div multiplies by the rounded FP32 reciprocal.
  scale = tl.maximum(amax * (1.0 / 448.0), 2.0**-126, propagate_nan=tl.PropagateNan.ALL)
  # The tensor/tensor div, unlike the scalar case, rounds the quotient once.
  q = tl.div_rn(x, scale).to(tl.float8e4nv, fp_downcast_rounding="rtne")
  tl.store(Q + offset, q, col < K)
  tl.store(S + row, scale)


def pack_rows(
  rows: torch.Tensor, *, swiglu_up: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
  """Pack contiguous BF16 rows, treating them as gates if given a SwiGLU up tensor."""
  m, k = rows.shape
  padded = triton.cdiv(m, 16) * 16
  device = rows.device
  q = torch.empty((padded, k), device=device, dtype=torch.float8_e4m3fn)
  scale = torch.empty((padded, 1), device=device, dtype=torch.float32)
  if padded:
    # Match ATen's contraction and denormal handling in SiLU. Eight warps
    # avoid spills at the 12288-wide w2 input on the Spark compiler.
    options = (
      {}
      if swiglu_up is None
      else dict(num_warps=8, enable_fp_fusion=True, enable_reflect_ftz=False)
    )
    with torch.cuda.device(device):
      _pack_rows[(padded,)](
        rows, q, scale, m, k, triton.next_power_of_2(k), swiglu_up, **options
      )
  return q, scale
