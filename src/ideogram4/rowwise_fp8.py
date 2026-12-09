"""Pack contiguous BF16 rows and their FP32 dequantization scales in one SM121 launch."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["M"])
def _pack_rows(X, Q, S, M, K: tl.constexpr, BLOCK: tl.constexpr):
  row = tl.program_id(0)
  col = tl.arange(0, BLOCK)
  offset = row.to(tl.int64) * K + col
  x = tl.load(X + offset, (row < M) & (col < K), other=0).to(tl.float32)
  # Ordering unsigned magnitude bits propagates NaNs as in torch.aminmax.
  amax = tl.max(tl.abs(x).to(tl.uint32, bitcast=True), 0).to(tl.float32, bitcast=True)
  # ATen's CUDA tensor/scalar div multiplies by the rounded FP32 reciprocal.
  scale = tl.maximum(amax * (1.0 / 448.0), 2.0**-126, propagate_nan=tl.PropagateNan.ALL)
  # The tensor/tensor div, unlike the scalar case, rounds the quotient once.
  q = tl.div_rn(x, scale).to(tl.float8e4nv, fp_downcast_rounding="rtne")
  tl.store(Q + offset, q, col < K)
  tl.store(S + row, scale)


def pack_rows(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  m, k = rows.shape
  padded = triton.cdiv(m, 16) * 16
  device = rows.device
  q = torch.empty((padded, k), device=device, dtype=torch.float8_e4m3fn)
  scale = torch.empty((padded, 1), device=device, dtype=torch.float32)
  with torch.cuda.device(device):
    _pack_rows[(padded,)](rows, q, scale, m, k, triton.next_power_of_2(k))
  return q, scale
