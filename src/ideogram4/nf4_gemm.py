"""BF16 inference GEMM that decodes bitsandbytes NF4 weights inside each dot tile."""

import torch
import triton
import triton.language as tl


@triton.jit
def _nf4_gemm(
  X,
  PACKED,
  ABSMAX,
  CODE,
  BIAS,
  Y,
  M,
  N: tl.constexpr,
  K: tl.constexpr,
  HAS_BIAS: tl.constexpr,
  WIDE: tl.constexpr,
  BM: tl.constexpr,
  BN: tl.constexpr,
):
  if BM == 128:
    # Share packed weight tiles across nearby row tiles without streaming
    # the whole activation matrix for each output-channel tile.
    tile = tl.program_id(0)
    n_tiles = tl.cdiv(N, BN)
    group_start = tile // (8 * n_tiles) * 8
    group_size = tl.minimum(8, tl.cdiv(M, BM) - group_start)
    local = tile % (8 * n_tiles)
    pid_m = group_start + local % group_size
    pid_n = local // group_size
  else:
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
  rows = pid_m * BM + tl.arange(0, BM)
  cols = pid_n * BN + tl.arange(0, BN)
  if WIDE:
    rows = rows.to(tl.int64)
    cols = cols.to(tl.int64)
  x_ptrs = X + rows[:, None] * K + tl.arange(0, 64)[None, :]
  w_ptrs = PACKED + cols[:, None] * (K // 2) + tl.arange(0, 32)[None, :]
  scale_ptrs = ABSMAX + cols * (K // 64)
  lut = tl.load(CODE + tl.arange(0, 16))
  acc = tl.full((BM, BN), 0, tl.float32)
  for block in range(K // 64):
    x = tl.load(x_ptrs + block * 64, rows[:, None] < M, other=0)
    packed = tl.load(w_ptrs + block * 32, cols[:, None] < N, other=0)
    scale = tl.load(scale_ptrs + block, cols < N, other=0)
    # bnb places the even K index in the high nibble of each byte.
    indices = tl.interleave(packed >> 4, packed & 15).to(tl.int32)
    values = tl.gather(lut, indices.reshape(BN * 64), 0).reshape(BN, 64)
    w = (values * scale[:, None]).to(tl.bfloat16)
    acc = tl.dot(x, tl.trans(w), acc)
  if HAS_BIAS:
    acc += tl.load(BIAS + cols, cols < N, other=0).to(tl.float32)[None, :]
  tl.store(
    Y + rows[:, None] * N + cols[None, :],
    acc.to(tl.bfloat16),
    (rows[:, None] < M) & (cols[None, :] < N),
  )


# bitsandbytes get_4bit_type("nf4"). Activation encoding is independent of
# the supplied weight LUT; both operands are widened only inside the GEMM.
_NF4 = tl.constexpr(
  (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
  )
)


@triton.jit
def _pack_nf4(X, PACKED, SCALES, BLOCKS, WIDE: tl.constexpr, B: tl.constexpr):
  blocks = tl.program_id(0) * B + tl.arange(0, B)
  if WIDE:
    blocks = blocks.to(tl.int64)
  values = tl.load(
    X + blocks[:, None] * 64 + tl.arange(0, 64)[None, :],
    blocks[:, None] < BLOCKS,
    other=0,
  ).to(tl.float32)
  scales = tl.max(tl.abs(values), axis=1)
  normalized = tl.div_rn(values, tl.where(scales == 0, 1.0, scales)[:, None])
  # Strict comparisons choose the lower code at a midpoint. Both signed
  # zeros encode as 7, including blocks whose stored scale is exactly zero.
  codes = tl.full((B, 64), 0, tl.uint8)
  for i in tl.static_range(15):
    codes += (normalized > (_NF4[i] + _NF4[i + 1]) * 0.5).to(tl.uint8)
  even, odd = tl.split(codes.reshape(B, 32, 2))
  tl.store(
    PACKED + blocks[:, None] * 32 + tl.arange(0, 32)[None, :],
    (even << 4) | odd,
    blocks[:, None] < BLOCKS,
  )
  tl.store(SCALES + blocks, scales, blocks < BLOCKS)


def _quantize_nf4_activations(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Pack contiguous, block-aligned BF16 activations high nibble first."""
  blocks = x.numel() // 64
  packed = torch.empty((blocks, 32), dtype=torch.uint8, device=x.device)
  scales = torch.empty(blocks, dtype=torch.float32, device=x.device)
  _pack_nf4[(triton.cdiv(blocks, 16),)](
    x, packed, scales, blocks, x.numel() > 2**31 - 1, 16
  )
  return packed, scales


@triton.jit
def _load_nf4_tile(
  PACKED, SCALE, lut, rows, extent, block, K: tl.constexpr, B: tl.constexpr
):
  packed = tl.load(
    PACKED + rows[:, None] * (K // 2) + block * 32 + tl.arange(0, 32)[None, :],
    rows[:, None] < extent,
    other=0,
  )
  scale = tl.load(SCALE + rows * (K // 64) + block, rows < extent, other=0)
  codes = tl.interleave(packed >> 4, packed & 15).to(tl.int32)
  values = tl.gather(lut, codes.reshape(B * 64), 0).reshape(B, 64)
  return (values * scale[:, None]).to(tl.bfloat16)


@triton.jit
def _nf4_w4a4_gemm(
  X,
  XS,
  W,
  WS,
  CODE,
  BIAS,
  Y,
  M,
  N: tl.constexpr,
  K: tl.constexpr,
  HAS_BIAS: tl.constexpr,
  WIDE: tl.constexpr,
  BM: tl.constexpr,
  BN: tl.constexpr,
):
  rows = tl.program_id(0) * BM + tl.arange(0, BM)
  cols = tl.program_id(1) * BN + tl.arange(0, BN)
  if WIDE:
    rows = rows.to(tl.int64)
    cols = cols.to(tl.int64)
  indices = tl.arange(0, 16)
  x_lut = tl.full((16,), 0, tl.float32)
  for i in tl.static_range(16):
    x_lut = tl.where(indices == i, _NF4[i], x_lut)
  w_lut = tl.load(CODE + indices)
  acc = tl.full((BM, BN), 0, tl.float32)
  for block in range(K // 64):
    x = _load_nf4_tile(X, XS, x_lut, rows, M, block, K, BM)
    w = _load_nf4_tile(W, WS, w_lut, cols, N, block, K, BN)
    acc = tl.dot(x, tl.trans(w), acc)
  if HAS_BIAS:
    acc += tl.load(BIAS + cols, cols < N, other=0).to(tl.float32)[None, :]
  tl.store(
    Y + rows[:, None] * N + cols[None, :],
    acc.to(tl.bfloat16),
    (rows[:, None] < M) & (cols[None, :] < N),
  )


def nf4_linear(
  x: torch.Tensor,
  packed: torch.Tensor,
  absmax: torch.Tensor,
  code: torch.Tensor,
  bias: torch.Tensor | None = None,
  *,
  quantize_activations: bool = False,
) -> torch.Tensor:
  """Compute x @ dequantize(packed).T + bias with BF16 operands and FP32 accumulation.

  Inputs are contiguous, on one CUDA device. The packed weight has shape
  (N*K/2, 1), with one uncompressed FP32 scale per 64 consecutive weights.
  With quantize_activations=True, pack x to NF4 once per call, with one
  FP32 absmax per 64 values. Both modes use BF16, not native 4-bit, dots.
  """
  device = x.device
  if not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim not in (2, 3):
    raise ValueError("x must be a 2D or 3D CUDA BF16 tensor")
  tensors = (
    (x, packed, absmax, code) if bias is None else (x, packed, absmax, code, bias)
  )
  if any(t.device != device or not t.is_contiguous() for t in tensors):
    raise ValueError("All NF4 GEMM inputs must be contiguous and on the same device")
  k = x.shape[-1]
  if not k or k % 64:
    raise ValueError("K must be a positive multiple of 64")
  if packed.dtype != torch.uint8 or packed.ndim != 2 or packed.shape[1] != 1:
    raise ValueError("packed must be a uint8 tensor of shape (N*K/2, 1)")
  n, remainder = divmod(packed.numel(), k // 2)
  if remainder:
    raise ValueError("packed must contain a whole number of output rows")
  if absmax.dtype != torch.float32 or absmax.numel() != n * (k // 64):
    raise ValueError("absmax must contain one FP32 scale per 64 weights")
  if code.dtype != torch.float32 or code.shape != (16,):
    raise ValueError("code must be an FP32 NF4 lookup table of shape (16,)")
  if bias is not None and (
    bias.shape != (n,) or bias.dtype not in (torch.bfloat16, torch.float32)
  ):
    raise ValueError("bias must be a BF16 or FP32 tensor of shape (N,)")

  m = x.numel() // k
  y = torch.empty((*x.shape[:-1], n), device=device, dtype=x.dtype)
  if m and n:
    bm, bn = 64, 64
    wide = max(x.numel(), packed.numel(), y.numel()) > 2**31 - 1
    with torch.cuda.device(device):
      if quantize_activations:
        activation, activation_scales = _quantize_nf4_activations(x)
        _nf4_w4a4_gemm[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
          activation,
          activation_scales,
          packed,
          absmax,
          code,
          bias,
          y,
          m,
          n,
          k,
          bias is not None,
          wide,
          bm,
          bn,
        )
        return y
      grouped = (
        bias is None
        and 1024 <= m <= 8192
        and (k, n) in ((4608, 12288), (12288, 4608))
        and torch.cuda.get_device_capability(device) == (12, 1)
      )
      bm = 128 if grouped else 64
      mt, nt = triton.cdiv(m, bm), triton.cdiv(n, bn)
      grid = (mt * nt,) if grouped else (mt, nt)
      _nf4_gemm[grid](
        x, packed, absmax, code, bias, y, m, n, k, bias is not None, wide, bm, bn
      )
  return y
