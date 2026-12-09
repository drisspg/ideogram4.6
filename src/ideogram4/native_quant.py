"""Pack BF16 matrices directly into Blackwell block-scaled GEMM operands.

TorchAO's rowwise MX Triton cast needs a second scale swizzle, and its fused
NVFP4 cast depends on MSLK. Here the same program that quantizes a K block
writes its scale into the cuBLAS 128-row by 4-scale blocked layout.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _nvfp4_block_error(magnitudes, scale):
  x = magnitudes / scale[:, None]
  # The eight nonnegative E2M1 levels are separated by these midpoints.
  # Either neighbor has equal squared error at an exact tie.
  nearest = tl.where(
    x < 1.75,
    tl.where(x < 0.75, tl.where(x < 0.25, 0.0, 0.5), tl.where(x < 1.25, 1.0, 1.5)),
    tl.where(x < 3.5, tl.where(x < 2.5, 2.0, 3.0), tl.where(x < 5.0, 4.0, 6.0)),
  )
  diff = magnitudes - nearest * scale[:, None]
  return tl.sum(diff * diff, 1)


@triton.jit
def _fit_nvfp4_weight_scale(groups, global_scale, initial):
  # Compare representable E4M3 scales in tensor-normalized units so that
  # the error remains finite for large and tiny BF16 weights alike.
  magnitudes = tl.abs(groups) / global_scale
  initial_bits = initial.to(tl.uint8, bitcast=True).to(tl.int32)
  best_bits = initial_bits
  best_error = _nvfp4_block_error(magnitudes, initial.to(tl.float32))
  for offset in tl.static_range(-3, 7):
    if offset != 0:
      bits = tl.minimum(tl.maximum(initial_bits + offset, 8), 126)
      scale = bits.to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
      error = _nvfp4_block_error(magnitudes, scale)
      best_bits = tl.where(error < best_error, bits, best_bits)
      best_error = tl.minimum(best_error, error)
  return best_bits.to(tl.uint8).to(tl.float8e4nv, bitcast=True)


@triton.jit
def _pack_blocks(
  X,
  DATA,
  SCALES,
  GLOBAL_SCALE,
  M,
  K: tl.constexpr,
  GROUP: tl.constexpr,
  ROWS: tl.constexpr,
  COLS: tl.constexpr,
  FIT: tl.constexpr = "none",
):
  rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
  cols = tl.program_id(0) * COLS + tl.arange(0, COLS)
  in_bounds = (rows[:, None] < M) & (cols[None, :] < K)
  flat = rows[:, None].to(tl.int64) * K + cols[None, :]
  x = tl.load(X + flat, in_bounds, other=0).to(tl.float32)
  groups = x.reshape(ROWS * COLS // GROUP, GROUP)
  amax = tl.max(tl.abs(groups), 1)

  if GROUP == 32:
    # For a BF16 block max, ceil(log2(amax / 448)) can be obtained
    # exactly from its exponent and a single significand comparison (448=1.75*2^8).
    bits = amax.to(tl.int32, bitcast=True)
    biased_exp = tl.maximum(0, (bits >> 23) - 8 + ((bits & 0x7FFFFF) > 0x600000))
    inv = ((254 - biased_exp) << 23).to(tl.float32, bitcast=True)
    scaled = groups * inv[:, None]
    tl.store(DATA + flat, scaled.reshape(ROWS, COLS).to(tl.float8e4nv), in_bounds)
    scale_bits = biased_exp.to(tl.uint8)
  else:
    global_scale = tl.load(GLOBAL_SCALE)
    relative = tl.div_rn(amax * (1.0 / 6.0), global_scale)
    scale = tl.clamp(relative, 0.015625, 448.0).to(tl.float8e4nv)
    if FIT == "weight":
      scale = _fit_nvfp4_weight_scale(groups, global_scale, scale)
    elif FIT == "activation":
      alternative = tl.clamp(tl.div_rn(amax * 0.25, global_scale), 0.015625, 448.0).to(
        tl.float8e4nv
      )
      magnitudes = tl.abs(groups) / global_scale
      better = _nvfp4_block_error(
        magnitudes, alternative.to(tl.float32)
      ) < _nvfp4_block_error(magnitudes, scale.to(tl.float32))
      scale = tl.where(
        better, alternative.to(tl.uint8, bitcast=True), scale.to(tl.uint8, bitcast=True)
      ).to(tl.float8e4nv, bitcast=True)
    # Round the stored scale before using it, and match torchao's two
    # FP32 divisions. Reassociating either can change a tie in the FP4 cast.
    inv = tl.div_rn(tl.div_rn(1.0, global_scale), scale.to(tl.float32))
    even, odd = tl.split((groups * inv[:, None]).reshape(ROWS, COLS // 2, 2))
    packed = tl.inline_asm_elementwise(
      "{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, $2, $1; mov.b16 $0, {p, 0}; }",
      constraints="=h,f,f",
      args=[even, odd],
      dtype=tl.uint16,
      is_pure=True,
      pack=1,
    )
    pairs = tl.program_id(0) * (COLS // 2) + tl.arange(0, COLS // 2)
    tl.store(
      DATA + rows[:, None].to(tl.int64) * (K // 2) + pairs[None, :],
      packed.to(tl.uint8),
      (rows[:, None] < M) & (pairs[None, :] < K // 2),
    )
    scale_bits = scale.to(tl.uint8, bitcast=True)

  # Physical scale axes: [M//128, G//4, M%32, (M%128)//32, G%4].
  g = tl.program_id(0) * (COLS // GROUP) + tl.arange(0, COLS // GROUP)
  g_tiles: tl.constexpr = tl.cdiv(K // GROUP, 4)
  tile = rows[:, None].to(tl.int64) // 128 * g_tiles + g[None, :] // 4
  offset = (
    tile * 512 + ((rows % 32) * 16 + (rows % 128 // 32) * 4)[:, None] + g[None, :] % 4
  )
  valid = (rows[:, None] < M) & (g[None, :] < K // GROUP)
  tl.store(
    SCALES + offset,
    tl.where(valid, scale_bits.reshape(ROWS, COLS // GROUP), 0),
    g[None, :] < g_tiles * 4,
  )


@triton.jit
def _rescale_nvfp4(RESULT, INPUT_SCALE, WEIGHT_SCALE, N, BLOCK: tl.constexpr):
  offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
  values = tl.load(RESULT + offsets, offsets < N, other=0).to(tl.float32)
  # The product of the scales alone can underflow even in FP32.
  values = (values * tl.load(INPUT_SCALE)) * tl.load(WEIGHT_SCALE)
  tl.store(RESULT + offsets, values, offsets < N)


def rescale_nvfp4_(
  result: torch.Tensor, input_scale: torch.Tensor, weight_scale: torch.Tensor
) -> None:
  """Apply both FP32 tensor scales in place to a dense BF16 GEMM output."""
  block = 512
  with torch.cuda.device(result.device):
    _rescale_nvfp4[(triton.cdiv(result.numel(), block),)](
      result, input_scale, weight_scale, result.numel(), block
    )


def _quantize(
  x: torch.Tensor, per_tensor_scale: torch.Tensor | None, *, fit: str = "none"
) -> tuple[torch.Tensor, torch.Tensor]:
  if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous():
    raise ValueError("expected a contiguous 2D CUDA BF16 matrix")
  m, k = x.shape
  group = 32 if per_tensor_scale is None else 16
  if not k or k % group:
    raise ValueError(f"K must be a positive multiple of {group}")
  if per_tensor_scale is None:
    data = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    scale_dtype = torch.float8_e8m0fnu
  else:
    if (
      per_tensor_scale.device != x.device
      or per_tensor_scale.dtype != torch.float32
      or per_tensor_scale.numel() != 1
    ):
      raise ValueError(
        "per_tensor_scale must be a single FP32 value on the input device"
      )
    data = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
    scale_dtype = torch.float8_e4m3fn
  scales = torch.empty(
    (triton.cdiv(m, 128) * 32, triton.cdiv(k, group * 4) * 16),
    dtype=torch.uint8,
    device=x.device,
  )
  if m:
    rows, cols = 8, 256
    grid = (triton.cdiv(k, cols), triton.cdiv(m, 128) * (128 // rows))
    with torch.cuda.device(x.device):
      _pack_blocks[grid](
        x, data, scales, per_tensor_scale, m, k, group, rows, cols, fit
      )
  if per_tensor_scale is not None:
    data = data.view(torch.float4_e2m1fn_x2)
  return data, scales.view(scale_dtype)


def quantize_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Quantize finite BF16 rows to E4M3 data and blocked RCEIL E8M0 scales (1x32)."""
  return _quantize(x, None)


def quantize_nvfp4(
  x: torch.Tensor, per_tensor_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Return E2M1x2 data and blocked E4M3 scales (1x16) for finite BF16 rows.

  per_tensor_scale is the positive FP32 dequantization multiplier computed
  from the entire tensor (amax / (6 * 448), bounded away from zero).
  """
  return _quantize(x, per_tensor_scale)


def quantize_nvfp4_weight(
  x: torch.Tensor, per_tensor_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Fit a representable scale per 16 weights once, not in the activation hot path."""
  return _quantize(x, per_tensor_scale, fit="weight")


def quantize_nvfp4_activation_fit(
  x: torch.Tensor, per_tensor_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Pick between two representable block scales while packing each activation group."""
  return _quantize(x, per_tensor_scale, fit="activation")
