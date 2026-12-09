"""Build MXFP8 MLP-up operands for the alternate GB10 GEMM shapes.

The packed data and scales share row order at each 128-output boundary, so
both logical and padded GEMMs can read the same resident weight allocation.
"""

import torch

SCALE_ROW_TILE = 128
SCALE_PHYSICAL_ROWS = 32
UP_FEATURES = 12288
PADDED_UP_FEATURES = 14336
UP_INPUT_FEATURES = 4608

# GB10 native W8A8: padded 1024-row GEMMs beat the full-height 4608 -> 12288
# launch in this sampled band (docs/benchmarks/spark-quantization.md).
MIN_PADDED_ROWS = 896
MAX_PADDED_ROWS = 7168
CHUNK_ROWS = 1024


def scale_row_slice(scales: torch.Tensor, start: int, rows: int) -> torch.Tensor:
  """View physical scales for a 128-aligned logical row slice."""
  assert start % SCALE_ROW_TILE == 0
  first_tile = start // SCALE_ROW_TILE
  tiles = (rows + SCALE_ROW_TILE - 1) // SCALE_ROW_TILE
  return scales[
    first_tile * SCALE_PHYSICAL_ROWS : (first_tile + tiles) * SCALE_PHYSICAL_ROWS
  ]


def scaled_mm_rows(
  data: torch.Tensor,
  weight_t: torch.Tensor,
  scales: torch.Tensor,
  weight_scales: torch.Tensor,
  chunk_rows: int,
) -> torch.Tensor:
  """Write aligned activation chunks directly to one dense BF16 output."""
  rows = data.shape[0]
  if rows <= chunk_rows:
    return torch._scaled_mm(
      data, weight_t, scales, weight_scales, out_dtype=torch.bfloat16
    )
  output = data.new_empty((rows, weight_t.shape[1]), dtype=torch.bfloat16)
  for start in range(0, rows, chunk_rows):
    stop = min(start + chunk_rows, rows)
    torch.ops.aten._scaled_mm.out(
      data[start:stop],
      weight_t,
      scale_row_slice(scales, start, stop - start),
      weight_scales,
      out_dtype=torch.bfloat16,
      out=output[start:stop],
    )
  return output


def adaptive_mx_up_gemm(
  data: torch.Tensor,
  scales: torch.Tensor,
  weight: torch.Tensor,
  weight_scales: torch.Tensor,
  out_features: int,
) -> torch.Tensor:
  """Use padded row tiles only where GB10 measurements beat logical-width GEMM."""
  if MIN_PADDED_ROWS <= data.shape[0] <= MAX_PADDED_ROWS:
    return scaled_mm_rows(data, weight.t(), scales, weight_scales, CHUNK_ROWS)[
      :, :out_features
    ]
  return torch._scaled_mm(
    data,
    weight[:out_features].t(),
    scales,
    scale_row_slice(weight_scales, 0, out_features),
    out_dtype=torch.bfloat16,
  )
