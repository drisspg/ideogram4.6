import pytest
import torch

from ideogram4.mx_up import adaptive_mx_up_gemm, scale_row_slice


@pytest.mark.parametrize(("start", "rows"), [(0, 256), (1024, 1280), (2304, 31)])
def test_block_scale_slice_matches_independent_pack(start: int, rows: int) -> None:
  # Include a partial four-scale tile. Distinct offsets catch a logical-row
  # slice applied to physical storage, even when it accidentally stays in bounds.
  tiles_k = 2
  physical = torch.arange(19 * tiles_k * 512).reshape(-1, tiles_k * 16)
  actual = scale_row_slice(physical, start, rows)
  logical_row = torch.arange(rows)[:, None]
  group = torch.arange(5)

  def offsets(row: torch.Tensor) -> torch.Tensor:
    return (
      (row // 128 * tiles_k + group // 4) * 512
      + row % 32 * 16
      + row % 128 // 32 * 4
      + group % 4
    )

  torch.testing.assert_close(
    actual.flatten()[offsets(logical_row)], offsets(logical_row + start)
  )
  assert (
    actual.is_contiguous()
    and actual.untyped_storage().data_ptr() == physical.untyped_storage().data_ptr()
  )


@pytest.fixture
def spark() -> torch.device:
  if (
    torch.version.cuda is None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (12, 1)
  ):
    pytest.skip("MXFP8 up GEMM requires NVIDIA SM121")
  return torch.device("cuda")


@pytest.mark.parametrize(
  ("m", "padded"),
  [(895, False), (896, True), (1025, True), (1291, True), (7168, True), (7169, False)],
)
def test_mxfp8_gemm_preserves_results_and_output_stride(
  spark: torch.device, m: int, padded: bool
) -> None:
  from ideogram4.native_quant import quantize_mxfp8

  # Integer, exactly quantizable operands with row- and K-dependent block
  # scales. At each output the FP64 integer reference is cast to BF16 once.
  k, n, padded_n = 256, 256, 384
  generator = torch.Generator(device=spark).manual_seed(812)

  def matrix(rows: int) -> torch.Tensor:
    values = torch.randint(
      -2, 3, (rows, k // 32, 32), generator=generator, device=spark
    )
    exponent = torch.randint(0, 6, values.shape[:-1], generator=generator, device=spark)
    return (values << exponent[..., None]).flatten(1).to(torch.bfloat16)

  x, w = matrix(m), matrix(padded_n)
  xq, sx = quantize_mxfp8(x)
  wq, sw = quantize_mxfp8(w)
  expected = (x.double() @ w[:n].double().t()).bfloat16()
  actual = adaptive_mx_up_gemm(xq, sx, wq, sw, n)

  torch.testing.assert_close(actual, expected, rtol=0, atol=0)
  assert actual.stride() == ((padded_n if padded else n), 1)
