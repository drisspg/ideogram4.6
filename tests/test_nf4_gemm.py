import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("triton")

from ideogram4.nf4_gemm import nf4_linear


@pytest.fixture(autouse=True)
def require_cuda_bf16():
  if (
    not torch.version.cuda
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 8
  ):
    pytest.skip("NF4 GEMM requires NVIDIA BF16 tensor cores")


def test_high_nibble_first_and_row_major_scales():
  # NF4 indices 0 and 15 denote -1 and +1. Reverse their order in row 1.
  packed = torch.tensor(
    [[0x0F] * 64, [0xF0] * 64], device="cuda", dtype=torch.uint8
  ).reshape(-1, 1)
  scales = torch.tensor([1, 2, 4, 8], device="cuda", dtype=torch.float32)
  code = torch.zeros(16, device="cuda")
  code[0], code[15] = -1, 1
  x = torch.eye(128, device="cuda", dtype=torch.bfloat16)[[0, 1, 63, 64, 65, 127]]
  expected = torch.tensor(
    [[-1, 4], [1, -4], [1, -4], [-2, 8], [2, -8], [2, -8]], device="cuda", dtype=x.dtype
  )
  torch.testing.assert_close(
    nf4_linear(x, packed, scales, code), expected, rtol=0, atol=0
  )


@pytest.mark.parametrize(
  "shape,n,bias",
  [((1, 64), 1, False), ((2, 17, 192), 65, True), ((131, 320), 129, False)],
)
def test_projection_matches_bf16_weights_with_tile_tails(shape, n, bias):
  generator = torch.Generator(device="cuda").manual_seed(17)
  options = {"generator": generator, "device": "cuda"}
  k = shape[-1]
  indices = torch.randint(16, (n, k), dtype=torch.uint8, **options)
  packed = ((indices[:, ::2] << 4) | indices[:, 1::2]).reshape(-1, 1)
  scales = torch.rand(n, k // 64, **options)
  # Noncanonical table: all 16 values come from the supplied checkpoint LUT.
  code = torch.randn(16, **options)
  weight = (code[indices.long()] * scales.repeat_interleave(64, dim=1)).bfloat16()
  x = torch.randn(shape, dtype=torch.bfloat16, **options)
  b = torch.randn(n, dtype=x.dtype, **options) if bias else None
  actual = nf4_linear(x, packed, scales.flatten(), code, b)
  dense = F.linear(x, weight, b)
  reference = F.linear(x.double(), weight.double(), b.double() if bias else None)
  assert actual.shape == reference.shape and actual.dtype == x.dtype
  error = (actual.double() - reference).abs()
  dense_error = (dense.double() - reference).abs()
  accumulation = (
    k**0.5
    * torch.finfo(torch.float32).eps
    * F.linear(x.double().abs(), weight.double().abs())
  )
  assert torch.all(error <= torch.finfo(x.dtype).eps * reference.abs() + accumulation)
  assert error.mean() <= dense_error.mean() + accumulation.mean()


@pytest.mark.parametrize(
  "invalid",
  ["unaligned_k", "fp16_input", "strided_input", "missing_scale", "short_code"],
)
def test_rejects_unsupported_input(invalid):
  k = 96 if invalid == "unaligned_k" else 128
  x = torch.zeros(
    (2, k),
    device="cuda",
    dtype=torch.float16 if invalid == "fp16_input" else torch.bfloat16,
  )
  if invalid == "strided_input":
    x = x.T.contiguous().T
  packed = torch.zeros(k, 1, device="cuda", dtype=torch.uint8)
  scales = torch.ones(2 * k // 64 - (invalid == "missing_scale"), device="cuda")
  code = torch.zeros(16 - (invalid == "short_code"), device="cuda")
  with pytest.raises((TypeError, ValueError)):
    nf4_linear(x, packed, scales, code)
