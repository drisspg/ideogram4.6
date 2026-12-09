import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("triton")

from ideogram4.nf4_gemm import _quantize_nf4_activations, nf4_linear


@pytest.fixture
def codebook():
  if (
    not torch.version.cuda
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 8
  ):
    pytest.skip("NF4 GEMM requires NVIDIA BF16 tensor cores")
  from bitsandbytes.functional import get_4bit_type

  return get_4bit_type("nf4", device="cpu").double()


def reference_quantize(x, codebook):
  blocks = x.double().reshape(-1, 64)
  scales = blocks.abs().amax(dim=1)
  # Exhaustive nearest neighbor; argmin chooses the first index for ties.
  normalized = blocks / torch.where(scales == 0, 1, scales)[:, None]
  indices = (normalized[:, :, None] - codebook).abs().argmin(dim=2)
  return indices, scales


def test_activation_bytes_match_nearest_nf4_with_block_scales(codebook):
  # Test the BF16 values on both sides of all 15 nearest-neighbor boundaries.
  midpoints = ((codebook[:-1] + codebook[1:]) / 2).bfloat16()
  low = midpoints.nextafter(torch.full_like(midpoints, -torch.inf))
  high = midpoints.nextafter(torch.full_like(midpoints, torch.inf))
  block = torch.cat(
    [codebook.bfloat16(), low, midpoints, high, torch.zeros(3).bfloat16()]
  )
  x = torch.stack([block, torch.zeros_like(block), -4 * block])
  indices, scales = reference_quantize(x, codebook)
  expected = ((indices[:, ::2] << 4) | indices[:, 1::2]).byte()
  packed, actual_scales = _quantize_nf4_activations(x.cuda())
  torch.testing.assert_close(actual_scales.cpu(), scales.float(), rtol=0, atol=0)
  torch.testing.assert_close(packed.cpu(), expected, rtol=0, atol=0)
  assert packed[0, :8].tolist() == list(range(0x01, 0xF0, 0x22))
  assert packed[1].tolist() == [0x77] * 32


@pytest.mark.parametrize(
  "shape,n,bias", [((1, 64), 1, False), ((2, 33, 192), 69, True)]
)
def test_w4a4_matches_dense_dequantization_of_both_operands(shape, n, bias, codebook):
  rng = torch.Generator().manual_seed(19)
  k = shape[-1]
  x = torch.randn(shape, dtype=torch.bfloat16, generator=rng)
  x.reshape(-1, 64)[-1, :32] = 0
  a_indices, a_scales = reference_quantize(x, codebook)
  a = (
    (codebook[a_indices].float() * a_scales.float()[:, None]).bfloat16().reshape(shape)
  )
  w_indices = torch.randint(16, (n, k), dtype=torch.uint8, generator=rng)
  packed = ((w_indices[:, ::2] << 4) | w_indices[:, 1::2]).reshape(-1, 1)
  w_scales = torch.rand((n, k // 64), generator=rng)
  w = (
    codebook[w_indices.long()].float() * w_scales.repeat_interleave(64, 1)
  ).bfloat16()
  b = torch.randn(n, generator=rng).bfloat16() if bias else None
  b_gpu = b.cuda() if b is not None else None
  actual = nf4_linear(
    x.cuda(),
    packed.cuda(),
    w_scales.cuda(),
    codebook.float().cuda(),
    b_gpu,
    quantize_activations=True,
  ).cpu()
  reference = F.linear(a.double(), w.double(), b.double() if bias else None)
  dense = F.linear(a.cuda(), w.cuda(), b_gpu).cpu()
  assert actual.shape == reference.shape and actual.dtype == x.dtype
  error = (actual.double() - reference).abs()
  dense_error = (dense.double() - reference).abs()
  # Allow FP32 accumulation and a final BF16 rounding (including cancellation).
  accumulation = (
    k * torch.finfo(torch.float32).eps * F.linear(a.double().abs(), w.double().abs())
  )
  assert torch.all(error <= torch.finfo(x.dtype).eps * reference.abs() + accumulation)
  assert error.mean() <= dense_error.mean() + accumulation.mean()
