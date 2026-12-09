import pytest
import torch

pytest.importorskip("triton")

from ideogram4.native_quant import quantize_mxfp8, quantize_nvfp4


@pytest.fixture
def blackwell():
  if (
    not torch.version.cuda
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 10
  ):
    pytest.skip("native FP4 packing requires NVIDIA Blackwell")
  return torch.device("cuda")


def test_mxfp8_minimum_scale_encodes_tiny_normal_block(blackwell):
  x = torch.full((1, 32), 2.0**-120, dtype=torch.bfloat16, device=blackwell)
  data, scales = quantize_mxfp8(x)

  # E8M0 byte zero is 2^-127, so the E4M3 payload is 2^7 (byte 0x70).
  assert (data.view(torch.uint8) == 0x70).all()
  assert not scales.view(torch.uint8).any()  # Includes both row and column padding.


@pytest.mark.parametrize(
  ("mode", "case"),
  [(mode, case) for mode in ("mxfp8", "nvfp4") for case in ("ties", "zeros")]
  + [("nvfp4", "dynamic")],
)
def test_packed_operands_match_torchao_through_scale_tile_tails(blackwell, mode, case):
  pytest.importorskip("torchao")
  from torchao.prototype.mx_formats.config import ScaleCalculationMode
  from torchao.prototype.mx_formats.mx_tensor import to_mx
  from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor

  from ideogram4.low_precision import _nvfp4_scale

  # Cross both 128-row and 4-scale tile boundaries; leave padding on both axes.
  rng = torch.Generator(device=blackwell).manual_seed(607)
  x = torch.randn((131, 288), dtype=torch.bfloat16, device=blackwell, generator=rng)
  x[1].zero_()
  if case == "zeros":
    x.zero_()
  elif case == "ties":
    x[:, ::32] *= 32
    # Probe exact and neighboring RCEIL boundaries. In NVFP4, 2688 sets the
    # global scale to one, and six sets the block scale to one for exact ties.
    x[3, :32] = 446
    x[4, :32] = 448
    x[5, :32] = 450
    x[6, 0] = 2688
    ties = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6], device=blackwell)
    x[7, :16] = torch.stack((ties, -ties), dim=1).flatten()
  if mode == "mxfp8":
    scales_ref, data_ref = to_mx(
      x, torch.float8_e4m3fn, 32, ScaleCalculationMode.RCEIL, is_swizzled_scales=True
    )
    data, scales = quantize_mxfp8(x)
  else:
    global_scale = _nvfp4_scale(x)
    expected = NVFP4Tensor.to_nvfp4(
      x, per_tensor_scale=global_scale, is_swizzled_scales=True
    )
    data_ref, scales_ref = expected.qdata.view(torch.float4_e2m1fn_x2), expected.scale
    data, scales = quantize_nvfp4(x, global_scale)
  for actual, expected in ((data, data_ref), (scales, scales_ref)):
    assert actual.dtype == expected.dtype and actual.is_contiguous()
    torch.testing.assert_close(
      actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0
    )
