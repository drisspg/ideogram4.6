import os

import pytest
import torch

from ideogram4 import nvfp4_flex


@pytest.mark.parametrize(
  "rows,k,n,supported",
  [
    (1302, 4608, 12288, True),
    (6425, 4608, 13824, True),
    (1302, 12288, 4608, True),
    (6425, 4608, 4608, True),
    (1301, 4608, 12288, False),
    (6426, 4608, 13824, False),
    (6425, 4608, 8192, False),
  ],
)
def test_only_verified_editor_shapes_use_nvfp4_flex(rows, k, n, supported):
  assert nvfp4_flex.supports_nvfp4_flex_shape(rows, k, n) is supported


def test_nvfp4_flex_requires_verified_build_and_cuda(monkeypatch):
  def unexpected_probe(device):
    pytest.fail(f"unsupported build should not query {device}")

  monkeypatch.setattr(nvfp4_flex, "_has_flex_build", lambda: False)
  monkeypatch.setattr(torch.cuda, "get_device_capability", unexpected_probe)
  assert nvfp4_flex.nvfp4_flex_backend(torch.device("cuda:17")) is None
  assert nvfp4_flex.nvfp4_flex_backend(torch.device("cpu")) is None


def packed_operand(
  rows: int, k: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
  data = torch.zeros((rows, k // 2), device=device, dtype=torch.uint8)
  scales = torch.zeros(
    (((rows + 127) // 128) * 32, k // 4), device=device, dtype=torch.uint8
  )
  # Each operand's dequantized row 0 has 16 at K=0 and 1 at K=16.
  data[0, 0] = data[0, 8] = 0x02
  scales[0, 0], scales[0, 1] = 0x58, 0x38
  # Row 1 has 1024 = 4 * 256 at K=32; its group 2 lives at byte 18.
  data[1, 16] = 0x06
  scales[0, 18] = 0x78
  return data.view(torch.float4_e2m1fn_x2), scales.view(torch.float8_e4m3fn)


@pytest.mark.skipif(
  os.environ.get("IDEOGRAM_TEST_NVFP4_FLEX_GPU") != "1",
  reason="explicit SM121 Dec 9 nightly GPU test only",
)
@torch.inference_mode()
def test_nvfp4_flex_keeps_native_rounding_and_uses_fresh_global_scales():
  from ideogram4.native_quant import rescale_nvfp4_

  device = torch.device("cuda", torch.cuda.current_device())
  backend = nvfp4_flex.nvfp4_flex_backend(device)
  assert backend is not None, "requires a verified FlexGEMM build on SM121"
  a, sa = packed_operand(1302, 4608, device)
  w, sw = packed_operand(4608, 4608, device)
  operands = a, w.T, sa, sw
  for scale_a, scale_b, expected_diagonal in (
    # Raw row/column 0 is 257; BF16 first rounds it to 256. Scaling before
    # the first round would instead give 258 after the final BF16 cast.
    (1.00390625, 1.0, (256, 2.0**20)),
    # FP32 product alone rounds to zero. Applying each scalar in order to
    # the row/column 1 accumulator leaves a representable BF16 subnormal.
    (2.0**-75, 2.0**-75, (0, 2.0**-130)),
  ):
    ga = torch.tensor(scale_a, dtype=torch.float32, device=device)
    gb = torch.tensor(scale_b, dtype=torch.float32, device=device)
    actual = backend(*operands, ga, gb)
    native = torch._scaled_mm(*operands, out_dtype=torch.bfloat16)
    rescale_nvfp4_(native, ga, gb)
    expected = torch.zeros_like(native)
    expected[0, 0], expected[1, 1] = expected_diagonal
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual, native, atol=0, rtol=0)
