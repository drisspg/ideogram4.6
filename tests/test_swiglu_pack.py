import os

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from ideogram4 import checkpoint_fp8 as fp8
from ideogram4.quantized_loading import Fp8Linear


@pytest.fixture
def fp8_gpu() -> torch.device:
  if os.environ.get("IDEOGRAM_TEST_SWIGLU_PACK_GPU") != "1":
    pytest.skip("explicit GPU test only (IDEOGRAM_TEST_SWIGLU_PACK_GPU=1)")
  assert torch.version.cuda is not None and torch.cuda.get_device_capability() >= (9, 0)
  pytest.importorskip("triton")
  return torch.device("cuda")


def test_packed_projection_preserves_logical_shape_and_bias(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  # The checkpoint wrapper normally validates CUDA, so supply a CPU GEMM here.
  down = fp8._CheckpointFP8Linear.__new__(fp8._CheckpointFP8Linear)
  nn.Module.__init__(down)
  down.in_features = down.out_features = 16
  down.backend = "torch"
  down.register_buffer("weight", torch.eye(16).to(torch.float8_e4m3fn))
  down.register_buffer("weight_scale", torch.full((16,), 0.5))
  down.register_buffer("bias", torch.ones(16, dtype=torch.bfloat16))

  def mm(a, b, *, scale_a, scale_b, out_dtype, use_fast_accum):
    return ((a.float() @ b.float()) * scale_a * scale_b).to(out_dtype)

  monkeypatch.setattr(torch, "_scaled_mm", mm)
  x = torch.zeros((2, 3, 16), dtype=torch.bfloat16)
  x[..., 0] = torch.arange(1, 7).reshape(2, 3)
  activation, scale = fp8.pack_rows_eager(x.view(-1, 16))
  y = down.forward_packed(activation, scale, x.shape[:-1])
  torch.testing.assert_close(y, 0.5 * x + 1, rtol=0, atol=0)
  assert down.forward_swiglu(x, x) is None


def test_empty_swiglu_pack(fp8_gpu: torch.device) -> None:
  from ideogram4.rowwise_fp8 import pack_rows

  x = torch.empty((0, 12288), device=fp8_gpu, dtype=torch.bfloat16)
  q, scale = pack_rows(x, swiglu_up=x)
  assert q.shape == x.shape and q.dtype == torch.float8_e4m3fn
  assert scale.shape == (0, 1) and scale.dtype == torch.float32


def test_swiglu_pack_matches_eager_bf16_order(fp8_gpu: torch.device) -> None:
  from ideogram4.rowwise_fp8 import pack_rows

  generator = torch.Generator(device=fp8_gpu).manual_seed(65)
  gate = torch.randn((19, 12288), device=fp8_gpu, generator=generator).bfloat16()
  up = torch.randn(gate.shape, device=fp8_gpu, generator=generator).bfloat16()
  gate[:7].zero_()
  up[:7].fill_(1)
  # SiLU(16) rounds to 16. Create FP8 ties and preserve signed zero.
  gate[1, :5] = 16
  up[1, :5] = up.new_tensor([28, 0.06640625, 0.07421875, -0.07421875, -0.0])
  # Staged result 0.734375; omit the SiLU cast and it rounds to 0.73828125;
  # omit the product cast and the scale instead sees 0.736175537109375.
  gate[2, 0] = 1
  up[2, 0] = 1.0078125
  tiny = torch.finfo(torch.bfloat16).tiny
  gate[3, :3] = gate.new_tensor([tiny, -tiny, tiny / 32])
  up[3, :3] = 0.5
  # Wide finite range, including exp overflow at -89 and a BF16 product overflow.
  maximum = torch.finfo(torch.bfloat16).max
  gate[4, :3] = gate.new_tensor([-87, -88, -89])
  up[4, :3] = maximum
  gate[5, :3] = gate.new_tensor([maximum, 1, -1])
  up[5, 0] = 2
  gate[6, :3] = gate.new_tensor([float("nan"), float("inf"), -float("inf")])

  expected_q, expected_scale = fp8.pack_rows_eager(F.silu(gate) * up)
  q, scale = pack_rows(gate, swiglu_up=up)
  assert q.shape == (32, 12288) and q.dtype == torch.float8_e4m3fn and q.is_contiguous()
  assert scale.shape == (32, 1) and scale.dtype == torch.float32
  torch.testing.assert_close(scale, expected_scale, rtol=0, atol=0, equal_nan=True)
  # E4M3FN NaN signs are not part of the contract. All non-NaN bytes are exact.
  bits = q.view(torch.uint8)
  expected_bits = expected_q.view(torch.uint8)
  nan_mask = (expected_bits & 0x7F) == 0x7F
  torch.testing.assert_close((bits & 0x7F) == 0x7F, nan_mask)
  torch.testing.assert_close(bits[~nan_mask], expected_bits[~nan_mask], rtol=0, atol=0)
  assert bits[1, :5].tolist() == [126, 56, 58, 186, 128]
  assert (scale[19:] == torch.finfo(torch.float32).tiny).all()
  assert not bits[0].any() and not bits[19:].any()


@pytest.mark.parametrize("backend,batch,tokens", [("torch", 2, 19), ("auto", 1, 4097)])
@torch.inference_mode()
def test_swiglu_pack_feeds_checkpoint_w2(
  fp8_gpu: torch.device,
  monkeypatch: pytest.MonkeyPatch,
  backend: str,
  batch: int,
  tokens: int,
) -> None:
  monkeypatch.setenv("IDEOGRAM_FP8_BACKEND", backend)
  k, n = 12288, 4608
  source = Fp8Linear(k, n, bias=True, compute_dtype=torch.bfloat16).to(fp8_gpu)
  source.weight.fill_(1)
  source.weight[:, 1::2].fill_(-0.5)
  source.weight_scale.copy_(torch.linspace(0.01, 0.05, n))
  source.bias.copy_(torch.linspace(-1, 1, n))
  down = fp8._CheckpointFP8Linear(source, "w2")

  generator = torch.Generator(device=fp8_gpu).manual_seed(67)
  gate = torch.randn((batch, tokens, k), device=fp8_gpu, generator=generator).bfloat16()
  up = torch.randn(gate.shape, device=fp8_gpu, generator=generator).bfloat16()
  gate[:, 0].zero_()
  expected = down(F.silu(gate) * up)
  actual = down.forward_swiglu(gate, up)
  assert actual is not None and actual.shape == (batch, tokens, n)
  torch.testing.assert_close(actual, expected, rtol=0, atol=0)
  torch.testing.assert_close(
    actual[:, 0], source.bias.expand(batch, -1), rtol=0, atol=0
  )
  assert down.forward_swiglu(gate[:, ::2], up[:, ::2]) is None
  empty = down.forward_swiglu(gate[:, :0], up[:, :0])
  assert empty is not None and empty.shape == (batch, 0, n)
  assert empty.dtype == torch.bfloat16 and empty.device == gate.device
