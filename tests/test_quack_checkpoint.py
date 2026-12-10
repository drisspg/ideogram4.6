import os

import pytest
import torch
from torch import nn

from ideogram4 import checkpoint_fp8 as fp8
from ideogram4.quantized_loading import Fp8Linear


def test_opt_in_validation(monkeypatch):
  monkeypatch.delenv("IDEOGRAM_QUACK_FP8", raising=False)
  assert not fp8.quack_requested()
  monkeypatch.setenv("IDEOGRAM_QUACK_FP8", "1")
  assert fp8.quack_requested()
  monkeypatch.setenv("IDEOGRAM_QUACK_FP8", "yes")
  with pytest.raises(ValueError, match="IDEOGRAM_QUACK_FP8"):
    fp8.enable_checkpoint_fp8_compute(nn.Sequential())


@pytest.mark.parametrize(
  "shape,capability,expected",
  [
    ((4608, 12288), (12, 1), True),
    ((12288, 4608), (12, 1), True),
    ((4608, 13824), (12, 1), True),
    ((4608, 4608), (12, 1), True),
    ((4096, 4096), (12, 1), False),
    ((4608, 12288), (9, 0), False),
  ],
)
def test_supported_shapes_and_device(monkeypatch, shape, capability, expected):
  monkeypatch.setattr(torch.version, "cuda", "13.0")
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
  assert fp8.supports_quack(torch.device("cuda"), *shape) is expected
  assert not fp8.supports_quack(torch.device("cpu"), *shape)


def test_unpinned_install_is_rejected(monkeypatch):
  class Distribution:
    def read_text(self, name):
      return '{"url": "https://github.com/Dao-AILab/quack", "vcs_info": {"commit_id": "wrong"}}'

  monkeypatch.setattr(fp8.metadata, "distribution", lambda name: Distribution())
  fp8.quack_backend.cache_clear()
  with pytest.raises(RuntimeError, match="pinned QuACK"):
    fp8.quack_backend(torch.device("cpu"))
  fp8.quack_backend.cache_clear()


@pytest.mark.parametrize(
  "m,enabled,expected_quack",
  [
    (15, True, False),
    (16, True, True),
    (17, True, True),
    (18, True, False),
    (16, False, False),
  ],
)
def test_dispatch_pack_scales_and_bias(monkeypatch, m, enabled, expected_quack):
  # Small CPU substitutes exercise the production forward, including padded rows.
  monkeypatch.setattr(fp8, "QUACK_ROWS", (16, 17))
  layer = fp8._CheckpointFP8Linear.__new__(fp8._CheckpointFP8Linear)
  nn.Module.__init__(layer)
  layer.in_features, layer.out_features = 16, 16
  layer.use_quack = enabled
  layer.register_buffer("weight", torch.ones(16, 16).to(torch.float8_e4m3fn))
  layer.register_buffer("weight_scale", torch.arange(1, 17, dtype=torch.float32) / 16)
  layer.register_buffer("bias", torch.ones(16, dtype=torch.bfloat16))
  seen = []

  def calculate(a, b, sa, sb):
    return ((a.float() @ b.float()) * sa.reshape(-1, 1) * sb.reshape(1, -1)).bfloat16()

  def quack(a, b, *, sa, sb, out_dtype, tuned, config):
    seen.append("quack")
    assert sa.dtype == sb.dtype == torch.float32
    assert sa.ndim == sb.ndim == 1 and out_dtype == torch.bfloat16
    assert tuned is False and config == "default"
    return {"D": calculate(a, b, sa, sb)}

  def torch_mm(a, b, *, scale_a, scale_b, out_dtype, use_fast_accum):
    seen.append("torch")
    return calculate(a, b, scale_a, scale_b)

  monkeypatch.setattr(fp8, "quack_backend", lambda device: (quack, "default"))
  monkeypatch.setattr(torch, "_scaled_mm", torch_mm)
  x = torch.ones(m, 16, dtype=torch.bfloat16)
  actual = layer(x)
  expected = (16 * layer.weight_scale).bfloat16() + layer.bias
  torch.testing.assert_close(actual, expected.expand(m, -1), rtol=0, atol=0)
  assert seen == (["quack"] if expected_quack else ["torch"])
  assert layer(x[:0]).shape == (0, 16)


@pytest.mark.skipif(
  os.environ.get("IDEOGRAM_TEST_QUACK_GPU") != "1", reason="explicit GPU test only"
)
@torch.inference_mode()
def test_gpu_production_quack(monkeypatch):
  assert torch.version.cuda is not None and torch.cuda.get_device_capability() == (
    12,
    1,
  )
  monkeypatch.setenv("IDEOGRAM_QUACK_FP8", "1")
  layer = Fp8Linear(4608, 12288, bias=True, compute_dtype=torch.bfloat16).cuda()
  layer.weight.fill_(1)
  layer.weight_scale.fill_(1 / 16)
  layer.bias.fill_(1)
  model = nn.Sequential(layer)
  assert fp8.enable_checkpoint_fp8_compute(model) == 1
  x = torch.ones((4096, 4608), device="cuda", dtype=torch.bfloat16)
  actual = model(x)
  assert actual.shape == (4096, 12288) and actual.dtype == torch.bfloat16
  torch.testing.assert_close(actual, torch.full_like(actual, 289), rtol=0, atol=0)
