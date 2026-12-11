import os

import pytest
import torch
from torch import nn

from ideogram4 import checkpoint_fp8 as fp8
from ideogram4.quantized_loading import Fp8Linear


@pytest.mark.parametrize(
  "backend,legacy,expected",
  [
    (None, None, "auto"),
    (None, "0", "torch"),
    (None, "1", "quack"),
    ("auto", "1", "auto"),
    ("flex", "0", "flex"),
    ("quack", None, "quack"),
    ("torch", None, "torch"),
  ],
)
def test_backend_configuration(monkeypatch, backend, legacy, expected):
  for name, value in (
    ("IDEOGRAM_FP8_BACKEND", backend),
    ("IDEOGRAM_QUACK_FP8", legacy),
  ):
    if value is None:
      monkeypatch.delenv(name, raising=False)
    else:
      monkeypatch.setenv(name, value)
  assert fp8.requested_fp8_backend() == expected


@pytest.mark.parametrize(
  "name,value", [("IDEOGRAM_FP8_BACKEND", "bad"), ("IDEOGRAM_QUACK_FP8", "yes")]
)
def test_invalid_backend_configuration(monkeypatch, name, value):
  monkeypatch.delenv("IDEOGRAM_FP8_BACKEND", raising=False)
  monkeypatch.delenv("IDEOGRAM_QUACK_FP8", raising=False)
  monkeypatch.setenv(name, value)
  with pytest.raises(ValueError, match=name):
    fp8.requested_fp8_backend()


def test_auto_flex_capability_and_stable_fallback(monkeypatch):
  monkeypatch.delenv("IDEOGRAM_FP8_BACKEND", raising=False)
  monkeypatch.delenv("IDEOGRAM_QUACK_FP8", raising=False)
  monkeypatch.setattr(torch.version, "cuda", "13.0")
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 1))
  monkeypatch.setattr(fp8, "quack_backend", lambda device: (None, None))
  monkeypatch.setattr(fp8, "_has_flex_build", lambda: False)
  assert fp8.resolve_fp8_backend(torch.device("cuda")) == "torch"
  monkeypatch.setenv("IDEOGRAM_FP8_BACKEND", "flex")
  with pytest.raises(RuntimeError, match="(?i)flex"):
    fp8.resolve_fp8_backend(torch.device("cuda"))
  monkeypatch.delenv("IDEOGRAM_FP8_BACKEND")
  monkeypatch.setattr(fp8, "_has_flex_build", lambda: True)
  assert fp8.resolve_fp8_backend(torch.device("cuda")) == "flex"
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
  assert fp8.resolve_fp8_backend(torch.device("cuda")) == "flex"
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
  assert fp8.resolve_fp8_backend(torch.device("cuda")) == "torch"


@pytest.mark.parametrize(
  "shape,capability,expected",
  [
    ((4608, 12288), (12, 1), True),
    ((12288, 4608), (12, 1), True),
    ((4608, 13824), (12, 1), True),
    ((4608, 4608), (12, 1), True),
    ((4096, 4096), (12, 1), False),
    ((4608, 12288), (9, 0), True),
    ((4608, 12288), (10, 0), True),
    ((4608, 12288), (8, 9), False),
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
  "m,backend,expected_backend",
  [
    (15, "flex", "torch"),
    (16, "flex", "flex"),
    (17, "flex", "flex"),
    (24577, "flex", "flex"),
    (16, "quack", "quack"),
    (16, "torch", "torch"),
  ],
)
def test_dispatch_pack_scales_and_bias(monkeypatch, m, backend, expected_backend):
  # Small CPU substitutes exercise the production forward, including padded rows.
  monkeypatch.setattr(fp8, "MIN_QUACK_ROWS", 16)
  layer = fp8._CheckpointFP8Linear.__new__(fp8._CheckpointFP8Linear)
  nn.Module.__init__(layer)
  layer.in_features, layer.out_features = 16, 16
  layer.backend = backend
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

  def flex(a, b, sa, sb):
    seen.append("flex")
    assert sa.dtype == sb.dtype == torch.float32
    assert sa.ndim == sb.ndim == 2
    return calculate(a, b, sa, sb)

  def torch_mm(a, b, *, scale_a, scale_b, out_dtype, use_fast_accum):
    seen.append("torch")
    return calculate(a, b, scale_a, scale_b)

  monkeypatch.setattr(fp8, "quack_backend", lambda device: (quack, "default"))
  monkeypatch.setattr(fp8, "flex_backend", lambda: flex)
  monkeypatch.setattr(torch, "_scaled_mm", torch_mm)
  x = torch.ones(m, 16, dtype=torch.bfloat16)
  actual = layer(x)
  expected = (16 * layer.weight_scale).bfloat16() + layer.bias
  torch.testing.assert_close(actual, expected.expand(m, -1), rtol=0, atol=0)
  assert seen == [expected_backend]
  assert layer(x[:0]).shape == (0, 16)


@pytest.mark.skipif(
  os.environ.get("IDEOGRAM_TEST_QUACK_GPU") != "1", reason="explicit GPU test only"
)
@torch.inference_mode()
def test_gpu_production_quack(monkeypatch):
  assert torch.version.cuda is not None and torch.cuda.get_device_capability() >= (9, 0)
  monkeypatch.setenv("IDEOGRAM_FP8_BACKEND", "quack")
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


@pytest.mark.skipif(
  os.environ.get("IDEOGRAM_TEST_QUACK_GPU") != "1", reason="explicit GPU test only"
)
@torch.inference_mode()
def test_gpu_flex_precision_and_fresh_scale_captures(monkeypatch):
  assert torch.version.cuda is not None and torch.cuda.get_device_capability() >= (9, 0)
  monkeypatch.setenv("IDEOGRAM_FP8_BACKEND", "flex")
  monkeypatch.setattr(fp8, "QUACK_SHAPES", {(512, 144)})
  monkeypatch.setattr(fp8, "MIN_QUACK_ROWS", 160)
  layer = Fp8Linear(512, 144, bias=False, compute_dtype=torch.bfloat16).cuda()
  layer.weight.zero_()
  layer.weight[0, :2] = torch.tensor([20, 6], device="cuda").to(layer.weight.dtype)
  layer.weight_scale.fill_(0.5)
  model = nn.Sequential(layer)
  assert fp8.enable_checkpoint_fp8_compute(model) == 1

  activation = torch.zeros((160, 512), device="cuda", dtype=torch.float8_e4m3fn)
  activation[0, :2] = torch.tensor([20, 6], device="cuda").to(activation.dtype)
  scales = torch.full((160, 1), 0.5, device="cuda")
  monkeypatch.setattr(fp8, "pack_rows", lambda rows: (activation, scales))
  x = torch.zeros((160, 512), device="cuda", dtype=torch.bfloat16)
  direct, config = fp8.quack_backend(activation.device)

  for row_scale, weight_scale in ((0.5, 0.5), (0.25, 0.75)):
    scales = torch.full_like(scales, row_scale)
    model[0].weight_scale = torch.full_like(model[0].weight_scale, weight_scale)
    actual = model(x)
    expected = direct(
      activation,
      model[0].weight.t(),
      sa=scales.view(-1),
      sb=model[0].weight_scale,
      out_dtype=torch.bfloat16,
      tuned=False,
      config=config,
    )["D"]
    flex = fp8.flex_backend()(
      activation, model[0].weight.t(), scales, model[0].weight_scale[None, :]
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(flex, expected, rtol=0, atol=0)
    assert torch.count_nonzero(actual[1:]) == 0
    if row_scale == 0.5:
      assert actual[0, 0].item() == 109
