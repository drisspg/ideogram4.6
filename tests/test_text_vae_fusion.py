import os
from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor, nn
from torch._inductor import list_options

from ideogram4 import autoencoder, quantized_loading
from ideogram4.autoencoder import (
  AutoEncoder,
  AutoEncoderParams,
  enable_compiled_vae_swish,
)
from ideogram4.quantized_loading import Fp8Linear, enable_compiled_fp8_dequant


gpu_fusion_test = pytest.mark.skipif(
  os.environ.get("IDEOGRAM_TEST_TEXT_VAE_FUSION_GPU") != "1",
  reason="explicit SM90+ fusion correctness test only",
)


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=gpu_fusion_test)])
def compile_device(request, monkeypatch):
  compile_fn = torch.compile
  calls = []
  if request.param == "cpu":
    # Exercise the same Dynamo graphs and public model paths on CPU, without
    # claiming that a host test validates CUDA lowering.
    monkeypatch.setattr(autoencoder, "_supports_compiled_swish", lambda _: True)
    monkeypatch.setattr(quantized_loading, "_supports_compiled_dequant", lambda _: True)
    monkeypatch.setattr("torch._inductor.list_options", lambda: ["strict_pointwise"])
    device = torch.device("cpu")
  else:
    device = torch.device("cuda", torch.cuda.current_device())

  def compile_and_record(fn: Callable[..., Tensor], **options):
    if device.type == "cpu":
      options.pop("options")
      options["backend"] = "aot_eager"
    compiled = compile_fn(fn, **options)

    def run(*args):
      out = compiled(*args)
      calls.append((args, out))
      return out

    return run

  monkeypatch.setattr(torch, "compile", compile_and_record)
  if device.type == "cuda" and "strict_pointwise" not in list_options():
    from ideogram4 import vae_swish

    fused = vae_swish.fused_bf16_swish

    def fused_and_record(x):
      out = fused(x)
      calls.append(((x,), out))
      return out

    monkeypatch.setattr(vae_swish, "fused_bf16_swish", fused_and_record)
  return device, calls


def _tiny_vae(device: torch.device) -> AutoEncoder:
  return (
    AutoEncoder(
      AutoEncoderParams(
        resolution=8, ch=32, ch_mult=[1], num_res_blocks=1, z_channels=4
      )
    )
    .to(device=device, dtype=torch.bfloat16)
    .eval()
  )


def test_cpu_models_do_not_opt_into_cuda_compilation(monkeypatch):
  def unexpected(*args, **kwargs):
    pytest.fail("CPU models must not try to compile or query GPU capability")

  monkeypatch.setattr(torch, "compile", unexpected)
  monkeypatch.setattr(torch.cuda, "get_device_capability", unexpected)
  assert enable_compiled_fp8_dequant(Fp8Linear(4, 4, False, torch.bfloat16)) == 0
  assert enable_compiled_vae_swish(_tiny_vae(torch.device("cpu"))) == 0


def test_text_fp8_linear_preserves_scale_rounding_and_is_local(compile_device):
  device, calls = compile_device
  width = 4096 if device.type == "cuda" else 4
  layer = (
    Fp8Linear(width, width, bias=True, compute_dtype=torch.bfloat16).to(device).eval()
  )
  assert layer.bias is not None
  weight = torch.zeros_like(layer.weight, dtype=torch.float32)
  values = torch.tensor([[1.5, -3.0], [3.0, 1.5]], device=device)
  scales = torch.tensor([1.003, 0.998], device=device)
  weight[:2, :2] = values
  layer.weight.copy_(weight.to(layer.weight.dtype))
  layer.weight_scale.fill_(1.0)
  layer.weight_scale[:2] = scales
  layer.bias.zero_()
  layer.bias[:2] = torch.tensor([0.125, -0.25], device=device)
  x = torch.zeros(2, width, dtype=torch.bfloat16, device=device)
  x[:, :2] = torch.eye(2, device=device)

  other = (
    Fp8Linear(width, width, bias=True, compute_dtype=torch.bfloat16).to(device).eval()
  )
  other.load_state_dict(layer.state_dict())
  eager_reference = torch.zeros_like(x)
  # Identity input exposes the two stored weight entries, followed by bias.
  dequantized = (values.double() * scales.bfloat16().double()[:, None]).bfloat16()
  eager_reference[:, :2] = (dequantized.T.double() + layer.bias[:2].double()).bfloat16()
  late_scale = (values.double() * scales.double()[:, None]).bfloat16()
  assert not torch.equal(late_scale, dequantized)

  assert enable_compiled_fp8_dequant(nn.Sequential(layer)) == 1
  with torch.no_grad():
    torch.testing.assert_close(layer(x), eager_reference, atol=0, rtol=0)
    assert len(calls) == 1
    torch.testing.assert_close(other(x), eager_reference, atol=0, rtol=0)
    # A different input dtype must still follow Fp8Linear's eager cast policy.
    torch.testing.assert_close(layer(x.float()), other(x.float()), atol=0, rtol=0)
  torch.testing.assert_close(layer(x), eager_reference, atol=0, rtol=0)
  assert len(calls) == 1


def test_vae_encoder_and_decoder_preserve_sigmoid_rounding_and_are_local(
  compile_device,
):
  device, calls = compile_device
  model = _tiny_vae(device)
  other = _tiny_vae(device)
  other.load_state_dict(model.state_dict())
  dtype = model.encoder.conv_in.weight.dtype
  image = torch.linspace(-1, 1, 3 * 8 * 6, device=device, dtype=dtype).reshape(
    1, 3, 8, 6
  )
  latent = torch.linspace(-1, 1, 4 * 5 * 7, device=device, dtype=dtype).reshape(
    1, 4, 5, 7
  )

  # This BF16 input discriminates rounding after sigmoid from a SiLU-style
  # FP32 multiply followed by one final cast. Exercise a real VAE swish site.
  def witness(_module, _args, output):
    return torch.full_like(output, -0.6875)

  model.encoder.norm_out.register_forward_hook(witness)
  other.encoder.norm_out.register_forward_hook(witness)
  assert enable_compiled_vae_swish(model) == 9
  with torch.no_grad():
    torch.testing.assert_close(
      model.encoder(image), other.encoder(image), atol=0, rtol=0
    )
    torch.testing.assert_close(
      model.decoder(latent), other.decoder(latent), atol=0, rtol=0
    )

  # Every encoder/decoder resnet has two swishes, plus one final swish per side.
  assert len(calls) == 16
  witnesses = 0
  for (x,), actual in calls:
    torch.testing.assert_close(actual, x * x.sigmoid(), atol=0, rtol=0)
    if torch.equal(x, torch.full_like(x, -0.6875)):
      sigmoid64 = 1 / (1 + (-x.double()).exp())
      expected = (x.double() * sigmoid64.bfloat16().double()).bfloat16()
      assert not torch.equal(expected, (x.double() * sigmoid64).bfloat16())
      torch.testing.assert_close(actual, expected, atol=0, rtol=0)
      witnesses += 1
  assert witnesses == 1

  with torch.no_grad():
    x = image.transpose(-1, -2)
    assert not x.is_contiguous()
    torch.testing.assert_close(model.encoder.swish(x), x * x.sigmoid(), atol=0, rtol=0)
    x = image.float()
    torch.testing.assert_close(model.encoder.swish(x), x * x.sigmoid(), atol=0, rtol=0)
    x = torch._neg_view(image)
    torch.testing.assert_close(model.encoder.swish(x), x * x.sigmoid(), atol=0, rtol=0)

  x = image.clone().requires_grad_()
  actual_grad = torch.autograd.grad(model.encoder.swish(x).sum(), x)[0]
  eager_grad = torch.autograd.grad((x * x.sigmoid()).sum(), x)[0]
  torch.testing.assert_close(actual_grad, eager_grad, atol=0, rtol=0)
  assert len(calls) == 16


@pytest.mark.parametrize(
  ("version", "capability", "enabled"),
  [
    pytest.param("2.12.0+cu130", (12, 1), 9, id="stable-sm121"),
    pytest.param("2.12.0+cu130", (9, 0), 9, id="stable-sm90"),
    pytest.param("2.11.0+cu130", (12, 1), 0, id="unsupported-torch"),
    pytest.param("2.12.0+cu130", (8, 9), 0, id="unsupported-device"),
  ],
)
def test_vae_swish_without_strict_inductor_respects_runtime_support(
  monkeypatch, version, capability, enabled
):
  pytest.importorskip("triton")

  def unexpected_compile(*args, **kwargs):
    pytest.fail("torch.compile must not be used without strict_pointwise")

  monkeypatch.setattr(torch, "compile", unexpected_compile)
  monkeypatch.setattr(torch, "__version__", version)
  monkeypatch.setattr(torch.version, "cuda", "13.0")
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: capability)
  monkeypatch.setattr("torch._inductor.list_options", lambda: [])
  model = _tiny_vae(torch.device("cpu"))
  param = SimpleNamespace(device=torch.device("cuda", 0))
  monkeypatch.setattr(model, "parameters", lambda: iter([param]))
  assert enable_compiled_vae_swish(model) == enabled


@gpu_fusion_test
@pytest.mark.parametrize("offset", [0, 1], ids=["aligned", "misaligned-with-tail"])
@torch.no_grad()
def test_stable_vae_swish_matches_every_bf16_bit_pattern(offset, monkeypatch):
  if "strict_pointwise" in list_options():
    pytest.skip("the stable swish path requires PyTorch without strict_pointwise")

  def unexpected_compile(*args, **kwargs):
    pytest.fail("stable VAE swish must not attempt to use torch.compile")

  monkeypatch.setattr(torch, "compile", unexpected_compile)
  device = torch.device("cuda", torch.cuda.current_device())
  model = _tiny_vae(device)
  assert enable_compiled_vae_swish(model) == 9

  bits = torch.arange(1 << 16, device=device, dtype=torch.int32).to(torch.int16)
  x = bits.view(torch.bfloat16)
  if offset:
    storage = torch.zeros(x.numel() + 2, device=device, dtype=x.dtype)
    storage[1:-1].copy_(x)
    x = storage[1:]

  expected = x * x.sigmoid()
  actual = model.encoder.swish(x)
  finite = x.isfinite()
  actual_bits = actual.view(torch.int16)[finite]
  expected_bits = expected.view(torch.int16)[finite]
  different = actual_bits != expected_bits
  bad_inputs = x.view(torch.int16)[finite][different][:12].tolist()
  assert not bad_inputs, (
    f"{different.sum().item()} finite BF16 mismatches; first inputs: "
    f"{[f'{value & 0xFFFF:04x}' for value in bad_inputs]}"
  )
  torch.testing.assert_close(
    actual[~finite], expected[~finite], atol=0, rtol=0, equal_nan=True
  )
