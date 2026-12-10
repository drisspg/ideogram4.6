import os
from collections.abc import Callable

import pytest
import torch
from torch import Tensor, nn

from ideogram4 import autoencoder, quantized_loading
from ideogram4.autoencoder import (
  AutoEncoder,
  AutoEncoderParams,
  enable_compiled_vae_swish,
)
from ideogram4.quantized_loading import Fp8Linear, enable_compiled_fp8_dequant


@pytest.fixture(
  params=[
    "cpu",
    pytest.param(
      "cuda",
      marks=pytest.mark.skipif(
        os.environ.get("IDEOGRAM_TEST_TEXT_VAE_FUSION_GPU") != "1",
        reason="explicit SM121 Inductor correctness test only",
      ),
    ),
  ]
)
def compile_device(request, monkeypatch):
  compile_fn = torch.compile
  calls = []
  if request.param == "cpu":
    # Exercise the same Dynamo graphs and public model paths on CPU, without
    # claiming that a host test validates CUDA lowering.
    monkeypatch.setattr(autoencoder, "_supports_compiled_swish", lambda _: True)
    monkeypatch.setattr(quantized_loading, "_supports_compiled_dequant", lambda _: True)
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
