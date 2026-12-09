import bitsandbytes as bnb
import pytest
import torch
from torch import nn

from ideogram4.constants import (
  INPUT_IMAGE_LATENT_INDICATOR,
  LLM_TOKEN_INDICATOR,
  OUTPUT_IMAGE_INDICATOR,
)
from ideogram4.low_precision import (
  AdaptiveOutputPaddedLinear,
  configure_transformer_precision,
  fuse_nf4_blocks,
)
from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer
from ideogram4.quantized_loading import Fp8Linear


def test_bf16_materializes_weight_only_fp8_without_changing_predictions():
  model = nn.Sequential(Fp8Linear(2, 3, bias=True, compute_dtype=torch.bfloat16))
  model[0].weight.copy_(torch.tensor([[1.0, 2.0], [-4.0, 8.0], [4.0, -2.0]]))
  model[0].weight_scale.copy_(torch.tensor([0.5, 1.5, 2.0]))
  model[0].bias.copy_(torch.tensor([1.0, 2.0, 3.0]))
  x = torch.tensor([[2.0, -1.0]], dtype=torch.bfloat16)
  expected = model(x)
  configure_transformer_precision(model, "bf16", dtype=torch.bfloat16)
  assert isinstance(model[0], nn.Linear)
  torch.testing.assert_close(model(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("leave_dense", [False, True], ids=["packed", "mixed"])
@torch.inference_mode()
def test_fused_nf4_block_reuses_packed_storage_and_rejects_dense_weights(leave_dense):
  if (
    not torch.version.cuda
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() < (8, 0)
  ):
    pytest.skip("NF4 needs CUDA BF16 tensor cores")
  config = Ideogram4_6Config(
    emb_dim=128,
    num_heads=2,
    num_layers=1,
    intermediate_size=256,
    adanln_dim=32,
    llm_features_dim=64,
  )
  model = Ideogram4_6Transformer(config)
  block = model.layers[0]
  # One-hot rows expose exact decoded weights without accumulation-order noise.
  expected = {}
  for name, layer in list(block.named_modules()):
    if not isinstance(layer, nn.Linear) or not name.startswith(
      ("attention.", "feed_forward.")
    ):
      continue
    if leave_dense and name == "feed_forward.w3":
      continue
    k, n = layer.in_features, layer.out_features
    quantized = bnb.nn.Linear4bit(
      k,
      n,
      bias=False,
      quant_type="nf4",
      compress_statistics=False,
      compute_dtype=torch.bfloat16,
    ).cuda()
    block.set_submodule(name, quantized)
    x = torch.eye(k, dtype=torch.bfloat16, device="cuda").unsqueeze(0)
    expected[name] = x, quantized(x), quantized.weight.data_ptr(), k * n
  if leave_dense:
    with pytest.raises(ValueError, match=r"feed_forward.w3"):
      fuse_nf4_blocks(model)
    return
  fuse_nf4_blocks(model)
  for name, (x, output, pointer, count) in expected.items():
    projection = block.get_submodule(name)
    assert projection.packed.data_ptr() == pointer
    assert (
      projection.packed.dtype == torch.uint8 and projection.packed.numel() == count // 2
    )
    assert not any(t.numel() >= count for t in projection.state_dict().values())
    torch.testing.assert_close(projection(x), output, atol=0, rtol=0)


def test_rejects_nf4_instead_of_quantizing_its_packed_bytes():
  model = nn.Sequential(bnb.nn.Linear4bit(32, 32))
  with pytest.raises(ValueError, match="cannot consume NF4"):
    configure_transformer_precision(model, "mxfp8", dtype=torch.bfloat16)


@pytest.mark.parametrize("mode", ["fp8", "fp8_row", "mxfp8", "nvfp4"])
def test_rejects_cpu_quantization_target_before_materializing_weights(mode):
  packed = Fp8Linear(2, 3, bias=False, compute_dtype=torch.bfloat16)
  model = nn.Sequential(packed, nn.Linear(128, 1152, dtype=torch.bfloat16))
  with pytest.raises(ValueError, match=rf"{mode}.*CUDA.*cpu"):
    configure_transformer_precision(model, mode, dtype=torch.bfloat16)
  assert model[0] is packed


def test_checks_capability_of_each_quantization_target(monkeypatch):
  packed = Fp8Linear(2, 3, bias=False, compute_dtype=torch.bfloat16)
  model = nn.Sequential(packed, nn.Linear(128, 1152), nn.Linear(128, 1152))
  devices = {id(model[i].weight): torch.device(f"cuda:{i}") for i in (1, 2)}
  monkeypatch.setattr(nn.Parameter, "device", property(lambda w: devices[id(w)]))
  monkeypatch.setattr(torch.version, "cuda", "12.8")
  monkeypatch.setattr(
    torch.cuda,
    "get_device_capability",
    lambda device=None: (9, 0) if device == devices[id(model[2].weight)] else (10, 0),
  )
  with pytest.raises(ValueError, match=r"mxfp8.*10\.0.*cuda:2"):
    configure_transformer_precision(model, "mxfp8", dtype=torch.bfloat16)
  assert model[0] is packed


@pytest.mark.parametrize("tokens", [2, 3])
def test_padded_linear_preserves_output_on_either_side_of_threshold(tokens):
  layer = nn.Linear(4, 8)
  target = AdaptiveOutputPaddedLinear(layer, padded_out=16, token_threshold=2)
  x = torch.arange(tokens * 4, dtype=torch.float32).reshape(1, tokens, 4)
  torch.testing.assert_close(target(x), layer(x))


def _require_accelerator(mode):
  if torch.version.cuda is None or not torch.cuda.is_available():
    pytest.skip("NVIDIA hardware required")
  capability = torch.cuda.get_device_capability()
  if capability < (
    (9, 0) if mode == "fp8_row" else (8, 9) if mode == "fp8" else (10, 0)
  ):
    pytest.skip(f"{mode} not supported on SM {capability}")
  pytest.importorskip("torchao")


@pytest.mark.parametrize(
  ("mode", "all_zero", "weight_only"),
  [
    (mode, False, False)
    for mode in (
      "fp8",
      "fp8_row",
      "mxfp8",
      "mxfp8_floor",
      "mxfp8_even",
      "mxfp8_ceil",
      "nvfp4",
    )
  ]
  + [(mode, True, False) for mode in ("fp8", "fp8_row", "mxfp8", "nvfp4")]
  + [("fp8_row", False, True)],
)
@torch.no_grad()
def test_cuda_linear_prediction(mode, all_zero, weight_only):
  _require_accelerator(mode)
  model = nn.Sequential(nn.Linear(128, 1152, device="cuda", dtype=torch.bfloat16))
  # ±1 input/weight values admit an exact reconstruction in every format.
  # Include bias and an odd sequence length, as in packed reference edits.
  model[0].weight.fill_(1)
  model[0].weight[::2, ::2] = -1
  model[0].weight[1].zero_()
  if all_zero:
    model[0].weight.zero_()
  model[0].bias.fill_(0.5)
  if weight_only:
    packed = Fp8Linear(128, 1152, bias=True, compute_dtype=torch.bfloat16).cuda()
    packed.weight.copy_(model[0].weight)
    packed.weight_scale.fill_(0.5)
    packed.bias.copy_(model[0].bias)
    model[0] = packed
  x = torch.ones(1, 19, 128, device="cuda", dtype=torch.bfloat16)
  x[:, ::2, 1::2] = -1
  expected = model(x)
  configure_transformer_precision(model, mode, dtype=torch.bfloat16)
  assert type(model[0].weight) is not nn.Parameter
  # Allow two BF16 rounding steps for dynamic NVFP4's outer tensor scales.
  actual = model(x)
  assert torch.isfinite(actual).all()
  torch.testing.assert_close(
    actual, expected, rtol=2 * torch.finfo(x.dtype).eps, atol=0
  )
  if mode == "nvfp4" and not all_zero:
    # A zero activation with nonzero weights must return exactly the bias.
    actual = model(torch.zeros_like(x))
    torch.testing.assert_close(actual, model[0].bias.expand_as(actual), rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["fp8", "fp8_row", "mxfp8", "nvfp4"])
@torch.no_grad()
def test_cuda_denoiser_with_and_without_references(mode):
  _require_accelerator(mode)
  config = Ideogram4_6Config(
    emb_dim=1152,
    num_heads=9,
    intermediate_size=1536,
    num_layers=1,
    llm_features_dim=128,
  )
  with torch.device("cuda"):
    torch.manual_seed(46)
    model = Ideogram4_6Transformer(config).bfloat16().eval()
    x = torch.randn(1, 19, config.in_channels)
    llm = torch.randn(1, 19, config.llm_features_dim)
    refs = torch.randn(1, 19, config.ref_in_channels)
    indicator = torch.full((1, 19), OUTPUT_IMAGE_INDICATOR)
    indicator[:, :7] = LLM_TOKEN_INDICATOR
    positions = torch.arange(19).reshape(1, -1, 1).expand(-1, -1, 3)
    args = {
      "x": x,
      "llm_features": llm,
      "ref_latents": refs,
      "t": torch.tensor([0.7]),
      "position_ids": positions,
      "segment_ids": torch.zeros_like(indicator),
    }
    configure_transformer_precision(model, mode, dtype=torch.bfloat16)
    generated = model(indicator=indicator, **args)
    indicator[:, 7:11] = INPUT_IMAGE_LATENT_INDICATOR
    edited = model(indicator=indicator, **args)
    assert torch.isfinite(generated).all() and torch.isfinite(edited).all()
    assert not torch.equal(generated[:, 11:], edited[:, 11:])
