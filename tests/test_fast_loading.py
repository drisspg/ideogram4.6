"""Exercise the release loaders with small local checkpoints (no weights download)."""

import json
from pathlib import Path
from types import SimpleNamespace

import bitsandbytes as bnb
import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
  BitsAndBytesConfig,
  PreTrainedTokenizerFast,
  Qwen3VLConfig,
  Qwen3VLForConditionalGeneration,
  Qwen3VLModel,
)

from ideogram4.lora_magic_prompt import build_generative_model
from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer
from ideogram4.pipeline_ideogram4_6 import (
  _build_transformer,
  _load_qwen3_vl,
  _load_safetensors_state_dict,
)
from ideogram4.quantized_loading import (
  FP8_TEXT_ENCODER_CONFIG_FLAG,
  Fp8Linear,
  quantize_weight_to_fp8,
)


@pytest.mark.parametrize(
  ("target", "staged"),
  [("cpu", False), ("cuda:0", False), ("cuda:1", True), ("cuda", True)],
)
def test_only_gb10_stages_mapped_weights(
  monkeypatch: pytest.MonkeyPatch, target: str, staged: bool
) -> None:
  mapped = torch.ones(1)
  monkeypatch.setattr(
    "ideogram4.pipeline_ideogram4_6.load_file", lambda _: {"w": mapped}
  )
  devices = {
    torch.device("cuda:0"): SimpleNamespace(name="NVIDIA H100", major=9, minor=0),
    torch.device("cuda:1"): SimpleNamespace(name="NVIDIA GB10", major=12, minor=1),
  }
  monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
  monkeypatch.setattr(torch.cuda, "get_device_properties", devices.__getitem__)
  loaded = _load_safetensors_state_dict("weights.safetensors", torch.device(target))
  assert (loaded["w"].data_ptr() != mapped.data_ptr()) == staged


@pytest.fixture
def qwen_config(tmp_path: Path) -> Qwen3VLConfig:
  torch.manual_seed(23)
  tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"a": 0})))
  tokenizer.save_pretrained(tmp_path / "tokenizer")
  return Qwen3VLConfig(
    text_config={
      "hidden_size": 32,
      "num_hidden_layers": 1,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "intermediate_size": 32,
      "head_dim": 8,
      "vocab_size": 32,
      "rope_theta": 10000.0,
    },
    vision_config={
      "hidden_size": 32,
      "depth": 1,
      "num_heads": 4,
      "intermediate_size": 32,
      "out_hidden_size": 32,
    },
  )


def test_local_dense_bf16_qwen_matches_hf_without_mmap_transfer(
  tmp_path: Path, qwen_config: Qwen3VLConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
  directory = tmp_path / "text_encoder"
  Qwen3VLModel(qwen_config).bfloat16().save_pretrained(directory)
  reference = Qwen3VLModel.from_pretrained(directory, dtype=torch.bfloat16).eval()
  monkeypatch.setattr("ideogram4.pipeline_ideogram4_6._is_gb10", lambda _: True)
  monkeypatch.setattr(
    "ideogram4.pipeline_ideogram4_6.AutoModel.from_pretrained",
    lambda *args, **kwargs: pytest.fail("unexpected HF mmap transfer"),
  )
  _, actual = _load_qwen3_vl(
    str(tmp_path),
    torch.device("cpu"),
    torch.bfloat16,
    tokenizer_subfolder="tokenizer",
    text_encoder_subfolder="text_encoder",
  )
  for key, expected in reference.named_buffers():
    torch.testing.assert_close(actual.get_buffer(key), expected, atol=0, rtol=0)
  for key, expected in reference.named_parameters():
    torch.testing.assert_close(actual.get_parameter(key), expected, atol=0, rtol=0)
  with torch.no_grad():
    ids = torch.tensor([[1, 2, 3, 4]])
    torch.testing.assert_close(
      actual(input_ids=ids).last_hidden_state,
      reference(input_ids=ids).last_hidden_state,
      atol=0,
      rtol=0,
    )


@pytest.mark.parametrize("mode", ["nf4", "nf4-default", "fp8"])
def test_load_local_quantized_qwen(
  tmp_path: Path, qwen_config: Qwen3VLConfig, mode: str
) -> None:
  config = qwen_config
  config.architectures = ["Qwen3VLModel"]
  reference = Qwen3VLModel(config).eval()
  directory = tmp_path / "text_encoder"
  directory.mkdir()
  state = reference.state_dict()
  proj = "language_model.layers.0.self_attn.q_proj"
  weight = state.pop(proj + ".weight")
  if mode == "fp8":
    q, scale = quantize_weight_to_fp8(weight)
    dequantized = q.float() * scale[:, None]
    state[proj + ".weight"] = q
    state[proj + ".weight_scale"] = scale
    setattr(config, FP8_TEXT_ENCODER_CONFIG_FLAG, True)
    save_file(state, directory / "model.safetensors")
  else:
    compute_dtype = torch.float16 if mode == "nf4" else torch.float32
    quantized = bnb.nn.Linear4bit(
      32,
      32,
      bias=False,
      compute_dtype=compute_dtype,
      quant_type="nf4",
      compress_statistics=False,
    )
    with torch.no_grad():
      quantized.weight.copy_(weight)
    reference.set_submodule(proj, quantized.to("cpu").eval())
    packed = {f"{proj}.{key}": value for key, value in quantized.state_dict().items()}
    config.quantization_config = {
      "quant_method": "bitsandbytes",
      "_load_in_4bit": True,
      "bnb_4bit_quant_type": "nf4",
    }
    if mode == "nf4":
      config.quantization_config["bnb_4bit_compute_dtype"] = "float16"
    weight_map = {}
    for shard, values in [("ordinary.safetensors", state), ("nf4.safetensors", packed)]:
      save_file(values, directory / shard)
      weight_map.update(dict.fromkeys(values, shard))
    (directory / "model.safetensors.index.json").write_text(
      json.dumps({"weight_map": weight_map})
    )
  config.save_pretrained(directory)
  dtype = torch.float16 if mode == "nf4-default" else torch.float32
  _, actual = _load_qwen3_vl(
    str(tmp_path),
    torch.device("cpu"),
    dtype,
    tokenizer_subfolder="tokenizer",
    text_encoder_subfolder="text_encoder",
  )
  assert isinstance(
    actual.get_submodule(proj), Fp8Linear if mode == "fp8" else bnb.nn.Linear4bit
  )
  if mode != "fp8":
    assert actual.get_submodule(proj).compute_dtype == compute_dtype
  assert type(actual.language_model.layers[0].mlp.up_proj) is torch.nn.Linear
  for key, expected in reference.named_buffers():
    torch.testing.assert_close(actual.get_buffer(key), expected, atol=0, rtol=0)
  with torch.no_grad():
    for param in reference.parameters():
      if param.is_floating_point():
        param.data = param.data.to(dtype)
    if mode == "fp8":
      reference.get_submodule(proj).weight.copy_(dequantized)
    ids = torch.tensor([[1, 2, 3, 4]])
    before = actual(input_ids=ids).last_hidden_state
    torch.testing.assert_close(before, reference(input_ids=ids).last_hidden_state)
    if mode == "nf4":
      generator = build_generative_model(actual, torch.nn.Linear(32, 32, bias=False))
      adapter = get_peft_model(
        generator, LoraConfig(r=4, target_modules=["q_proj"], init_lora_weights=False)
      )
      adapter.base_model.disable_adapter_layers()
      torch.testing.assert_close(
        actual(input_ids=ids).last_hidden_state, before, atol=0, rtol=0
      )
      adapter.base_model.enable_adapter_layers()
      assert not torch.allclose(actual(input_ids=ids).last_hidden_state, before)
      adapter.base_model.disable_adapter_layers()
      torch.testing.assert_close(
        actual(input_ids=ids).last_hidden_state, before, atol=0, rtol=0
      )


def test_load_nf4_generative_checkpoint_as_headless_encoder(
  tmp_path: Path, qwen_config: Qwen3VLConfig
) -> None:
  dense = tmp_path / "dense"
  Qwen3VLForConditionalGeneration(qwen_config).save_pretrained(dense)
  generator = Qwen3VLForConditionalGeneration.from_pretrained(
    dense,
    device_map={"": "cpu"},
    dtype=torch.float32,
    quantization_config=BitsAndBytesConfig(
      load_in_4bit=True, bnb_4bit_quant_type="nf4"
    ),
  )
  generator.save_pretrained(tmp_path / "text_encoder")
  _, encoder = _load_qwen3_vl(
    str(tmp_path),
    torch.device("cpu"),
    torch.float32,
    tokenizer_subfolder="tokenizer",
    text_encoder_subfolder="text_encoder",
  )
  assert isinstance(encoder, Qwen3VLModel)
  assert isinstance(
    encoder.language_model.layers[0].self_attn.q_proj, bnb.nn.Linear4bit
  )
  with torch.no_grad():
    ids = torch.tensor([[1, 2, 3, 4]])
    torch.testing.assert_close(
      encoder(input_ids=ids).last_hidden_state,
      generator.model(input_ids=ids).last_hidden_state,
    )


def test_mixed_fp8_transformer_preserves_ref_input_and_rotary() -> None:
  config = Ideogram4_6Config(
    emb_dim=32,
    num_heads=4,
    intermediate_size=32,
    adanln_dim=16,
    llm_features_dim=32,
    num_layers=1,
    mrope_section=(2, 1, 1),
  )
  reference = Ideogram4_6Transformer(config)
  state = reference.state_dict()
  q, scale = quantize_weight_to_fp8(state["ref_latent_proj.weight"])
  state.update({"ref_latent_proj.weight": q, "ref_latent_proj.weight_scale": scale})
  model = _build_transformer(config, state, torch.device("cpu"), torch.bfloat16)
  assert isinstance(model.ref_latent_proj, Fp8Linear)
  assert model.input_proj.weight.dtype == torch.bfloat16
  torch.testing.assert_close(
    model.rotary_emb.inv_freq, reference.rotary_emb.inv_freq, atol=0, rtol=0
  )
  x = torch.randn(2, config.ref_in_channels).bfloat16()
  expected = torch.nn.functional.linear(
    x,
    q.bfloat16() * scale.bfloat16()[:, None],
    state["ref_latent_proj.bias"].bfloat16(),
  )
  torch.testing.assert_close(model.ref_latent_proj(x), expected, atol=0, rtol=0)
