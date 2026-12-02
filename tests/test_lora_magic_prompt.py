"""Tests for the LoRA magic prompt, on a tiny randomly initialized Qwen3-VL and adapter.

These need no model weights and no GPU.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.tuners_utils import BaseTunerLayer
from PIL import Image
from safetensors.torch import save_file
from transformers import (
  AutoProcessor,
  GenerationConfig,
  Qwen3VLConfig,
  Qwen3VLModel,
)

from ideogram4 import lora_magic_prompt

from ideogram4.caption_verifier import CaptionVerifier
from ideogram4.quantized_loading import Fp8Linear, quantize_weight_to_fp8
from ideogram4.lora_magic_prompt import (
  IMAGE_TO_IMAGE,
  LM_HEAD_FILENAME,
  LM_HEAD_WEIGHT_KEY,
  SYSTEM_PROMPTS_FILENAME,
  TEXT_TO_IMAGE_BRIEF,
  TEXT_TO_IMAGE_CAPTION,
  Qwen3VlLoraMagicPrompt,
  Qwen3VlLoraServerMagicPrompt,
  build_generative_model,
  image_to_image_user_text,
  load_lm_head,
  lowest_terms_aspect,
  resolve_lora_dir,
  shrink_reference,
)

_HIDDEN_SIZE = 8
_VOCAB_SIZE = 151936
_TINY_PROCESSOR = "hf-internal-testing/tiny-random-Qwen2VLForConditionalGeneration"
_SYSTEM_PROMPTS = {
  TEXT_TO_IMAGE_BRIEF: "BRIEF SYSTEM PROMPT\n",
  TEXT_TO_IMAGE_CAPTION: "CAPTION SYSTEM PROMPT",
  IMAGE_TO_IMAGE: "EDIT SYSTEM PROMPT\n",
}
_BRIEF_TEXT = "medium: photograph\nscene: A dog on a beach.\nelements:\n  - a dog"
_CAPTION = {
  "aspect_ratio": "16:9",
  "high_level_description": "A dog on a beach.",
  "compositional_deconstruction": {
    "background": "A beach.",
    "elements": [
      {"desc": "A sign.", "text": "SURF", "type": "text"},
      {"type": "obj", "bbox": [0, 0, 500, 500], "desc": "A dog."},
    ],
  },
}
_INSTRUCTION = {
  "target_canvas": {"aspect_ratio": "3:2"},
  "instruction_caption": {
    "high_level_instruction": "Make the car red.",
    "content_change_instructions": [{"type": "obj", "desc": "The car is red."}],
    "content_that_stay_the_same": [{"type": "obj", "desc": "The street."}],
    "style_change_instructions": [],
    "style_that_stay_the_same": [{"type": "style", "desc": "Photo."}],
  },
}


def _tiny_text_encoder() -> Qwen3VLModel:
  torch.manual_seed(0)
  return Qwen3VLModel(
    Qwen3VLConfig(
      text_config={
        "hidden_size": _HIDDEN_SIZE,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 16,
        "head_dim": 8,
        "vocab_size": _VOCAB_SIZE,
        "max_position_embeddings": 4096,
        "rope_theta": 10_000.0,
      },
      vision_config={
        "hidden_size": 8,
        "depth": 2,
        "num_heads": 2,
        "intermediate_size": 16,
        "out_hidden_size": _HIDDEN_SIZE,
        "patch_size": 14,
      },
    )
  ).eval()


@pytest.fixture(scope="module")
def lora_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
  """An adapter directory in the layout the release ships, with a nonzero random LoRA."""
  path = tmp_path_factory.mktemp("magic_prompt_lora")
  torch.manual_seed(1)
  lm_head = torch.nn.Linear(_HIDDEN_SIZE, _VOCAB_SIZE, bias=False)
  save_file(
    {LM_HEAD_WEIGHT_KEY: lm_head.weight.detach().clone()}, str(path / LM_HEAD_FILENAME)
  )
  model = build_generative_model(_tiny_text_encoder(), lm_head)
  peft_model = get_peft_model(
    model,
    LoraConfig(
      r=4,
      lora_alpha=8,
      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "qkv", "attn.proj"],
      init_lora_weights=False,
    ),
  )
  peft_model.save_pretrained(str(path))
  AutoProcessor.from_pretrained(_TINY_PROCESSOR).save_pretrained(str(path))
  GenerationConfig(
    do_sample=True, temperature=0.7, top_p=0.8, top_k=20
  ).save_pretrained(str(path))
  stored = {
    key: {"name": key, "sha": "0", "text": text}
    for key, text in _SYSTEM_PROMPTS.items()
  }
  (path / SYSTEM_PROMPTS_FILENAME).write_text(json.dumps(stored))
  return path


def _hidden(text_encoder: Qwen3VLModel) -> torch.Tensor:
  with torch.no_grad():
    return text_encoder(input_ids=torch.tensor([[1, 2, 3, 4, 5]])).last_hidden_state


def _stub_generate(
  magic: Qwen3VlLoraMagicPrompt,
  monkeypatch: pytest.MonkeyPatch,
  responses: list[str],
) -> list[dict[str, Any]]:
  """Answer each generate call with the next response; record kwargs and the adapter state."""
  calls: list[dict[str, Any]] = []
  tokenizer = magic.processor.tokenizer
  end_of_turn = tokenizer.convert_tokens_to_ids("<|im_end|>")
  pending = list(responses)

  def fake_generate(**kwargs: Any) -> torch.Tensor:
    calls.append(
      {
        **kwargs,
        "adapter_enabled": not magic.model.base_model.model.model.language_model.layers[
          0
        ].self_attn.q_proj.disable_adapters,
      }
    )
    answer = tokenizer(pending.pop(0), return_tensors="pt")["input_ids"]
    return torch.cat(
      [kwargs["input_ids"], answer, torch.tensor([[end_of_turn]])], dim=1
    )

  monkeypatch.setattr(magic.model, "generate", fake_generate)
  return calls


def _sent(magic: Qwen3VlLoraMagicPrompt, call: dict[str, Any]) -> str:
  return str(magic.processor.tokenizer.decode(call["input_ids"][0]))


def test_text_encoder_is_unchanged_outside_expand(lora_dir):
  text_encoder = _tiny_text_encoder()
  before = _hidden(text_encoder)

  magic = Qwen3VlLoraMagicPrompt(text_encoder, str(lora_dir))

  assert magic.model.base_model.model.model is text_encoder
  assert torch.equal(_hidden(text_encoder), before)
  with magic._adapter_enabled():
    assert not torch.allclose(_hidden(text_encoder), before)
  assert torch.equal(_hidden(text_encoder), before)


def _logits(magic: Qwen3VlLoraMagicPrompt) -> torch.Tensor:
  with torch.no_grad():
    return magic.model(input_ids=torch.tensor([[1, 2, 3, 4, 5]])).logits


def _to_fp8(text_encoder: Qwen3VLModel) -> Qwen3VLModel:
  """Swap every linear layer for an Fp8Linear holding its quantized weight."""
  for parent in list(text_encoder.modules()):
    for name, child in list(parent.named_children()):
      if type(child) is not torch.nn.Linear:
        continue
      fp8 = Fp8Linear(
        child.in_features,
        child.out_features,
        bias=child.bias is not None,
        compute_dtype=torch.float32,
      )
      fp8.weight, fp8.weight_scale = quantize_weight_to_fp8(child.weight)
      if child.bias is not None:
        fp8.bias = child.bias.detach().clone()
      setattr(parent, name, fp8)
  return text_encoder


def _dequantized(fp8_encoder: Qwen3VLModel) -> Qwen3VLModel:
  """A plain-linear encoder with the weights the FP8 encoder computes with."""
  plain = _tiny_text_encoder()
  for name, module in fp8_encoder.named_modules():
    if isinstance(module, Fp8Linear):
      weight = module.weight.to(torch.float32) * module.weight_scale.unsqueeze(1)
      plain.get_submodule(name).weight.data = weight
  return plain


def test_fp8_text_encoder_runs_the_adapter_through_hooks(lora_dir):
  fp8_encoder = _to_fp8(_tiny_text_encoder())
  reference = Qwen3VlLoraMagicPrompt(_dequantized(fp8_encoder), str(lora_dir))
  with reference._adapter_enabled():
    expected = _logits(reference)
  before = _hidden(fp8_encoder)

  magic = Qwen3VlLoraMagicPrompt(fp8_encoder, str(lora_dir))

  assert not any(isinstance(m, BaseTunerLayer) for m in fp8_encoder.modules())
  assert torch.equal(_hidden(fp8_encoder), before)
  with magic._adapter_enabled():
    torch.testing.assert_close(_logits(magic), expected, atol=1e-5, rtol=1e-4)
    assert not torch.allclose(_hidden(fp8_encoder), before)
  assert torch.equal(_hidden(fp8_encoder), before)
  with pytest.raises(ValueError, match="already has a forward hook"):
    Qwen3VlLoraMagicPrompt(fp8_encoder, str(lora_dir))


def test_fp8_error_inside_generate_turns_the_hooks_off(lora_dir, monkeypatch):
  fp8_encoder = _to_fp8(_tiny_text_encoder())
  before = _hidden(fp8_encoder)
  magic = Qwen3VlLoraMagicPrompt(fp8_encoder, str(lora_dir))

  def failing_generate(**kwargs: Any) -> torch.Tensor:
    assert not torch.equal(_hidden(fp8_encoder), before)
    raise torch.OutOfMemoryError("simulated")

  monkeypatch.setattr(magic.model, "generate", failing_generate)
  with pytest.raises(torch.OutOfMemoryError):
    magic.expand("a dog")
  assert torch.equal(_hidden(fp8_encoder), before)


def test_text_to_image_runs_brief_then_caption(lora_dir, monkeypatch):
  text_encoder = _tiny_text_encoder()
  before = _hidden(text_encoder)
  magic = Qwen3VlLoraMagicPrompt(text_encoder, str(lora_dir))
  brief = json.dumps({"aspect_ratio": "16:9", "prompt": _BRIEF_TEXT})
  calls = _stub_generate(magic, monkeypatch, [brief, json.dumps(_CAPTION)])

  result = magic.expand_with_brief("a dog on a beach", aspect_ratio="16:9")

  assert result.brief == _BRIEF_TEXT
  data = json.loads(result.caption)
  assert "aspect_ratio" not in data
  assert [list(e) for e in data["compositional_deconstruction"]["elements"]] == [
    ["type", "text", "desc"],
    ["type", "desc"],
  ]
  assert CaptionVerifier().verify_raw(result.caption) == []

  first, second = calls
  assert _sent(magic, first).endswith(
    f"<|im_start|>system\n{_SYSTEM_PROMPTS[TEXT_TO_IMAGE_BRIEF]}<|im_end|>\n"
    "<|im_start|>user\nAspect ratio: 16:9\nPrompt: a dog on a beach<|im_end|>\n"
    "<|im_start|>assistant\n"
  )
  assert _sent(magic, second).endswith(
    f"<|im_start|>system\n{_SYSTEM_PROMPTS[TEXT_TO_IMAGE_CAPTION]}<|im_end|>\n"
    f"<|im_start|>user\nAspect ratio: 16:9\nPrompt: {_BRIEF_TEXT}<|im_end|>\n"
    "<|im_start|>assistant\n"
  )
  for call in calls:
    assert call["adapter_enabled"]
    config = call["generation_config"]
    assert (config.do_sample, config.temperature, config.top_p, config.top_k) == (
      True,
      0.7,
      0.8,
      20,
    )
    assert call["max_new_tokens"] == 4096
  assert torch.equal(_hidden(text_encoder), before)


def test_image_to_image_sends_references_then_ratios(lora_dir, monkeypatch):
  magic = Qwen3VlLoraMagicPrompt(_tiny_text_encoder(), str(lora_dir))
  calls = _stub_generate(magic, monkeypatch, [json.dumps(_INSTRUCTION)])
  references = [Image.new("RGB", (1500, 1000)), Image.new("RGB", (700, 100))]

  result = magic.expand_with_brief("make the car red", reference_images=references)

  assert result.brief is None
  assert json.loads(result.caption) == {
    "instruction_caption": _INSTRUCTION["instruction_caption"]
  }
  sent = _sent(magic, calls[0])
  assert f"<|im_start|>system\n{_SYSTEM_PROMPTS[IMAGE_TO_IMAGE]}<|im_end|>" in sent
  assert sent.count("<|vision_start|>") == 2
  assert sent.endswith(
    "<|vision_end|>REFERENCE IMAGE ASPECT RATIOS:\n  image 1: 3:2\n  image 2: 6:1\n\n"
    "USER PROMPT:\nmake the car red<|im_end|>\n<|im_start|>assistant\n"
  )
  assert calls[0]["adapter_enabled"]


@pytest.mark.parametrize(
  "response", ["not json", '{"aspect_ratio": "1:1"}', '{"prompt": ""}']
)
def test_bad_brief_raises_and_leaves_the_adapter_disabled(
  lora_dir, monkeypatch, response
):
  text_encoder = _tiny_text_encoder()
  before = _hidden(text_encoder)
  magic = Qwen3VlLoraMagicPrompt(text_encoder, str(lora_dir))
  _stub_generate(magic, monkeypatch, [response])
  with pytest.raises(RuntimeError, match="returned no brief"):
    magic.expand("a dog")
  assert torch.equal(_hidden(text_encoder), before)


def test_error_inside_generate_leaves_the_adapter_disabled(lora_dir, monkeypatch):
  text_encoder = _tiny_text_encoder()
  before = _hidden(text_encoder)
  magic = Qwen3VlLoraMagicPrompt(text_encoder, str(lora_dir))

  def failing_generate(**kwargs: Any) -> torch.Tensor:
    assert not torch.equal(_hidden(text_encoder), before)
    raise torch.OutOfMemoryError("simulated")

  monkeypatch.setattr(magic.model, "generate", failing_generate)
  with pytest.raises(torch.OutOfMemoryError):
    magic.expand("a dog")
  assert torch.equal(_hidden(text_encoder), before)


def test_second_instance_on_the_same_encoder_is_rejected(lora_dir):
  text_encoder = _tiny_text_encoder()
  Qwen3VlLoraMagicPrompt(text_encoder, str(lora_dir))
  with pytest.raises(ValueError, match="already carries an adapter"):
    Qwen3VlLoraMagicPrompt(text_encoder, str(lora_dir))


def test_setup_failure_leaves_the_encoder_untouched(lora_dir, tmp_path):
  for child in lora_dir.iterdir():
    if child.name != SYSTEM_PROMPTS_FILENAME:
      (tmp_path / child.name).symlink_to(child)
  text_encoder = _tiny_text_encoder()
  with pytest.raises(FileNotFoundError):
    Qwen3VlLoraMagicPrompt(text_encoder, str(tmp_path))
  assert not any(isinstance(m, BaseTunerLayer) for m in text_encoder.modules())


def test_caption_that_is_not_json_raises(lora_dir, monkeypatch):
  magic = Qwen3VlLoraMagicPrompt(_tiny_text_encoder(), str(lora_dir))
  brief = json.dumps({"aspect_ratio": "1:1", "prompt": _BRIEF_TEXT})
  _stub_generate(magic, monkeypatch, [brief, '{"high_level'])
  with pytest.raises(RuntimeError, match="did not return a JSON caption"):
    magic.expand("a dog")


def test_truncated_response_raises(lora_dir, monkeypatch):
  magic = Qwen3VlLoraMagicPrompt(_tiny_text_encoder(), str(lora_dir), max_new_tokens=3)
  tokenizer = magic.processor.tokenizer

  def fake_generate(**kwargs: Any) -> torch.Tensor:
    return torch.cat(
      [
        kwargs["input_ids"],
        tokenizer("a b c", return_tensors="pt")["input_ids"][:, :3],
      ],
      dim=1,
    )

  monkeypatch.setattr(magic.model, "generate", fake_generate)
  with pytest.raises(RuntimeError, match="hit max_new_tokens=3"):
    magic.expand("a dog")


def test_missing_system_prompt_is_rejected(lora_dir, tmp_path):
  for child in lora_dir.iterdir():
    (tmp_path / child.name).symlink_to(child)
  (tmp_path / SYSTEM_PROMPTS_FILENAME).unlink()
  (tmp_path / SYSTEM_PROMPTS_FILENAME).write_text(
    json.dumps({TEXT_TO_IMAGE_BRIEF: {"text": "x"}})
  )
  with pytest.raises(ValueError, match="missing"):
    Qwen3VlLoraMagicPrompt(_tiny_text_encoder(), str(tmp_path))


@pytest.mark.parametrize(
  ("size", "ratio"),
  [
    ((1024, 1024), "1:1"),
    ((1920, 1080), "16:9"),
    ((700, 100), "6:1"),
    ((10, 100), "1:6"),
    ((1001, 1000), "1001:1000"),
  ],
)
def test_lowest_terms_aspect(size, ratio):
  assert lowest_terms_aspect(*size) == ratio


def test_lowest_terms_aspect_rejects_empty_size():
  with pytest.raises(ValueError, match="must be positive"):
    lowest_terms_aspect(0, 10)


def test_image_to_image_user_text_matches_training_layout():
  assert image_to_image_user_text("edit", [(300, 200)]) == (
    "REFERENCE IMAGE ASPECT RATIOS:\n  image 1: 3:2\n\nUSER PROMPT:\nedit"
  )


def test_shrink_reference_only_touches_large_images():
  small = Image.new("RGB", (1024, 600))
  assert shrink_reference(small) is small
  large = shrink_reference(Image.new("RGBA", (3000, 1500)))
  assert large.size == (1024, 512)
  assert large.format == "JPEG"


def test_resolve_lora_dir_accepts_a_local_directory(tmp_path):
  assert resolve_lora_dir(str(tmp_path)) == str(tmp_path)


def test_resolve_lora_dir_finds_the_adapter_inside_a_local_weights_directory(tmp_path):
  (tmp_path / "magic_prompt_lora").mkdir()
  assert resolve_lora_dir(str(tmp_path)) == str(tmp_path / "magic_prompt_lora")


def test_generative_model_shares_the_text_encoder():
  text_encoder = _tiny_text_encoder()
  lm_head = torch.nn.Linear(_HIDDEN_SIZE, _VOCAB_SIZE, bias=False)
  model = build_generative_model(text_encoder, lm_head)
  assert model.model is text_encoder
  assert model.lm_head is lm_head
  token_ids = torch.tensor([[1, 2, 3, 4]])
  with torch.no_grad():
    logits = model(input_ids=token_ids).logits
    hidden = text_encoder(input_ids=token_ids).last_hidden_state
  torch.testing.assert_close(logits, lm_head(hidden))


def test_lm_head_of_the_wrong_size_is_rejected():
  with pytest.raises(ValueError, match="lm_head weight has shape"):
    build_generative_model(
      _tiny_text_encoder(), torch.nn.Linear(_HIDDEN_SIZE + 1, _VOCAB_SIZE, bias=False)
    )


def test_load_lm_head_from_the_adapter_directory(tmp_path):
  weight = torch.randn(5, 3)
  save_file({LM_HEAD_WEIGHT_KEY: weight}, str(tmp_path / LM_HEAD_FILENAME))
  head = load_lm_head(str(tmp_path), device="cpu", dtype=torch.float32)
  assert (head.in_features, head.out_features, head.bias) == (3, 5, None)
  assert not head.weight.requires_grad
  torch.testing.assert_close(head.weight, weight)


class _Response:
  def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
    self.payload = payload
    self.status_code = status_code
    self.ok = status_code < 400
    self.text = json.dumps(payload)

  def json(self) -> dict[str, Any]:
    return self.payload

  def raise_for_status(self) -> None:
    assert self.ok


def _stub_server(
  monkeypatch: pytest.MonkeyPatch,
  answers: list[str],
  finish_reason: str = "stop",
) -> list[dict[str, Any]]:
  """Answer each chat completion with the next answer; record the requests."""
  requests_seen: list[dict[str, Any]] = []
  pending = list(answers)

  def fake_post(url: str, **kwargs: Any) -> _Response:
    requests_seen.append({"url": url, **kwargs})
    message = {"role": "assistant", "content": pending.pop(0)}
    return _Response(
      {"choices": [{"message": message, "finish_reason": finish_reason}]}
    )

  monkeypatch.setattr(lora_magic_prompt.requests, "post", fake_post)
  return requests_seen


def test_server_text_to_image_sends_the_trained_turns_and_sampling(
  lora_dir, monkeypatch
):
  brief = json.dumps({"aspect_ratio": "16:9", "prompt": _BRIEF_TEXT})
  seen = _stub_server(monkeypatch, [brief, f"```json\n{json.dumps(_CAPTION)}\n```"])
  magic = Qwen3VlLoraServerMagicPrompt(
    "http://llm:8000/v1/", str(lora_dir), api_key="secret", seed=7
  )

  result = magic.expand_with_brief("a dog on a beach", aspect_ratio="16:9")

  assert result.brief == _BRIEF_TEXT
  assert CaptionVerifier().verify_raw(result.caption) == []
  first, second = seen
  assert first["url"] == second["url"] == "http://llm:8000/v1/chat/completions"
  assert first["headers"] == {"Authorization": "Bearer secret"}
  assert first["json"]["messages"] == [
    {"role": "system", "content": _SYSTEM_PROMPTS[TEXT_TO_IMAGE_BRIEF]},
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "Aspect ratio: 16:9\nPrompt: a dog on a beach"}
      ],
    },
  ]
  assert (
    second["json"]["messages"][0]["content"] == _SYSTEM_PROMPTS[TEXT_TO_IMAGE_CAPTION]
  )
  assert second["json"]["messages"][1]["content"][0]["text"] == (
    f"Aspect ratio: 16:9\nPrompt: {_BRIEF_TEXT}"
  )
  for request in (first, second):
    body = request["json"]
    # The adapter by name: the first model such a server lists is the base without it.
    assert body["model"] == "magic-prompt-llm"
    assert (body["temperature"], body["top_p"], body["top_k"]) == (0.7, 0.8, 20)
    assert (body["seed"], body["max_tokens"]) == (7, 4096)


def test_server_image_to_image_sends_references_then_ratios(lora_dir, monkeypatch):
  seen = _stub_server(monkeypatch, [json.dumps(_INSTRUCTION)])
  magic = Qwen3VlLoraServerMagicPrompt("http://llm/v1", str(lora_dir), model="mp")
  references = [Image.new("RGB", (1500, 1000), "red"), Image.new("RGB", (70, 10))]

  result = magic.expand_with_brief("make the car red", reference_images=references)

  assert json.loads(result.caption) == {
    "instruction_caption": _INSTRUCTION["instruction_caption"]
  }
  (request,) = seen
  assert request["headers"] == {} and "seed" not in request["json"]
  assert request["json"]["model"] == "mp"
  first, second, text = request["json"]["messages"][1]["content"]
  assert text == {
    "type": "text",
    "text": "REFERENCE IMAGE ASPECT RATIOS:\n  image 1: 3:2\n  image 2: 6:1\n\n"
    "USER PROMPT:\nmake the car red",
  }
  sizes = []
  for part in (first, second):
    assert part["type"] == "image_url"
    header, encoded = part["image_url"]["url"].split(",", 1)
    assert header == "data:image/png;base64"
    sizes.append(Image.open(io.BytesIO(base64.b64decode(encoded))).size)
  assert sizes == [(1024, 683), (70, 10)]


def test_server_response_cut_off_raises(lora_dir, monkeypatch):
  _stub_server(monkeypatch, ['{"prompt": "half a'], finish_reason="length")
  magic = Qwen3VlLoraServerMagicPrompt("http://llm/v1", str(lora_dir), model="mp")
  with pytest.raises(RuntimeError, match="response is cut off"):
    magic.expand("a dog")


def test_server_error_status_raises_with_the_body(lora_dir, monkeypatch):
  monkeypatch.setattr(
    lora_magic_prompt.requests,
    "post",
    lambda url, **kwargs: _Response({"error": "model not found"}, status_code=404),
  )
  magic = Qwen3VlLoraServerMagicPrompt("http://llm/v1", str(lora_dir), model="mp")
  with pytest.raises(RuntimeError, match="returned 404.*model not found"):
    magic.expand("a dog")
