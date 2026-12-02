"""Tests for magic prompt routing between text-to-image and image-to-image.

HTTP calls are stubbed, so these need no API key or network.
"""

from __future__ import annotations

import base64
import io
import json
from typing import Any

import pytest
from PIL import Image

from ideogram4 import DEFAULT_MAGIC_PROMPT, LORA_MAGIC_PROMPT, magic_prompt
from ideogram4.caption_verifier import CaptionVerifier
from ideogram4.magic_prompt import (
  DEFAULT_HOSTED_MAGIC_PROMPT,
  MAGIC_PROMPTS,
  ClaudeOpusMagicPromptV1,
  GeminiFlashMagicPromptV1,
  build_image_to_image_messages,
  extract_instruction_caption,
)

_TEXT_TO_IMAGE_RESPONSE = {
  "aspect_ratio": "16:9",
  "high_level_description": "A dog on a beach.",
  "compositional_deconstruction": {
    "background": "A beach.",
    "elements": [{"type": "obj", "bbox": [0, 0, 500, 500], "desc": "A dog."}],
  },
}

_IMAGE_TO_IMAGE_RESPONSE = {
  "target_canvas": {"aspect_ratio": "3:2"},
  "instruction_caption": {
    "style_that_stay_the_same": [],
    "style_change_instructions": [],
    "content_that_stay_the_same": [
      {"desc": "The dog from image 1.", "type": "character_reference:character_same"}
    ],
    "content_change_instructions": [
      {"type": "object_add", "desc": "Add a red ball.", "bbox": [0, 0, 10, 10]}
    ],
    "high_level_instruction": "The dog from image 1 with a café sign",
  },
}


class _FakeResponse:
  def __init__(self, content: str) -> None:
    self._content = content

  def raise_for_status(self) -> None:
    pass

  def json(self) -> dict[str, Any]:
    return {"choices": [{"message": {"content": self._content}}]}


@pytest.fixture
def posted(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
  """Stub requests.post; answer by which system prompt the request carries."""
  bodies: list[dict[str, Any]] = []

  def fake_post(
    url: str, *, headers: dict, json: dict, timeout: float
  ) -> _FakeResponse:
    assert url == magic_prompt.OPENROUTER_URL
    bodies.append(json)
    is_image_to_image = isinstance(json["messages"][1]["content"], list)
    response = (
      _IMAGE_TO_IMAGE_RESPONSE if is_image_to_image else _TEXT_TO_IMAGE_RESPONSE
    )
    return _FakeResponse(_dumps(response))

  monkeypatch.setattr(magic_prompt.requests, "post", fake_post)
  return bodies


def _dumps(obj: Any) -> str:
  return json.dumps(obj, ensure_ascii=False)


def _system_prompt(filename: str) -> str:
  return magic_prompt._load_sections(filename)["system"]


def test_system_prompt_files_parse_into_meta_and_system():
  assert set(magic_prompt._load_sections("image_to_image_v1.txt")) == {"meta", "system"}
  system = _system_prompt("image_to_image_v1.txt")
  assert system.startswith("You are a meticulous and perceptive Visual Art Director")
  assert system.endswith("Analyze the reference images and the user prompt now.")
  assert system != _system_prompt("text_to_image_v1.txt")


def test_without_references_uses_text_to_image_prompt(posted):
  caption = ClaudeOpusMagicPromptV1(api_key="key").expand(
    "a dog on a beach", aspect_ratio="16:9"
  )

  (body,) = posted
  assert body["model"] == "anthropic/claude-opus-5.5"
  assert "temperature" not in body
  assert body["reasoning"] == {"effort": "low"}
  system, user = body["messages"]
  assert system["content"] == _system_prompt("text_to_image_v1.txt")
  assert user["content"] == (
    "TARGET IMAGE ASPECT RATIO: 16:9 (width:height).\nUser idea: a dog on a beach"
  )
  assert json.loads(caption) == {
    "high_level_description": "A dog on a beach.",
    "compositional_deconstruction": {
      "background": "A beach.",
      "elements": [{"type": "obj", "desc": "A dog."}],
    },
  }
  assert CaptionVerifier().verify_raw(caption) == []


def test_with_references_uses_image_to_image_prompt(posted):
  references = [Image.new("RGB", (1536, 1024), "red"), Image.new("RGBA", (300, 400))]

  caption = ClaudeOpusMagicPromptV1(api_key="key").expand(
    "add a red ball", aspect_ratio="1:1", reference_images=references
  )

  (body,) = posted
  assert body["model"] == "anthropic/claude-opus-5.5"
  assert "temperature" not in body
  assert body["reasoning"] == {"effort": "low"}
  system, user = body["messages"]
  assert system["content"] == _system_prompt("image_to_image_v1.txt")
  first_image, second_image, text = user["content"]
  assert text == {
    "type": "text",
    "text": (
      "REFERENCE IMAGE ASPECT RATIOS:\n  image 1: 3:2\n  image 2: 3:4\n\n"
      "USER PROMPT:\nadd a red ball"
    ),
  }
  assert _decode(first_image).size == (1024, 683)
  assert _decode(second_image).size == (300, 400)
  assert _decode(second_image).mode == "RGB"
  assert references[0].size == (1536, 1024)

  # Canonical key order, no target_canvas, no bbox, non-ASCII kept, minified.
  assert caption == (
    '{"instruction_caption":{"high_level_instruction":"The dog from image 1 with a café sign",'
    '"content_change_instructions":[{"type":"object_add","desc":"Add a red ball."}],'
    '"content_that_stay_the_same":[{"type":"character_reference:character_same",'
    '"desc":"The dog from image 1."}],'
    '"style_change_instructions":[],"style_that_stay_the_same":[]}}'
  )
  assert CaptionVerifier().verify_raw(caption) == []


def _decode(part: dict[str, Any]) -> Image.Image:
  assert part["type"] == "image_url"
  prefix = "data:image/jpeg;base64,"
  url = part["image_url"]["url"]
  assert url.startswith(prefix)
  image = Image.open(io.BytesIO(base64.b64decode(url[len(prefix) :])))
  assert image.format == "JPEG"
  return image


def test_gemini_flash_routes_and_sets_its_own_llm_options(posted):
  magic = GeminiFlashMagicPromptV1(api_key="key")
  text_to_image = magic.expand("a dog on a beach", aspect_ratio="16:9")
  image_to_image = magic.expand(
    "add a red ball", reference_images=[Image.new("RGB", (64, 64))]
  )

  for body in posted:
    assert body["model"] == "google/gemini-3.8-flash"
    assert "temperature" not in body
    assert body["reasoning"] == {"effort": "low"}
    assert body["response_format"] == {"type": "json_object"}
  assert posted[0]["messages"][0]["content"] == _system_prompt("text_to_image_v1.txt")
  assert posted[1]["messages"][0]["content"] == _system_prompt("image_to_image_v1.txt")
  assert "compositional_deconstruction" in json.loads(text_to_image)
  assert set(json.loads(image_to_image)) == {"instruction_caption"}
  claude = ClaudeOpusMagicPromptV1(api_key="key")
  assert claude.expand("a dog on a beach", aspect_ratio="16:9") == text_to_image
  assert posted[2]["messages"] == posted[0]["messages"]


def test_build_image_to_image_messages_needs_a_reference():
  with pytest.raises(ValueError, match="at least one reference image"):
    build_image_to_image_messages("image_to_image_v1.txt", "add a ball", [])


def test_extract_instruction_caption_rejects_text_to_image_caption():
  with pytest.raises(RuntimeError, match="no instruction_caption"):
    extract_instruction_caption(_dumps(_TEXT_TO_IMAGE_RESPONSE))


def test_extract_instruction_caption_leaves_missing_keys_for_the_verifier():
  caption = extract_instruction_caption(
    _dumps({"instruction_caption": {"high_level_instruction": "x"}})
  )
  assert caption == '{"instruction_caption":{"high_level_instruction":"x"}}'
  assert CaptionVerifier().verify_raw(caption) != []


def test_registry():
  assert set(MAGIC_PROMPTS) == {"claude-opus-v1", "gemini-flash-v1"}
  assert DEFAULT_HOSTED_MAGIC_PROMPT == "claude-opus-v1"
  assert DEFAULT_MAGIC_PROMPT == LORA_MAGIC_PROMPT == "qwen3-vl-lora"
