from __future__ import annotations

import base64
import io
import json
import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from ideogram4.caption_verifier import CaptionVerifier


# Directory holding the system-prompt text files shipped with the package.
SYSTEM_PROMPT_DIR = Path(__file__).resolve().parent / "magic_prompt_system_prompts"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

TEXT_TO_IMAGE_SYSTEM_PROMPT_FILE = "text_to_image_v1.txt"
IMAGE_TO_IMAGE_SYSTEM_PROMPT_FILE = "image_to_image_v1.txt"

# Reference images are downscaled to this size before they are sent to the LLM.
REFERENCE_IMAGE_MAX_SIDE_PX = 1024
REFERENCE_IMAGE_JPEG_QUALITY = 90


class MagicPrompt(ABC):
  """A magic-prompt configuration: rewrites a plain prompt into a caption."""

  @abstractmethod
  def expand(
    self,
    prompt: str,
    aspect_ratio: str = "1:1",
    reference_images: Sequence[Image.Image] | None = None,
  ) -> str:
    """Rewrite ``prompt`` into the structured caption JSON string.

    Text-to-image and image-to-image use different captions. With no reference
    images, ``prompt`` describes the image and the result is a text-to-image
    caption. With reference images, ``prompt`` describes the edit to make to
    them and the result is an instruction caption.

    Args:
      prompt: The user's plain-language idea, or edit request.
      aspect_ratio: Target image aspect ratio as ``"W:H"`` (e.g. ``"16:9"``).
        Only used for text-to-image.
      reference_images: The reference images for image-to-image, in the order
        they are passed to the pipeline (the caption calls them "image 1",
        "image 2", ...). ``None`` or empty means text-to-image.

    Returns:
      The structured caption, expected to be a single-line minified JSON object
      matching the caption schema (validate with ``CaptionVerifier``).
    """


# --------------------------------------------------------------------------- #
# Shared helpers (not part of the MagicPrompt interface; subclasses call these).
# --------------------------------------------------------------------------- #


def aspect_ratio_from_size(width: int, height: int) -> str:
  """Reduce a pixel ``width``x``height`` to a ``"W:H"`` aspect-ratio string."""
  divisor = math.gcd(width, height) or 1
  return f"{width // divisor}:{height // divisor}"


@lru_cache(maxsize=None)
def _load_sections(filename: str) -> dict[str, str]:
  """Parse a system-prompt file into its ``[SECTION]`` blocks.

  Files use ``[NAME]`` markers alone on a line (``[META]``, ``[SYSTEM]``,
  ``[USER]``). Returns a mapping of lower-cased section name to its text body
  with surrounding whitespace stripped. Cached so a file is read at most once.
  """
  raw = (SYSTEM_PROMPT_DIR / filename).read_text(encoding="utf-8")
  sections: dict[str, str] = {}
  current: str | None = None
  lines: list[str] = []
  for line in raw.splitlines():
    stripped = line.strip()
    if stripped.startswith("[") and stripped.endswith("]") and " " not in stripped:
      if current is not None:
        sections[current] = "\n".join(lines).strip()
      current = stripped[1:-1].strip().lower()
      lines = []
    else:
      lines.append(line)
  if current is not None:
    sections[current] = "\n".join(lines).strip()
  if "system" not in sections:
    raise ValueError(f"{filename} has no [SYSTEM] section")
  return sections


def build_messages(
  system_prompt_file: str, prompt: str, aspect_ratio: str
) -> list[dict]:
  """Build the chat ``messages`` list from a system-prompt file.

  The system message is the file's ``[SYSTEM]`` block. The user message comes
  from its ``[USER]`` template, substituting ``{{aspect_ratio}}`` and
  ``{{original_prompt}}``. If the template has no ``{{original_prompt}}``
  placeholder (or there is no ``[USER]`` block) the prompt is appended after a
  default framing line instead.
  """
  sections = _load_sections(system_prompt_file)
  template = sections.get("user")
  if template is None:
    template = "TARGET IMAGE ASPECT RATIO: {{aspect_ratio}} (width:height)."
  user = template.replace("{{aspect_ratio}}", aspect_ratio)
  if "{{original_prompt}}" in user:
    user = user.replace("{{original_prompt}}", prompt)
  else:
    user = f"{user}\n\n{prompt}"
  return [
    {"role": "system", "content": sections["system"]},
    {"role": "user", "content": user},
  ]


def reference_image_content_part(image: Image.Image) -> dict:
  """Encode a reference image as an OpenAI-style ``image_url`` content part.

  The image is downscaled to at most ``REFERENCE_IMAGE_MAX_SIDE_PX`` per side
  and sent as an RGB JPEG data URL.
  """
  image = image.copy()
  image.thumbnail(
    (REFERENCE_IMAGE_MAX_SIDE_PX, REFERENCE_IMAGE_MAX_SIDE_PX),
    resample=Image.Resampling.BICUBIC,
  )
  buffer = io.BytesIO()
  image.convert("RGB").save(buffer, format="JPEG", quality=REFERENCE_IMAGE_JPEG_QUALITY)
  encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
  return {
    "type": "image_url",
    "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
  }


def build_image_to_image_messages(
  system_prompt_file: str, prompt: str, reference_images: Sequence[Image.Image]
) -> list[dict]:
  """Build the chat ``messages`` list for an image-to-image magic prompt.

  The system message is the file's ``[SYSTEM]`` block. The user message holds
  every reference image first, in order, then one text part that lists each
  image's aspect ratio and the edit request. The system prompt relies on this
  exact layout:

    REFERENCE IMAGE ASPECT RATIOS:
      image 1: 3:2

    USER PROMPT:
    <the edit request>

  The ratios come from the images' original sizes, because the LLM only sees
  downscaled copies and should not estimate proportions from them.
  """
  if not reference_images:
    raise ValueError("image-to-image magic prompt needs at least one reference image")
  sections = _load_sections(system_prompt_file)
  ratio_lines = [
    f"  image {i}: {aspect_ratio_from_size(*image.size)}"
    for i, image in enumerate(reference_images, start=1)
  ]
  text = (
    "REFERENCE IMAGE ASPECT RATIOS:\n"
    + "\n".join(ratio_lines)
    + f"\n\nUSER PROMPT:\n{prompt}"
  )
  user: list[dict] = [reference_image_content_part(image) for image in reference_images]
  user.append({"type": "text", "text": text})
  return [
    {"role": "system", "content": sections["system"]},
    {"role": "user", "content": user},
  ]


def extract_instruction_caption(response: str) -> str:
  """Turn an image-to-image magic-prompt response into the pipeline's prompt.

  The LLM answers ``{"target_canvas": {...}, "instruction_caption": {...}}``.
  Only the instruction caption is a prompt for the model, so ``target_canvas``
  (the output aspect ratio the LLM suggests) is dropped: the output size is
  whatever ``height`` and ``width`` the pipeline is called with. Keys are put
  in the order ``CaptionVerifier`` expects and anything outside the schema is
  removed. Returns ``{"instruction_caption": {...}}`` as minified JSON.
  """
  data = json.loads(response)
  caption = data.get("instruction_caption") if isinstance(data, dict) else None
  if not isinstance(caption, dict):
    raise RuntimeError(  # noqa: TRY004
      f"magic prompt returned no instruction_caption object: {response[:500]}"
    )
  verifier = CaptionVerifier()
  ordered: dict[str, Any] = {}
  for key in verifier.instruction_caption_key_order:
    if key not in caption:
      continue  # left missing for the verifier to flag
    value = caption[key]
    if isinstance(value, list):
      value = [
        {k: entry[k] for k in verifier.instruction_entry_key_order if k in entry}
        if isinstance(entry, dict)
        else entry
        for entry in value
      ]
    ordered[key] = value
  return json.dumps(
    {"instruction_caption": ordered}, ensure_ascii=False, separators=(",", ":")
  )


def _strip_code_fences(text: str) -> str:
  """Drop a surrounding ```` ```json ... ``` ```` fence if a model adds one."""
  text = text.strip()
  if not text.startswith("```"):
    return text
  lines = text.splitlines()
  if lines and lines[0].startswith("```"):
    lines = lines[1:]
  if lines and lines[-1].strip() == "```":
    lines = lines[:-1]
  return "\n".join(lines).strip()


def openrouter_chat(
  model: str,
  messages: list[dict],
  api_key: str | None,
  *,
  temperature: float | None = 1.0,
  max_tokens: int = 16384,
  extra_body: dict | None = None,
  timeout: float = 120.0,
) -> str:
  """Run one chat completion through OpenRouter and return its text content.

  OpenRouter's API is OpenAI-compatible, so ``model`` is an OpenRouter slug
  (https://openrouter.ai/models). ``extra_body`` is merged into the request for
  provider-specific knobs. The returned text has markdown code fences stripped.
  """
  if not api_key:
    raise RuntimeError("No API key. Set MAGIC_PROMPT_API_KEY or pass api_key=...")

  body: dict[str, Any] = {
    "model": model,
    "messages": messages,
    "max_tokens": max_tokens,
  }
  if temperature is not None:
    body["temperature"] = temperature
  if extra_body:
    body.update(extra_body)

  resp = requests.post(
    OPENROUTER_URL,
    headers={
      "Authorization": f"Bearer {api_key}",
      "Content-Type": "application/json",
    },
    json=body,
    timeout=timeout,
  )
  resp.raise_for_status()
  data = resp.json()

  choices = data.get("choices")
  if not choices:
    raise RuntimeError(f"OpenRouter returned no choices: {data}")
  content = choices[0].get("message", {}).get("content")
  if not content:
    raise RuntimeError(f"OpenRouter returned an empty message: {choices[0]}")
  return _strip_code_fences(content)


def strip_aspect_ratio_and_bboxes(caption: str, *, strip_bboxes: bool = True) -> str:
  data = json.loads(caption)
  data.pop("aspect_ratio", None)
  if strip_bboxes:
    elements = data.get("compositional_deconstruction", {}).get("elements", [])
    for element in elements:
      if isinstance(element, dict):
        element.pop("bbox", None)
  return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


# --------------------------------------------------------------------------- #
# Concrete configurations. Each subclass pins a model + system-prompt version.
# --------------------------------------------------------------------------- #


class ClaudeOpusMagicPromptV1(MagicPrompt):
  """Magic prompt v1 on Claude Opus 5.5, via OpenRouter.

  Picks the system prompt by task. No reference images: the text-to-image
  system prompt, giving a text-to-image caption. One or more reference images:
  the image-to-image system prompt (the LLM is shown the images), giving an
  instruction caption.

  The LLM runs with low reasoning effort: this model does not let reasoning be
  turned off, and does not take a temperature.
  """

  def __init__(
    self,
    api_key: str | None = None,
    *,
    timeout: float = 120.0,
    strip_bboxes: bool = True,
  ) -> None:
    self.api_key = api_key
    self.timeout = timeout
    self.strip_bboxes = strip_bboxes

  def expand(
    self,
    prompt: str,
    aspect_ratio: str = "1:1",
    reference_images: Sequence[Image.Image] | None = None,
  ) -> str:
    if reference_images:
      messages = build_image_to_image_messages(
        IMAGE_TO_IMAGE_SYSTEM_PROMPT_FILE, prompt, reference_images
      )
    else:
      messages = build_messages(TEXT_TO_IMAGE_SYSTEM_PROMPT_FILE, prompt, aspect_ratio)
    response = openrouter_chat(
      "anthropic/claude-opus-5.5",
      messages,
      self.api_key,
      temperature=None,
      extra_body={"reasoning": {"effort": "low"}},
      timeout=self.timeout,
    )
    if reference_images:
      return extract_instruction_caption(response)
    return strip_aspect_ratio_and_bboxes(response, strip_bboxes=self.strip_bboxes)


class GeminiFlashMagicPromptV1(MagicPrompt):
  """Magic prompt v1 on Gemini 3.8 Flash, via OpenRouter.

  Picks the system prompt by task, the same way as ``ClaudeOpusMagicPromptV1``.
  The LLM runs at its default temperature, with low reasoning effort and JSON
  output mode.
  """

  def __init__(
    self,
    api_key: str | None = None,
    *,
    timeout: float = 120.0,
    strip_bboxes: bool = True,
  ) -> None:
    self.api_key = api_key
    self.timeout = timeout
    self.strip_bboxes = strip_bboxes

  def expand(
    self,
    prompt: str,
    aspect_ratio: str = "1:1",
    reference_images: Sequence[Image.Image] | None = None,
  ) -> str:
    if reference_images:
      messages = build_image_to_image_messages(
        IMAGE_TO_IMAGE_SYSTEM_PROMPT_FILE, prompt, reference_images
      )
    else:
      messages = build_messages(TEXT_TO_IMAGE_SYSTEM_PROMPT_FILE, prompt, aspect_ratio)
    response = openrouter_chat(
      "google/gemini-3.8-flash",
      messages,
      self.api_key,
      temperature=None,
      extra_body={
        "reasoning": {"effort": "low"},
        "response_format": {"type": "json_object"},
      },
      timeout=self.timeout,
    )
    if reference_images:
      return extract_instruction_caption(response)
    return strip_aspect_ratio_and_bboxes(response, strip_bboxes=self.strip_bboxes)


MAGIC_PROMPTS: dict[str, type[MagicPrompt]] = {
  "claude-opus-v1": ClaudeOpusMagicPromptV1,
  "gemini-flash-v1": GeminiFlashMagicPromptV1,
}

DEFAULT_HOSTED_MAGIC_PROMPT = "claude-opus-v1"
