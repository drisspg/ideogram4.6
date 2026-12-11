"""Magic prompt with a LoRA on the pipeline's own Qwen3-VL text encoder, run locally.

The LoRA was trained on Qwen/Qwen3-VL-8B-Instruct, which is
the pipeline's text encoder, so the adapter attaches to the module the pipeline already holds
and no second LLM is loaded. The adapter changes the text encoder's weights, so it stays
disabled except while ``expand`` generates: the image model must always read the unmodified
encoder.

Prompts are built the way the LoRA was trained:

- text-to-image is two calls: the prompt is expanded into a brief, then the
  brief into the caption. Each call has its own system prompt and the user turn
  ``Aspect ratio: {ar}\\nPrompt: {text}``.
- image-to-image shows the reference images first, then a text part listing each reference's
  aspect ratio in lowest terms (clamped to 1:6..6:1), then the edit request.

The system prompts, sampling settings and processor ship in the adapter's directory, next to
its weights, so they always match the adapter that was trained with them.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import math
import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, cast

import requests
import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from peft import PeftModel
from peft.tuners.tuners_utils import BaseTunerLayer
from PIL import Image
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers import (  # type: ignore[attr-defined]
  AutoProcessor,
  GenerationConfig,
)

from ideogram4.caption_verifier import CaptionVerifier
from ideogram4.quantized_loading import Fp8Linear
from ideogram4.magic_prompt import (
  MagicPrompt,
  _strip_code_fences,
  extract_instruction_caption,
  strip_aspect_ratio_and_bboxes,
)

LORA_MAGIC_PROMPT = "qwen3-vl-lora"

# The magic prompt run_inference.py uses when --magic-prompt-model is not given.
DEFAULT_MAGIC_PROMPT = LORA_MAGIC_PROMPT

# Where the adapter directory lives inside a hub repo (e.g. the pipeline's weights repo).
LORA_SUBFOLDER = "magic_prompt_lora"
SERVER_MODEL_NAME = "magic-prompt-llm"
SYSTEM_PROMPTS_FILENAME = "system_prompts.json"
# The pipeline loads Qwen3-VL without its language-model head; the adapter directory carries it.
LM_HEAD_FILENAME = "lm_head.safetensors"
LM_HEAD_WEIGHT_KEY = "lm_head.weight"
ADAPTER_NAME = "magic_prompt"
ADAPTER_CONFIG_FILENAME = "adapter_config.json"
ADAPTER_WEIGHTS_FILENAME = "adapter_model.safetensors"
# Adapter keys start with PEFT's wrapper, then the generative model's ``model`` attribute,
# which is the text encoder.
ADAPTER_KEY_PREFIX = "base_model.model.model."

TEXT_TO_IMAGE_BRIEF = "text_to_image_brief"
TEXT_TO_IMAGE_CAPTION = "text_to_image_caption"
IMAGE_TO_IMAGE = "image_to_image"
SYSTEM_PROMPT_KEYS = (TEXT_TO_IMAGE_BRIEF, TEXT_TO_IMAGE_CAPTION, IMAGE_TO_IMAGE)

# The online model is served with this cap; long captions run past 2k tokens.
DEFAULT_MAX_NEW_TOKENS = 4096

# Training shrank larger references to this longest side, re-encoded as JPEG at this quality.
REFERENCE_MAX_SIDE_PX = 1024
REFERENCE_JPEG_QUALITY = 90
MAX_ASPECT_QUOTIENT = 6


def resolve_lora_dir(path_or_repo: str, *, weights: bool = True) -> str:
  """The adapter directory: a local one, or ``LORA_SUBFOLDER`` of a local weights directory
  or of a hub repo (downloaded if needed).

  ``weights=False`` skips the adapter and language-model head weights, for a caller that
  only needs the system prompts and sampling settings.
  """
  if os.path.isdir(path_or_repo):
    # A local weights directory holds the adapter in its subfolder, like a hub repo.
    subfolder = os.path.join(path_or_repo, LORA_SUBFOLDER)
    return subfolder if os.path.isdir(subfolder) else path_or_repo
  root = snapshot_download(
    repo_id=path_or_repo,
    allow_patterns=[f"{LORA_SUBFOLDER}/*"],
    ignore_patterns=None if weights else ["*.safetensors"],
  )
  path = os.path.join(root, LORA_SUBFOLDER)
  if not os.path.isdir(path):
    raise FileNotFoundError(f"{path_or_repo} has no {LORA_SUBFOLDER}/ directory")
  return path


def load_system_prompts(lora_dir: str) -> dict[str, str]:
  """The three system prompts the adapter was trained with, verbatim."""
  with open(os.path.join(lora_dir, SYSTEM_PROMPTS_FILENAME), encoding="utf-8") as f:
    stored = json.load(f)
  missing = [key for key in SYSTEM_PROMPT_KEYS if key not in stored]
  if missing:
    raise ValueError(f"{SYSTEM_PROMPTS_FILENAME} is missing {missing}")
  return {key: stored[key]["text"] for key in SYSTEM_PROMPT_KEYS}


def load_lm_head(
  lora_dir: str, *, device: str | torch.device, dtype: torch.dtype
) -> nn.Linear:
  """Load the Qwen3-VL language-model head stored in the adapter directory."""
  weight = load_file(os.path.join(lora_dir, LM_HEAD_FILENAME))[LM_HEAD_WEIGHT_KEY]
  vocab_size, hidden_size = weight.shape
  head = nn.Linear(hidden_size, vocab_size, bias=False)
  head.weight = nn.Parameter(weight.to(device=device, dtype=dtype), requires_grad=False)
  return head


def build_generative_model(text_encoder: Any, lm_head: nn.Linear) -> Any:
  """Combine the head-less text encoder and ``lm_head`` into a text generator.

  Returns a ``Qwen3VLForConditionalGeneration`` that uses ``text_encoder`` by reference, not a
  copy, so the pipeline keeps encoding prompts with the same module.
  """
  text_config = text_encoder.config.text_config
  expected = (text_config.vocab_size, text_config.hidden_size)
  if tuple(lm_head.weight.shape) != expected:
    raise ValueError(
      f"lm_head weight has shape {tuple(lm_head.weight.shape)}, but the text "
      f"encoder needs (vocab_size, hidden_size) = {expected}"
    )
  from transformers import Qwen3VLForConditionalGeneration  # type: ignore[attr-defined]

  with init_empty_weights():
    model = Qwen3VLForConditionalGeneration(text_encoder.config)
  model.model = text_encoder
  model.lm_head = lm_head
  return model.eval()


class HookedLora:
  """The adapter applied through forward hooks, for linear layers PEFT cannot wrap.

  FP8 text encoders hold their weights in ``Fp8Linear`` modules, which PEFT rejects. Each
  hook adds what PEFT's LoRA layer adds, ``B(A(x)) * alpha / r``, computed in the adapter's
  dtype. The hooks do nothing until ``enabled`` is set.
  """

  def __init__(
    self, text_encoder: nn.Module, lora_dir: str, device: torch.device
  ) -> None:
    with open(os.path.join(lora_dir, ADAPTER_CONFIG_FILENAME), encoding="utf-8") as f:
      config = json.load(f)
    unsupported = [
      key
      for key in (
        "use_dora",
        "use_rslora",
        "fan_in_fan_out",
        "lora_bias",
        "rank_pattern",
        "alpha_pattern",
      )
      if config.get(key)
    ]
    if unsupported:
      raise ValueError(f"the adapter uses {unsupported}, which hooks do not implement")
    self.scale = config["lora_alpha"] / config["r"]
    self.enabled = False
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    weights = load_file(os.path.join(lora_dir, ADAPTER_WEIGHTS_FILENAME))
    for key, tensor in weights.items():
      if not key.startswith(ADAPTER_KEY_PREFIX):
        raise ValueError(f"unexpected adapter key {key}")
      path, part, _ = key[len(ADAPTER_KEY_PREFIX) :].rsplit(".", 2)
      pairs.setdefault(path, {})[part] = tensor
    # Every pair is checked before the first hook is registered.
    targets = []
    for path, pair in pairs.items():
      module = text_encoder.get_submodule(path)
      if set(pair) != {"lora_A", "lora_B"}:
        raise ValueError(f"adapter weights for {path} are {sorted(pair)}")
      shape = (pair["lora_B"].shape[0], pair["lora_A"].shape[1])
      if shape != (module.out_features, module.in_features):
        raise ValueError(f"adapter for {path} has shape {shape}, the layer does not")
      if module._forward_hooks:
        raise ValueError(
          f"{path} already has a forward hook; use one instance per encoder"
        )
      targets.append((module, pair["lora_A"].to(device), pair["lora_B"].to(device)))
    self.handles = [
      module.register_forward_hook(self._hook(lora_a, lora_b))
      for module, lora_a, lora_b in targets
    ]

  def _hook(self, lora_a: torch.Tensor, lora_b: torch.Tensor) -> Any:
    def hook(module: nn.Module, args: tuple[Any, ...], output: torch.Tensor) -> Any:
      if not self.enabled:
        return None
      delta = F.linear(F.linear(args[0].to(lora_a.dtype), lora_a), lora_b) * self.scale
      return (output.to(lora_a.dtype) + delta).to(output.dtype)

    return hook


def order_element_keys(caption: str) -> str:
  """Put each element's keys in the order the caption verifier expects.

  The LLM sometimes writes an element's keys in another order (``desc`` before ``text``),
  which the pipeline would reject. Keys outside the schema are kept, after the known ones.
  """
  data = json.loads(caption)
  composition = data.get("compositional_deconstruction")
  elements = composition.get("elements") if isinstance(composition, dict) else None
  if isinstance(elements, list):
    verifier = CaptionVerifier()
    known = [*verifier.element_key_order_text, *verifier.element_key_order_obj]
    composition["elements"] = [
      {k: element[k] for k in [*known, *element] if k in element}
      if isinstance(element, dict)
      else element
      for element in elements
    ]
  return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def lowest_terms_aspect(width: int, height: int) -> str:
  """``width:height`` reduced by their gcd and clamped to 1:6..6:1, as in training."""
  if width <= 0 or height <= 0:
    raise ValueError(f"image size must be positive, got {width}x{height}")
  if width > MAX_ASPECT_QUOTIENT * height:
    return f"{MAX_ASPECT_QUOTIENT}:1"
  if height > MAX_ASPECT_QUOTIENT * width:
    return f"1:{MAX_ASPECT_QUOTIENT}"
  divisor = math.gcd(width, height)
  return f"{width // divisor}:{height // divisor}"


def text_to_image_user_turn(aspect_ratio: str, text: str) -> str:
  return f"Aspect ratio: {aspect_ratio}\nPrompt: {text}"


def image_to_image_user_text(
  prompt: str, reference_sizes: Sequence[tuple[int, int]]
) -> str:
  """The text part after the reference images; ratios come from the original sizes."""
  lines = [
    f"  image {i}: {lowest_terms_aspect(width, height)}"
    for i, (width, height) in enumerate(reference_sizes, start=1)
  ]
  return (
    "REFERENCE IMAGE ASPECT RATIOS:\n"
    + "\n".join(lines)
    + "\n\nUSER PROMPT:\n"
    + prompt
  )


def shrink_reference(image: Image.Image) -> Image.Image:
  """Downscale a reference the way training did; smaller images pass through unchanged."""
  if max(image.size) <= REFERENCE_MAX_SIDE_PX:
    return image
  image = image.copy()
  image.thumbnail((REFERENCE_MAX_SIDE_PX, REFERENCE_MAX_SIDE_PX))
  buffer = io.BytesIO()
  image.convert("RGB").save(buffer, format="JPEG", quality=REFERENCE_JPEG_QUALITY)
  buffer.seek(0)
  return Image.open(buffer)


def parse_brief(response: str) -> str:
  """The ``prompt`` string of a brief ``{"aspect_ratio": ..., "prompt": ...}``."""
  try:
    data = json.loads(_strip_code_fences(response))
  except json.JSONDecodeError:
    data = None
  brief = data.get("prompt") if isinstance(data, dict) else None
  if not isinstance(brief, str) or not brief.strip():
    raise RuntimeError(f"{LORA_MAGIC_PROMPT} returned no brief: {response[:500]}")
  return brief


def parse_text_to_image_caption(response: str) -> str:
  """The caption the pipeline reads: no aspect ratio, no bboxes, keys in verifier order."""
  response = _strip_code_fences(response)
  try:
    is_json_object = isinstance(json.loads(response), dict)
  except json.JSONDecodeError:
    is_json_object = False
  if not is_json_object:
    raise RuntimeError(
      f"{LORA_MAGIC_PROMPT} did not return a JSON caption: {response[:500]}"
    )
  return order_element_keys(strip_aspect_ratio_and_bboxes(response))


@dataclass(frozen=True)
class Expansion:
  """One expansion: the caption for the pipeline, and the brief it was written from."""

  caption: str
  brief: str | None


def expand_as_trained(
  generate: Callable[[str, list[dict[str, Any]]], str],
  system_prompts: dict[str, str],
  image_part: Callable[[Image.Image], dict[str, Any]],
  prompt: str,
  aspect_ratio: str,
  reference_images: Sequence[Image.Image] | None,
) -> Expansion:
  """Run the calls the LoRA was trained on, through ``generate(system_prompt, user_content)``.

  ``image_part`` turns a reference (already shrunk as in training) into the content part the
  generator takes.
  """
  if reference_images:
    sizes = [image.size for image in reference_images]
    content = [image_part(shrink_reference(image)) for image in reference_images]
    content.append({"type": "text", "text": image_to_image_user_text(prompt, sizes)})
    response = generate(system_prompts[IMAGE_TO_IMAGE], content)
    return Expansion(
      caption=extract_instruction_caption(_strip_code_fences(response)), brief=None
    )

  brief = parse_brief(
    generate(
      system_prompts[TEXT_TO_IMAGE_BRIEF],
      [{"type": "text", "text": text_to_image_user_turn(aspect_ratio, prompt)}],
    )
  )
  response = generate(
    system_prompts[TEXT_TO_IMAGE_CAPTION],
    [{"type": "text", "text": text_to_image_user_turn(aspect_ratio, brief)}],
  )
  return Expansion(caption=parse_text_to_image_caption(response), brief=brief)


def png_data_url(image: Image.Image) -> str:
  buffer = io.BytesIO()
  image.convert("RGB").save(buffer, format="PNG")
  return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


class Qwen3VlLoraMagicPrompt(MagicPrompt):
  """Magic prompt with a LoRA on the pipeline's Qwen3-VL text encoder, run locally.

  Text-to-image and image-to-image. Attaching the adapter wraps the text encoder's linear
  layers in place; the adapter is disabled right away and enabled only inside ``expand``, so
  the pipeline keeps encoding prompts with the unmodified weights. Not thread-safe: a
  ``pipe(...)`` call running while ``expand`` generates would encode with the adapter on.
  One instance per text encoder. On an FP8 text encoder, whose linear layers PEFT cannot
  wrap, the adapter is applied through forward hooks instead (``HookedLora``).

  Args:
    text_encoder: The pipeline's ``text_encoder`` (stock Qwen3-VL-8B-Instruct weights).
    lora_dir: Directory holding the adapter, ``lm_head.safetensors``, the system prompts, the
      generation config and the processor files (``resolve_lora_dir``).
    max_new_tokens: Upper bound on each response, in tokens.
    seed: Makes sampling reproducible. ``None`` draws from the global RNG.
  """

  def __init__(
    self,
    text_encoder: Any,
    lora_dir: str,
    *,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    seed: int | None = None,
  ) -> None:
    # A second adapter under the same name would silently overwrite the first one's weights.
    if any(isinstance(module, BaseTunerLayer) for module in text_encoder.modules()):
      raise ValueError(
        "text_encoder already carries an adapter; use one instance per encoder"
      )
    # Everything that can fail is loaded before the shared encoder is modified.
    self.processor = AutoProcessor.from_pretrained(lora_dir)
    self.generation_config = GenerationConfig.from_pretrained(lora_dir)
    self.system_prompts = load_system_prompts(lora_dir)
    device = next(text_encoder.parameters()).device
    dtype = next(text_encoder.parameters()).dtype
    is_fp8 = any(isinstance(module, Fp8Linear) for module in text_encoder.modules())
    lm_head = load_lm_head(lora_dir, device=device, dtype=dtype)
    model = build_generative_model(text_encoder, lm_head)
    self._hooked_lora: HookedLora | None = None
    self.model: Any
    if is_fp8:
      self._hooked_lora = HookedLora(text_encoder, lora_dir, device)
      self.model = model
    else:
      self.model = cast(
        Any,
        PeftModel.from_pretrained(
          model, lora_dir, adapter_name=ADAPTER_NAME, is_trainable=False
        ),
      )
      self.model.base_model.disable_adapter_layers()
    self.device = device
    self.max_new_tokens = max_new_tokens
    self.seed = seed

  @classmethod
  def from_pipeline(cls, pipe: Any, lora: str, **kwargs: Any) -> Qwen3VlLoraMagicPrompt:
    """Build from a loaded ``Ideogram4_6Pipeline``; ``lora`` is a directory or hub repo id."""
    return cls(pipe.text_encoder, resolve_lora_dir(lora), **kwargs)

  @contextlib.contextmanager
  def _adapter_enabled(self) -> Iterator[None]:
    if self._hooked_lora is not None:
      self._hooked_lora.enabled = True
      try:
        yield
      finally:
        self._hooked_lora.enabled = False
      return
    self.model.base_model.enable_adapter_layers()
    try:
      yield
    finally:
      self.model.base_model.disable_adapter_layers()

  def _generate(self, system_prompt: str, user_content: list[dict[str, Any]]) -> str:
    messages = [
      {"role": "system", "content": system_prompt},
      {"role": "user", "content": user_content},
    ]
    inputs = self.processor.apply_chat_template(
      messages,
      add_generation_prompt=True,
      tokenize=True,
      return_dict=True,
      return_tensors="pt",
    ).to(self.device)
    fork_devices = [self.device] if self.device.type == "cuda" else []
    with (
      torch.no_grad(),
      torch.random.fork_rng(devices=fork_devices, enabled=self.seed is not None),
      self._adapter_enabled(),
    ):
      if self.seed is not None:
        torch.manual_seed(self.seed)
      generated = self.model.generate(
        **inputs,
        generation_config=self.generation_config,
        max_new_tokens=self.max_new_tokens,
      )
    new_tokens = generated[0, inputs["input_ids"].shape[1] :]
    eos_ids = self.generation_config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
    if len(new_tokens) >= self.max_new_tokens and int(new_tokens[-1]) not in eos_ids:
      raise RuntimeError(
        f"{LORA_MAGIC_PROMPT} hit max_new_tokens={self.max_new_tokens}; the response is cut off"
      )
    return str(self.processor.decode(new_tokens, skip_special_tokens=True))

  def expand_with_brief(
    self,
    prompt: str,
    aspect_ratio: str = "1:1",
    reference_images: Sequence[Image.Image] | None = None,
  ) -> Expansion:
    """Like ``expand``, but also returns the text-to-image brief (``None`` for edits)."""
    return expand_as_trained(
      self._generate,
      self.system_prompts,
      lambda image: {"type": "image", "image": image},
      prompt,
      aspect_ratio,
      reference_images,
    )

  def expand(
    self,
    prompt: str,
    aspect_ratio: str = "1:1",
    reference_images: Sequence[Image.Image] | None = None,
  ) -> str:
    return self.expand_with_brief(prompt, aspect_ratio, reference_images).caption


class Qwen3VlLoraServerMagicPrompt(MagicPrompt):
  """The LoRA magic prompt, generated by a separate OpenAI-compatible server.

  The server (vLLM, for example) serves stock Qwen3-VL-8B-Instruct with the magic-prompt LoRA
  loaded as an adapter under the name ``SERVER_MODEL_NAME``. Requests are built exactly as
  for ``Qwen3VlLoraMagicPrompt``: the same system prompts, user turns and sampling settings,
  read from the adapter directory. Nothing is loaded on this machine, so it works with any
  pipeline weights, quantized ones included, and is several times faster.

  Args:
    base_url: The server's API root, e.g. ``http://localhost:8000/v1``.
    lora_dir: Directory holding the system prompts and generation config
      (``resolve_lora_dir(repo, weights=False)``).
    model: The name the server gives the adapter. Not the base model's name: a server
      that loads the LoRA as an adapter also serves the base model without it.
    api_key: Sent as a bearer token if the server requires one. Give the server's own key,
      never an OpenRouter key.
    max_new_tokens: Upper bound on each response, in tokens.
    seed: Makes sampling reproducible. ``None`` lets the server draw one.
    timeout: Seconds to wait for each response.
  """

  def __init__(
    self,
    base_url: str,
    lora_dir: str,
    *,
    model: str = SERVER_MODEL_NAME,
    api_key: str | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    seed: int | None = None,
    timeout: float = 600.0,
  ) -> None:
    self.base_url = base_url.rstrip("/")
    self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    self.system_prompts = load_system_prompts(lora_dir)
    self.generation_config = GenerationConfig.from_pretrained(lora_dir)
    self.timeout = timeout
    self.max_new_tokens = max_new_tokens
    self.seed = seed
    self.model = model

  def _generate(self, system_prompt: str, user_content: list[dict[str, Any]]) -> str:
    config = self.generation_config
    body: dict[str, Any] = {
      "model": self.model,
      "messages": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
      ],
      "max_tokens": self.max_new_tokens,
      "temperature": config.temperature if config.do_sample else 0.0,
      "top_p": config.top_p,
      # top_k and repetition_penalty are outside the OpenAI schema; vLLM and SGLang take them.
      "top_k": config.top_k,
      "repetition_penalty": config.repetition_penalty,
    }
    if self.seed is not None:
      body["seed"] = self.seed
    response = requests.post(
      f"{self.base_url}/chat/completions",
      headers=self.headers,
      json=body,
      timeout=self.timeout,
    )
    if not response.ok:
      raise RuntimeError(
        f"magic-prompt server returned {response.status_code}: {response.text[:500]}"
      )
    choices = response.json().get("choices") or []
    if not choices:
      raise RuntimeError(
        f"magic-prompt server returned no choices: {response.text[:500]}"
      )
    if choices[0].get("finish_reason") == "length":
      raise RuntimeError(
        f"{LORA_MAGIC_PROMPT} hit max_new_tokens={self.max_new_tokens}; the response is cut off"
      )
    content = choices[0].get("message", {}).get("content")
    if not content:
      raise RuntimeError(f"magic-prompt server returned an empty message: {choices[0]}")
    return str(content)

  def expand_with_brief(
    self,
    prompt: str,
    aspect_ratio: str = "1:1",
    reference_images: Sequence[Image.Image] | None = None,
  ) -> Expansion:
    """Like ``expand``, but also returns the text-to-image brief (``None`` for edits)."""
    return expand_as_trained(
      self._generate,
      self.system_prompts,
      lambda image: {"type": "image_url", "image_url": {"url": png_data_url(image)}},
      prompt,
      aspect_ratio,
      reference_images,
    )

  def expand(
    self,
    prompt: str,
    aspect_ratio: str = "1:1",
    reference_images: Sequence[Image.Image] | None = None,
  ) -> str:
    return self.expand_with_brief(prompt, aspect_ratio, reference_images).caption
