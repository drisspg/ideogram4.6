"""Tests for the CFG-free Ideogram 4.6 dev pipeline, on tiny randomly initialized components.

Run with: python -m pytest tests (after pip install -e .)
"""

from __future__ import annotations

import inspect
import math
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import AutoTokenizer, Qwen3VLConfig, Qwen3VLModel

from ideogram4 import PRESETS_4_6, check_sizes, diff_snapback
from ideogram4.autoencoder import AutoEncoder, AutoEncoderParams
from ideogram4.constants import IMAGE_POSITION_OFFSET, QWEN3_VL_ACTIVATION_LAYERS
from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer
from ideogram4.pipeline_ideogram4_6 import (
  Ideogram4_6Pipeline,
  Ideogram4_6PipelineConfig,
  _build_transformer,
)
from ideogram4.scheduler import get_schedule_for_resolution

_TEXT_HIDDEN_SIZE = 8
_CAPTION = "a dog is dancing"


def _tiny_transformer_config() -> Ideogram4_6Config:
  return Ideogram4_6Config(
    emb_dim=32,
    num_layers=2,
    num_heads=4,
    intermediate_size=32,
    adanln_dim=16,
    llm_features_dim=_TEXT_HIDDEN_SIZE * len(QWEN3_VL_ACTIVATION_LAYERS),
    rope_theta=10_000,
    mrope_section=(2, 1, 1),
  )


def _tiny_pipeline() -> Ideogram4_6Pipeline:
  torch.manual_seed(0)
  transformer = Ideogram4_6Transformer(_tiny_transformer_config()).eval()
  text_encoder = Qwen3VLModel(
    Qwen3VLConfig(
      text_config={
        "hidden_size": _TEXT_HIDDEN_SIZE,
        "num_hidden_layers": max(QWEN3_VL_ACTIVATION_LAYERS) + 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 16,
        "head_dim": 8,
        "vocab_size": 151936,
        "max_position_embeddings": 256,
        "rope_theta": 10_000.0,
      },
      vision_config={
        "hidden_size": 8,
        "depth": 2,
        "num_heads": 2,
        "intermediate_size": 16,
        "out_hidden_size": _TEXT_HIDDEN_SIZE,
        "patch_size": 14,
      },
    )
  ).eval()
  tokenizer = AutoTokenizer.from_pretrained(
    "hf-internal-testing/tiny-random-Qwen2VLForConditionalGeneration"
  )
  autoencoder = AutoEncoder(
    AutoEncoderParams(resolution=64, ch=32, num_res_blocks=1)
  ).eval()
  return Ideogram4_6Pipeline(
    conditional_transformer=transformer,
    text_encoder=text_encoder,
    text_tokenizer=tokenizer,
    autoencoder=autoencoder,
    # The tiny test model generates 64x64 images, below the sizes the real model supports.
    config=Ideogram4_6PipelineConfig(min_image_side=64),
    device=torch.device("cpu"),
    dtype=torch.float32,
  )


@pytest.fixture(scope="module")
def pipe() -> Ideogram4_6Pipeline:
  return _tiny_pipeline()


def _generate(pipe: Ideogram4_6Pipeline, **overrides: Any) -> Image.Image:
  kwargs: dict[str, Any] = {
    "height": 64,
    "width": 64,
    "num_steps": 2,
    "seed": 0,
  }
  kwargs.update(overrides)
  return pipe(_CAPTION, **kwargs)[0]


def test_natural_language_prompt_is_not_verified(pipe):
  pipe._verify_prompts(["a dog is dancing"])


def test_malformed_json_prompt_raises(pipe):
  with pytest.raises(ValueError, match="caption verifier flagged prompt"):
    pipe._verify_prompts(['{"high_level_description": "a dog"}'])
  with pytest.warns(UserWarning, match="caption verifier flagged prompt"):
    pipe._verify_prompts(['{"high_level_description": '], raise_on_issues=False)


def test_runs_one_transformer_pass_per_step(pipe):
  calls = []
  handle = pipe.conditional_transformer.register_forward_hook(
    lambda *_: calls.append(1)
  )
  try:
    image = _generate(pipe, num_steps=3)
  finally:
    handle.remove()

  assert image.size == (64, 64)
  assert len(calls) == 3


def test_has_no_classifier_free_guidance(pipe):
  assert not hasattr(pipe, "unconditional_transformer")
  assert not hasattr(Ideogram4_6PipelineConfig(), "unconditional_index_filename")

  call_parameters = inspect.signature(Ideogram4_6Pipeline.__call__).parameters
  assert "guidance_scale" not in call_parameters
  assert "guidance_schedule" not in call_parameters
  with pytest.raises(TypeError):
    pipe(_CAPTION, guidance_scale=3.0)


def test_defaults_are_the_cfg_free_sampler(pipe):
  call_parameters = inspect.signature(Ideogram4_6Pipeline.__call__).parameters
  preset = PRESETS_4_6["V4_6_TURBO_12"]
  assert call_parameters["num_steps"].default == preset.num_steps == 12
  assert call_parameters["mu"].default == preset.mu == 1.25
  assert call_parameters["std"].default == preset.std == 2.25
  assert call_parameters["alpha"].default == preset.alpha == 0.25

  default = _generate(pipe)
  explicit = _generate(pipe, mu=1.25, std=2.25, alpha=0.25)
  other_alpha = _generate(pipe, mu=1.25, std=2.25, alpha=0.5)
  assert default.tobytes() == explicit.tobytes()
  assert default.tobytes() != other_alpha.tobytes()


def test_reference_images_change_the_output(pipe):
  reference = Image.effect_noise((64, 64), 64).convert("RGB")
  with_reference = _generate(pipe, reference_images=[[reference]])
  without_reference = _generate(pipe)

  assert with_reference.size == (64, 64)
  assert with_reference.tobytes() != without_reference.tobytes()


def test_default_size_limits():
  config = Ideogram4_6PipelineConfig()
  assert (config.min_image_side, config.max_image_side) == (256, 8192)
  assert config.max_image_pixels == config.max_reference_pixels == 4096 * 4096
  assert config.max_aspect_ratio == 6.0
  assert config.max_reference_tokens == 20480


@pytest.mark.parametrize(
  ("width", "height", "ok"),
  [
    (256, 256, True),
    (4096, 4096, True),
    (8192, 2048, True),
    (1536, 256, True),  # exactly 6:1
    (240, 1024, False),  # side too small
    (8208, 1024, False),  # side too large
    (4096, 4112, False),  # too many pixels
    (1552, 256, False),  # aspect ratio above 6:1
  ],
)
def test_check_image_size(pipe, monkeypatch, width, height, ok):
  monkeypatch.setattr(pipe, "config", Ideogram4_6PipelineConfig())
  if ok:
    pipe._check_image_size("image", width, height)
  else:
    with pytest.raises(ValueError, match="outside the sizes the model supports"):
      pipe._check_image_size("image", width, height)


def test_output_size_outside_supported_sizes_raises(pipe):
  with pytest.raises(ValueError, match="the output image is 32x64"):
    pipe(_CAPTION, height=64, width=32, raise_on_caption_issues=False)


def test_reference_size_outside_supported_sizes_raises(pipe):
  too_small = Image.new("RGB", (48, 64))
  with pytest.raises(
    ValueError, match=r"reference image 0 \(48x64 before resizing\) is 32x64"
  ):
    pipe(
      _CAPTION,
      reference_images=[[too_small]],
      height=64,
      width=64,
      raise_on_caption_issues=False,
    )
  too_wide = Image.new("RGB", (512, 64))
  with pytest.raises(ValueError, match="reference image 0"):
    pipe(
      _CAPTION,
      reference_images=[[too_wide]],
      height=64,
      width=64,
      raise_on_caption_issues=False,
    )


def test_presets():
  assert set(PRESETS_4_6) == {"V4_6_TURBO_12"}
  preset = PRESETS_4_6["V4_6_TURBO_12"]
  assert (preset.num_steps, preset.mu, preset.std, preset.alpha) == (
    12,
    1.25,
    2.25,
    0.25,
  )


def test_schedule_alpha():
  assert get_schedule_for_resolution(
    (1024, 1024), known_mean=0.0, std=1.5
  ).mean == pytest.approx(0.5 * math.log(4.0))
  schedule = get_schedule_for_resolution(
    (2048, 2048), known_mean=1.25, std=2.25, alpha=0.25
  )
  assert schedule.mean == pytest.approx(1.25 + 0.25 * math.log(16.0))
  assert schedule.std == 2.25


def test_bfloat16_load_keeps_rotary_angles_in_float32():
  config = _tiny_transformer_config()
  state_dict = Ideogram4_6Transformer(config).state_dict()
  device = torch.device("cpu")
  float32 = _build_transformer(config, dict(state_dict), device, torch.float32)
  bfloat16 = _build_transformer(config, dict(state_dict), device, torch.bfloat16)
  assert bfloat16.input_proj.weight.dtype == torch.bfloat16

  position_ids = IMAGE_POSITION_OFFSET + torch.arange(48).view(1, 16, 3)
  expected_cos, expected_sin = float32.rotary_emb(position_ids)
  cos, sin = bfloat16.rotary_emb(position_ids)
  assert torch.equal(cos, expected_cos)
  assert torch.equal(sin, expected_sin)


def test_output_size_defaults_to_the_reference_size(pipe):
  reference = Image.effect_noise((96, 64), 64).convert("RGB")
  default = pipe(_CAPTION, reference_images=[[reference]], num_steps=2, seed=0)[0]
  explicit = _generate(pipe, reference_images=[[reference]], height=64, width=96)

  assert default.size == (96, 64)
  assert default.tobytes() == explicit.tobytes()


def test_output_is_resized_to_a_reference_size_off_the_grid(pipe):
  reference = Image.effect_noise((100, 75), 64).convert("RGB")
  with pytest.warns(UserWarning, match=r"resized to \(96, 64\)"):
    default = pipe(_CAPTION, reference_images=[[reference]], num_steps=2, seed=0)[0]
  with pytest.warns(UserWarning, match=r"resized to \(96, 64\)"):
    explicit = _generate(pipe, reference_images=[[reference]], height=64, width=96)

  assert default.size == (100, 75)
  assert explicit.size == (96, 64)
  resized = explicit.resize((100, 75), Image.Resampling.BICUBIC)
  assert default.tobytes() == resized.tobytes()


def test_output_size_is_required_without_reference_images(pipe):
  with pytest.raises(ValueError, match="height and width are required"):
    pipe(_CAPTION, num_steps=2)
  reference = Image.new("RGB", (64, 64))
  with pytest.raises(ValueError, match="height and width are required"):
    pipe([_CAPTION, _CAPTION], reference_images=[[reference], []], num_steps=2)


def test_height_and_width_must_be_given_together(pipe):
  reference = Image.new("RGB", (64, 64))
  with pytest.raises(ValueError, match="both height and width, or neither"):
    pipe(_CAPTION, reference_images=[[reference]], height=64, num_steps=2)


def test_output_size_is_required_when_reference_sizes_differ(pipe):
  references = [[Image.new("RGB", (64, 64))], [Image.new("RGB", (96, 64))]]
  with pytest.raises(ValueError, match="differ in size"):
    pipe([_CAPTION, _CAPTION], reference_images=references, num_steps=2)


def _drifted_with_edit(reference: Image.Image) -> Image.Image:
  """The reference shifted by one level everywhere, with its top-left corner repainted."""
  array = np.asarray(reference, np.int16) + 1
  array[:16, :16] = 250
  return Image.fromarray(array.clip(0, 255).astype(np.uint8))


def test_snapback_is_applied_by_default(pipe, monkeypatch):
  reference = Image.effect_noise((96, 64), 40).convert("RGB")
  generated = _drifted_with_edit(reference)
  monkeypatch.setattr(pipe, "_decode", lambda z, **kwargs: [generated.copy()])

  snapped = pipe(_CAPTION, reference_images=[[reference]], num_steps=2)[0]
  raw = pipe(_CAPTION, reference_images=[[reference]], num_steps=2, snapback=False)[0]

  assert snapped.tobytes() == diff_snapback(generated, reference).tobytes()
  assert snapped.tobytes() != generated.tobytes()
  assert raw.tobytes() == generated.tobytes()


def test_snapback_skips_outputs_of_another_size_and_text_to_image(pipe, monkeypatch):
  reference = Image.effect_noise((96, 64), 40).convert("RGB")
  generated = _drifted_with_edit(Image.effect_noise((64, 64), 40).convert("RGB"))
  monkeypatch.setattr(pipe, "_decode", lambda z, **kwargs: [generated.copy()])

  reframed = _generate(pipe, reference_images=[[reference]])
  text_to_image = _generate(pipe)

  assert reframed.tobytes() == generated.tobytes()
  assert text_to_image.tobytes() == generated.tobytes()


@pytest.mark.parametrize(
  ("kwargs", "match"),
  [
    ({"height": 1024}, "both height and width"),
    ({}, "height and width are required"),
    ({"height": 1000, "width": 1000}, "multiples of 16"),
    ({"height": 8192, "width": 8192}, "the output image is 8192x8192"),
  ],
)
def test_check_sizes_rejects_bad_output_sizes(kwargs, match):
  with pytest.raises(ValueError, match=match):
    check_sizes(**kwargs)


def test_check_sizes_returns_the_generation_size():
  assert check_sizes(height=1024, width=1536) == (1536, 1024)
  # Without a size, the first reference's size snapped to the 32-pixel grid.
  assert check_sizes([[Image.new("RGB", (1000, 750))]]) == (992, 736)
  with pytest.raises(ValueError, match="reference image 0"):
    check_sizes([[Image.new("RGB", (100, 100))]], height=1024, width=1024)
