"""Offline CPU tests for live estimates from the 4.6 sampler."""

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import AutoTokenizer

from test_pipeline_ideogram4_6 import _tiny_pipeline


@pytest.fixture
def pipe(monkeypatch):
  def tokenizer(*args, **kwargs):
    return {"input_ids": torch.tensor([[1, 2, 3]])}

  monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
  return _tiny_pipeline()


@pytest.mark.parametrize("editing", [False, True], ids=["text", "edit"])
def test_preview_does_not_change_seeded_output(pipe, editing):
  options = {"width": 96, "height": 64, "seed": 21, "num_steps": 4}
  if editing:
    reference = Image.new("RGB", (96, 64), "blue")
    options["reference_images"] = [[reference]]
  expected = pipe("a dog", **options)[0]
  previews = []
  result = pipe("a dog", on_preview=lambda *args: previews.append(args), **options)[0]
  assert [(step, total) for step, total, _ in previews] == [(3, 4), (4, 4)]
  assert all(img.mode == "RGB" and img.size == (96, 64) for _, _, img in previews)
  assert result.tobytes() == expected.tobytes()


def test_preview_extrapolates_constant_velocity_to_first_clean_image(pipe):
  # With constant velocity, the first Euler tangent already predicts the endpoint.
  pipe.conditional_transformer.register_forward_hook(
    lambda m, a, out: torch.full_like(out, 0.75)
  )
  previews = []
  images = pipe(
    ["a dog", "a cat"],
    width=64,
    height=64,
    seed=0,
    num_steps=4,
    schedule=lambda fractions: 1 - fractions,
    on_preview=lambda step, total, img: previews.append(img),
    preview_interval=2,
  )
  assert len(previews) == 2
  assert images[0].tobytes() != images[1].tobytes()
  for preview in previews:
    # Single-image vs batched CPU convolution and Euler accumulation can differ
    # by roundoff at a quantization boundary.
    np.testing.assert_allclose(
      np.asarray(preview), np.asarray(images[0]), rtol=0, atol=1
    )


def test_oversized_preview_is_bounded_and_callback_can_interrupt(pipe):
  def interrupt(step, total, image):
    assert (step, total, image.size) == (1, 2, (384, 96))
    raise InterruptedError("stop previewing")

  with pytest.raises(InterruptedError, match="stop previewing"):
    pipe(
      "a dog",
      width=512,
      height=128,
      num_steps=2,
      on_preview=interrupt,
      preview_interval=1,
    )


def test_invalid_preview_interval(pipe):
  with pytest.raises(ValueError, match="preview_interval"):
    pipe("a dog", width=64, height=64, on_preview=lambda *_: None, preview_interval=0)
