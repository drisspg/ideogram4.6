"""Tests for the diff-snapback composite."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from ideogram4.snapback import (
  BLUR,
  CHANGE_THRESHOLD,
  FEATHER,
  _shade_ring,
  diff_snapback,
)


def _solid(
  color: tuple[int, int, int], size: tuple[int, int] = (256, 256)
) -> Image.Image:
  return Image.new("RGB", size, color)


def test_default_parameters() -> None:
  assert (CHANGE_THRESHOLD, BLUR, FEATHER) == (15.0, 8.0, 60.0)


def test_unchanged_pixels_come_back_byte_exact() -> None:
  reference = Image.effect_noise((256, 256), 40).convert("RGB")
  # The output drifts everywhere by a few levels and repaints one square.
  output_array = np.asarray(reference, np.int16) + 3
  output_array[64:128, 64:128] = 250
  output = Image.fromarray(output_array.clip(0, 255).astype(np.uint8))

  snapped = np.asarray(diff_snapback(output, reference))

  assert (snapped[200:, 200:] == np.asarray(reference)[200:, 200:]).all()
  assert snapped[90:100, 90:100].mean() > 200


def test_identical_output_snaps_back_to_the_reference_exactly() -> None:
  reference = Image.effect_noise((128, 96), 50).convert("RGB")

  snapped = diff_snapback(reference.copy(), reference)

  assert np.array_equal(np.asarray(snapped), np.asarray(reference))


def test_masked_region_survives_even_without_pixel_change() -> None:
  reference = _solid((0, 0, 0), size=(64, 64))
  output = _solid((255, 255, 255), size=(64, 64))
  mask = Image.new("L", (64, 64), 0)
  mask.paste(255, (0, 0, 16, 16))

  snapped = np.asarray(
    diff_snapback(output, reference, mask, change_thr=1e9, feather=0, shade_match=False)
  )

  assert (snapped[:16, :16] == 255).all()
  assert (snapped[16:, 16:] == 0).all()


def test_reference_of_different_size_is_resized_to_the_output() -> None:
  reference = _solid((10, 10, 10), size=(300, 200))
  output = _solid((10, 10, 10), size=(256, 256))

  assert diff_snapback(output, reference).size == (256, 256)


def test_shade_ring_matches_discrete_ellipse_at_borders_and_overlaps() -> None:
  core = np.zeros((163, 229), dtype=np.uint8)
  core[:34, :51] = 1
  core[71:93, 64:68] = 1
  core[85:112, 79:105] = 1
  core[102, -1] = core[-1, -1] = 1
  radius = 19
  ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)

  np.testing.assert_array_equal(
    _shade_ring(core, radius), cv2.dilate(core, ellipse) > core
  )


def test_change_reference_decouples_detection_from_composite_base() -> None:
  reference = Image.effect_noise((256, 256), 60).convert("RGB")
  round_tripped = reference.resize((128, 128), Image.Resampling.LANCZOS).resize(
    (256, 256), Image.Resampling.LANCZOS
  )

  snapped = diff_snapback(round_tripped, reference, change_reference=round_tripped)

  assert np.array_equal(np.asarray(snapped), np.asarray(reference))
