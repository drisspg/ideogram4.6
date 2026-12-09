from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

CHANGE_THRESHOLD = 15.0
BLUR = 8.0
FEATHER = 60.0


def diff_snapback(
  output: Image.Image,
  reference: Image.Image,
  mask: Image.Image | None = None,
  *,
  change_thr: float = CHANGE_THRESHOLD,
  blur: float = BLUR,
  feather: float = FEATHER,
  shade_match: bool = True,
  change_reference: Image.Image | None = None,
) -> Image.Image:
  """Restore the pixels of output that the edit did not change from reference."""

  def rgb_pixels(image: Image.Image) -> NDArray[np.uint8]:
    image = image.convert("RGB")
    if image.size != output.size:
      image = image.resize(output.size, Image.Resampling.LANCZOS)
    return np.asarray(image)

  out = rgb_pixels(output)
  ref = rgb_pixels(reference)
  cref = ref if change_reference is None else rgb_pixels(change_reference)
  d: NDArray[Any] = cv2.absdiff(out, cref).mean(-1, dtype=np.float32)
  if blur > 0:
    d = cv2.GaussianBlur(d, (0, 0), blur)
  core: NDArray[Any] = d >= change_thr
  if mask is not None:
    m = mask.convert("L")
    if m.size != output.size:
      m = m.resize(output.size, Image.Resampling.NEAREST)
    core = core | (np.asarray(m) > 127)
  core = core.astype(np.uint8)

  if feather > 0:
    dist = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
    a = np.clip(1.0 - dist / feather, 0.0, 1.0)
    a = a * a * (3 - 2 * a)
  else:
    a = core.astype(np.float32)

  if shade_match and core.any():
    ring = _shade_ring(core, max(int(round(feather)), 1))
    if ring.sum() > 50:
      lo_lab = _to_lab(out)
      lr_lab = _to_lab(ref)
      for c in range(3):
        lo_lab[..., c] += float(
          lr_lab[..., c][ring].mean() - lo_lab[..., c][ring].mean()
        )
      out = _from_lab(lo_lab)

  a = a[..., None]
  res = ref * (1 - a) + out * a
  return Image.fromarray(res.clip(0, 255).astype(np.uint8))


def _shade_ring(core: NDArray[np.uint8], radius: int) -> NDArray[np.bool_]:
  """Return the pixels outside core covered by OpenCV's discrete ellipse."""
  kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
  if radius < 16:
    return cv2.dilate(core, kernel) > core

  # A row of the ellipse expands each horizontal core run on both sides.
  # Accumulate the interval endpoints, then take their union with a prefix sum.
  edges = np.diff(core.view(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
  # For highly fragmented masks, dense morphology avoids expanding many runs.
  if np.count_nonzero(edges) * radius > core.size:
    return cv2.dilate(core, kernel) > core

  rows, starts = np.nonzero(edges == 1)
  _, ends = np.nonzero(edges == -1)
  h, w = core.shape
  counts = np.zeros((h, w + 1), dtype=np.int32)
  half_widths = kernel.sum(axis=1, dtype=np.intp) // 2
  for dy, width in enumerate(half_widths, -radius):
    lo, hi = rows.searchsorted((-dy, h - dy))
    yy = rows[lo:hi] + dy
    np.add.at(counts, (yy, np.maximum(starts[lo:hi] - width, 0)), 1)
    np.subtract.at(counts, (yy, np.minimum(ends[lo:hi] + width, w)), 1)
  np.cumsum(counts, axis=1, dtype=np.int32, out=counts)
  return (counts[:, :-1] != 0) & (core == 0)


def _to_lab(rgb_uint8: NDArray[Any]) -> NDArray[Any]:
  return np.asarray(
    cv2.cvtColor(rgb_uint8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
  )


def _from_lab(lab: NDArray[Any]) -> NDArray[Any]:
  rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
  return np.asarray((rgb.clip(0, 1) * 255).round().astype(np.uint8))
