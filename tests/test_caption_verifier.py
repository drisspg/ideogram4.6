"""Tests for the image-to-image instruction caption checks in CaptionVerifier."""

from __future__ import annotations

import copy
import json

from ideogram4.caption_verifier import CaptionVerifier

_INSTRUCTION_CAPTION = {
  "instruction_caption": {
    "high_level_instruction": "The dog from image 1 on a beach",
    "content_change_instructions": [
      {
        "type": "background_variation",
        "desc": "Replace the lawn of image 1 with pale sand.",
      }
    ],
    "content_that_stay_the_same": [
      {"type": "character_reference:character_same", "desc": "The dog from image 1."}
    ],
    "style_change_instructions": [],
    "style_that_stay_the_same": [
      {"type": "style_reference", "desc": "The photographic style of image 1."}
    ],
  }
}


def test_instruction_caption_passes():
  assert CaptionVerifier().verify(_INSTRUCTION_CAPTION) == []
  raw = json.dumps(_INSTRUCTION_CAPTION, ensure_ascii=False, separators=(",", ":"))
  assert CaptionVerifier().verify_raw(raw) == []


def test_instruction_caption_rejects_other_top_level_keys():
  caption = {**_INSTRUCTION_CAPTION, "target_canvas": {"aspect_ratio": "1:1"}}
  assert CaptionVerifier().verify(caption) == [
    "root: unknown keys ['target_canvas'] (not in schema)"
  ]


def test_instruction_caption_missing_key():
  caption = copy.deepcopy(_INSTRUCTION_CAPTION)
  del caption["instruction_caption"]["style_that_stay_the_same"]
  assert CaptionVerifier().verify(caption) == [
    "instruction_caption: keys ['style_that_stay_the_same'] must exist"
  ]


def test_instruction_caption_key_order():
  body = _INSTRUCTION_CAPTION["instruction_caption"]
  caption = {"instruction_caption": dict(reversed(list(body.items())))}
  (warning,) = CaptionVerifier().verify(caption)
  assert warning.startswith("instruction_caption: key order is")


def test_instruction_caption_entries():
  caption = copy.deepcopy(_INSTRUCTION_CAPTION)
  body = caption["instruction_caption"]
  body["content_change_instructions"] = [
    {"desc": "d", "type": "object_add"},
    {"type": "object_add"},
    {"type": "object_add", "desc": 3},
    {"type": "object_add", "desc": "d", "bbox": [0, 0, 1, 1]},
    "not a dict",
  ]
  body["style_change_instructions"] = "none"
  path = "instruction_caption.content_change_instructions"
  assert CaptionVerifier().verify(caption) == [
    f"{path}[0]: key order is ('desc', 'type'), expected ('type', 'desc')",
    f"{path}[1]: keys ['desc'] must exist",
    f"{path}[2].desc: expected a string, got int",
    f"{path}[3]: keys ['bbox'] are not allowed in this context",
    f"{path}[4]: expected a dict",
    "instruction_caption.style_change_instructions: expected a list",
  ]


def test_text_to_image_caption_still_requires_compositional_deconstruction():
  assert CaptionVerifier().verify({"high_level_description": "a dog"}) == [
    "root: 'compositional_deconstruction' must exist"
  ]
