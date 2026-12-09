"""Compare compact conditioning to a full-length Qwen and DiT run on CPU."""

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer

from ideogram4.constants import LLM_TOKEN_INDICATOR
from test_pipeline_ideogram4_6 import _tiny_pipeline


def test_mixed_reference_batch_matches_dense_conditioning(monkeypatch):
  prompt_tokens = [torch.tensor([7, 4]), torch.tensor([3, 1, 8, 2])]

  def tokenizer(text, **kwargs):
    ids = prompt_tokens[0 if "blue" in text else 1]
    return {"input_ids": ids.unsqueeze(0)}

  monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
  pipe = _tiny_pipeline()
  prompts = ["blue", "a patch of red"]
  options = dict(
    reference_images=[
      [Image.new("RGB", (64, 64), "blue")],
      [Image.new("RGB", (128, 64), "red")],
    ],
    width=64,
    height=64,
    seed=42,
    num_steps=2,
    snapback=False,
  )
  compact = pipe(prompts, **options)
  encode = pipe._encode_text

  def dense_conditioning(token_ids, text_position_ids, indicator):
    # Recover the full sequence from the DiT layout, not from the compact bounds.
    is_text = indicator == LLM_TOKEN_INDICATOR
    assert not is_text[0, 0] and is_text[1, 0]
    text_end = int(is_text.nonzero()[:, 1].max()) + 1
    assert max(ids.numel() for ids in prompt_tokens) < text_end < indicator.shape[1]
    dense_ids = torch.zeros_like(indicator)
    dense_positions = indicator.new_zeros((*indicator.shape, 3))
    for b, ids in enumerate(prompt_tokens):
      dense_ids[b, is_text[b]] = ids
      dense_positions[b, is_text[b]] = torch.arange(len(ids))[:, None]
    torch.testing.assert_close(token_ids, dense_ids[:, :text_end])
    torch.testing.assert_close(text_position_ids, dense_positions[:, :text_end])

    dense = encode(dense_ids, dense_positions, indicator)
    features = encode(token_ids, text_position_ids, indicator)
    restored = torch.nn.functional.pad(
      features, (0, 0, 0, indicator.shape[1] - text_end)
    )
    torch.testing.assert_close(restored, dense)
    return dense

  monkeypatch.setattr(pipe, "_encode_text", dense_conditioning)
  dense = pipe(prompts, **options)
  assert len(compact) == len(dense) == len(prompts)
  for actual, expected in zip(compact, dense):
    # FP32 differences at a quantization boundary may change a channel by one level.
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=0, atol=1)
