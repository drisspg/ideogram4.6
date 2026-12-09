"""Request-local denoiser conditioning must not leak into the next edit."""

from dataclasses import replace

import torch
from PIL import Image
from transformers import AutoTokenizer

from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline
from test_pipeline_ideogram4_6 import _tiny_pipeline


def test_prepared_conditioning_matches_eager_across_requests(monkeypatch):
  def tokenizer(text, **kwargs):
    ids = [7, 4] if "blue" in text else [3, 1, 8, 2]
    return {"input_ids": torch.tensor([ids])}

  monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
  pipe = _tiny_pipeline()

  def edit(pipe, prompts, references):
    previews = []
    outputs = pipe(
      prompts,
      reference_images=references,
      width=64,
      height=64,
      seed=2026,
      num_steps=3,
      snapback=False,
      preview_interval=1,
      on_preview=lambda step, total, frame: previews.append(frame.tobytes()),
    )
    return previews, [image.tobytes() for image in outputs]

  cases = [
    (["blue", "red"], [[Image.new("RGB", (128, 64), "blue")], []]),
    (["red"], [[Image.new("RGB", (64, 64), "red")]]),
  ]
  expected = [edit(pipe, *case) for case in cases]
  optimized = Ideogram4_6Pipeline(
    pipe.conditional_transformer,
    pipe.text_encoder,
    pipe.text_tokenizer,
    pipe.autoencoder,
    replace(pipe.config, optimize_denoiser=True),
    pipe.device,
    pipe.dtype,
  )
  projections = []
  with pipe.conditional_transformer.llm_cond_proj.register_forward_hook(
    lambda *_: projections.append(1)
  ):
    assert [edit(optimized, *case) for case in cases] == expected
  assert len(projections) == len(cases)
