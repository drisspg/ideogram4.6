"""Tests for the run_inference.py command-line flags."""

from __future__ import annotations

import sys

import pytest
from PIL import Image

import run_inference


def _run(monkeypatch: pytest.MonkeyPatch, *flags: str) -> None:
  monkeypatch.setattr(sys, "argv", ["run_inference.py", "--prompt", "a cat", *flags])
  run_inference.main()


def test_text_to_image_requires_width_and_height(monkeypatch, capsys):
  with pytest.raises(SystemExit):
    _run(monkeypatch)
  assert "--width and --height are required" in capsys.readouterr().err


def test_width_and_height_must_be_given_together(monkeypatch, capsys):
  with pytest.raises(SystemExit):
    _run(monkeypatch, "--reference-image", "input.png", "--width", "1024")
  assert "both --width and --height, or neither" in capsys.readouterr().err


def test_default_magic_prompt_is_the_lora_needs_no_key_and_loads_the_pipeline_once(
  monkeypatch, tmp_path
):
  events: list[tuple] = []

  class FakePipeline:
    def __call__(self, prompt, **kwargs):
      ((image,),) = kwargs["reference_images"]
      events.append(("generate", prompt, image.size))
      return [Image.new("RGB", (8, 8))]

  class FakeMagicPrompt:
    def expand(self, prompt, aspect_ratio, reference_images):
      events.append(
        ("expand", prompt, aspect_ratio, [i.size for i in reference_images])
      )
      return "EXPANDED"

  def fake_from_pretrained(**kwargs):
    events.append(("load", kwargs["config"].weights_repo))
    return FakePipeline()

  def fake_from_pipeline(pipe, lora, *, seed):
    events.append(("magic", type(pipe).__name__, lora, seed))
    return FakeMagicPrompt()

  def fake_resolve_lora_dir(path_or_repo):
    events.append(("resolve", path_or_repo))
    return f"resolved:{path_or_repo}"

  reference = tmp_path / "ref.png"
  Image.new("RGB", (480, 320)).save(reference)
  monkeypatch.delenv("MAGIC_PROMPT_API_KEY", raising=False)
  monkeypatch.setattr(
    run_inference.Ideogram4_6Pipeline, "from_pretrained", fake_from_pretrained
  )
  monkeypatch.setattr(
    run_inference.Qwen3VlLoraMagicPrompt, "from_pipeline", fake_from_pipeline
  )
  monkeypatch.setattr(run_inference, "resolve_lora_dir", fake_resolve_lora_dir)
  _run(
    monkeypatch,
    "--reference-image",
    str(reference),
    "--seed",
    "7",
    "--weights-repo",
    "some/repo",
    "--output",
    str(tmp_path / "out.png"),
  )

  assert events == [
    ("resolve", "some/repo"),
    ("load", "some/repo"),
    ("magic", "FakePipeline", "resolved:some/repo", 7),
    ("expand", "a cat", "1:1", [(480, 320)]),
    ("generate", "EXPANDED", (480, 320)),
  ]


def test_a_key_without_a_model_still_runs_the_lora_and_says_so(
  monkeypatch, tmp_path, capsys
):
  used: list[str] = []

  class FakePipeline:
    def __call__(self, prompt, **kwargs):
      return [Image.new("RGB", (8, 8))]

  class FakeMagicPrompt:
    def expand(self, prompt, aspect_ratio, reference_images):
      return "EXPANDED"

  class FakeHostedMagicPrompt(FakeMagicPrompt):
    def __init__(self, api_key):
      used.append(f"hosted:{api_key}")

  def fake_from_pipeline(pipe, lora, *, seed):
    used.append("lora")
    return FakeMagicPrompt()

  monkeypatch.setenv("MAGIC_PROMPT_API_KEY", "openrouter-key")
  monkeypatch.setattr(
    run_inference.Ideogram4_6Pipeline,
    "from_pretrained",
    lambda **kwargs: FakePipeline(),
  )
  monkeypatch.setattr(
    run_inference.Qwen3VlLoraMagicPrompt, "from_pipeline", fake_from_pipeline
  )
  monkeypatch.setattr(run_inference, "resolve_lora_dir", lambda repo: repo)
  monkeypatch.setitem(
    run_inference.MAGIC_PROMPTS, "claude-opus-v1", FakeHostedMagicPrompt
  )
  flags = ("--width", "512", "--height", "512", "--output", str(tmp_path / "out.png"))

  _run(monkeypatch, *flags)
  assert used == ["lora"]
  assert "--magic-prompt-model claude-opus-v1" in capsys.readouterr().err

  _run(monkeypatch, *flags, "--magic-prompt-model", "claude-opus-v1")
  assert used == ["lora", "hosted:openrouter-key"]
  assert "NOTE" not in capsys.readouterr().err


def test_magic_prompt_url_uses_the_server_and_skips_the_adapter_weights(
  monkeypatch, tmp_path
):
  events: list[tuple] = []

  class FakePipeline:
    def __call__(self, prompt, **kwargs):
      events.append(("generate", prompt))
      return [Image.new("RGB", (8, 8))]

  class FakeServerMagicPrompt:
    def __init__(self, base_url, lora_dir, *, api_key, seed):
      events.append(("server", base_url, lora_dir, api_key, seed))

    def expand(self, prompt, aspect_ratio, reference_images):
      return "EXPANDED"

  monkeypatch.setenv("MAGIC_PROMPT_API_KEY", "openrouter-key")
  monkeypatch.delenv("MAGIC_PROMPT_URL_KEY", raising=False)
  monkeypatch.setattr(
    run_inference.Ideogram4_6Pipeline,
    "from_pretrained",
    lambda **kwargs: events.append(("load",)) or FakePipeline(),
  )
  monkeypatch.setattr(
    run_inference, "Qwen3VlLoraServerMagicPrompt", FakeServerMagicPrompt
  )
  monkeypatch.setattr(
    run_inference,
    "resolve_lora_dir",
    lambda repo, *, weights: f"resolved:{repo}:{weights}",
  )
  flags = (
    "--width",
    "512",
    "--height",
    "512",
    "--weights-repo",
    "some/repo",
    "--magic-prompt-model",
    "qwen3-vl-lora",
    "--magic-prompt-url",
    "http://llm:8000/v1",
    "--output",
    str(tmp_path / "out.png"),
  )
  _run(monkeypatch, *flags)

  assert events == [
    ("server", "http://llm:8000/v1", "resolved:some/repo:False", None, 0),
    ("load",),
    ("generate", "EXPANDED"),
  ]
  events.clear()
  _run(monkeypatch, *flags, "--magic-prompt-url-key", "server-key")
  assert events[0][3] == "server-key"
  with pytest.raises(SystemExit):
    _run(
      monkeypatch,
      "--width",
      "512",
      "--height",
      "512",
      "--magic-prompt-url",
      "http://x",
      "--magic-prompt-model",
      "claude-opus-v1",
    )


@pytest.mark.parametrize(
  ("flags", "expected"), [((), True), (("--no-snapback",), False)]
)
def test_snapback_is_on_by_default(monkeypatch, tmp_path, flags, expected):
  seen = []

  class FakePipeline:
    def __call__(self, prompt, **kwargs):
      seen.append(kwargs["snapback"])
      return [Image.new("RGB", (8, 8))]

  monkeypatch.delenv("HIVE_TEXT_MODERATION_KEY", raising=False)
  monkeypatch.delenv("HIVE_VISUAL_MODERATION_KEY", raising=False)
  monkeypatch.setattr(
    run_inference.Ideogram4_6Pipeline,
    "from_pretrained",
    lambda **kwargs: FakePipeline(),
  )
  _run(
    monkeypatch,
    "--width",
    "512",
    "--height",
    "512",
    "--no-magic-prompt",
    "--output",
    str(tmp_path / "out.png"),
    *flags,
  )
  assert seen == [expected]


def test_bad_size_fails_before_loading_the_pipeline(monkeypatch, capsys):
  def fail_from_pretrained(**kwargs):
    raise AssertionError("the pipeline should not be loaded for a bad size")

  monkeypatch.setattr(
    run_inference.Ideogram4_6Pipeline, "from_pretrained", fail_from_pretrained
  )
  with pytest.raises(SystemExit):
    _run(monkeypatch, "--width", "1000", "--height", "1000")
  assert "multiples of 16" in capsys.readouterr().err


def test_small_reference_fails_before_loading_the_pipeline(
  monkeypatch, capsys, tmp_path
):
  def fail_from_pretrained(**kwargs):
    raise AssertionError("the pipeline should not be loaded for a bad size")

  reference = tmp_path / "small.png"
  Image.new("RGB", (100, 100)).save(reference)
  monkeypatch.setattr(
    run_inference.Ideogram4_6Pipeline, "from_pretrained", fail_from_pretrained
  )
  with pytest.raises(SystemExit):
    _run(monkeypatch, "--reference-image", str(reference))
  assert "outside the sizes the model supports" in capsys.readouterr().err
