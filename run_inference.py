"""Minimal example: text-to-image and image-to-image inference with Ideogram 4.6 dev."""

from __future__ import annotations

import argparse
import os
import sys

import torch
from PIL import Image

from ideogram4 import (
  DEFAULT_HOSTED_MAGIC_PROMPT,
  DEFAULT_MAGIC_PROMPT,
  LORA_MAGIC_PROMPT,
  MAGIC_PROMPTS,
  PRESETS_4_6,
  Ideogram4_6Pipeline,
  Ideogram4_6PipelineConfig,
  MagicPrompt,
  Qwen3VlLoraMagicPrompt,
  Qwen3VlLoraServerMagicPrompt,
  aspect_ratio_from_size,
  check_sizes,
  moderate_image,
  moderate_prompt,
  resolve_lora_dir,
)
from ideogram4.low_precision import TORCHAO_MODES

DEFAULT_SAMPLER_PRESET = "V4_6_TURBO_12"


def _default_device() -> str:
  """Pick the best available device: cuda, then mps (Apple Silicon), then cpu."""
  if torch.cuda.is_available():
    return "cuda"
  if torch.backends.mps.is_available():
    return "mps"
  return "cpu"


def _print_flags(label: str, flags: list[tuple[str, float]]) -> None:
  print(f"{label}:", file=sys.stderr)
  for name, score in sorted(flags, key=lambda x: -x[1]):
    print(f"  {name}: {score:.3f}", file=sys.stderr)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--prompt",
    required=True,
    help=(
      "What to generate or how to edit the reference images: plain text, or a "
      "JSON caption (see docs/prompting.md). Plain text is expanded by the "
      "magic prompt unless you pass --no-magic-prompt."
    ),
  )
  parser.add_argument(
    "--output",
    default="output.png",
    help="Where to save the PNG (default: output.png).",
  )
  size_help = (
    "Output {} in pixels. Required for text-to-image. With --reference-image, "
    "omit both --width and --height to get an output the size of the first "
    "reference image."
  )
  parser.add_argument(
    "--height", type=int, default=None, help=size_help.format("height")
  )
  parser.add_argument("--width", type=int, default=None, help=size_help.format("width"))
  parser.add_argument(
    "--weights-repo",
    default=None,
    help=(
      "Weights source: a Hugging Face repo id or a local diffusers-layout "
      "directory (default: ideogram-ai/Ideogram-4.6-dev)."
    ),
  )
  parser.add_argument(
    "--torchao-linear",
    choices=TORCHAO_MODES,
    help=(
      "Convert only the denoiser's Linear layers (BF16 or weight-only FP8 source, not NF4). "
      "bf16 materializes FP8 weights without torchao. Other modes require torchao and "
      "compatible NVIDIA hardware: FP8 per-tensor/row, MXFP8 block-32 or NVFP4 block-16; "
      "_mlp variants target feed-forward projections. Default: use checkpoint precision."
    ),
  )
  parser.add_argument(
    "--compile-model",
    action="store_true",
    help="Compile the denoiser and VAE encoder/decoder; first use of each shape pays compilation cost.",
  )
  parser.add_argument(
    "--reference-image",
    action="append",
    default=[],
    metavar="PATH",
    help=(
      "Path to a reference image for image-conditioned generation (repeat the "
      "flag for multiple references)."
    ),
  )
  parser.add_argument(
    "--sampler-preset",
    choices=sorted(PRESETS_4_6),
    default=DEFAULT_SAMPLER_PRESET,
    help=(
      "Named sampler preset, bundling num_steps, mu, std, and alpha. Ideogram "
      f"4.6 dev ships one preset, {DEFAULT_SAMPLER_PRESET} (the default); this "
      "flag lets you select presets you add to "
      "ideogram4.sampler_configs.PRESETS_4_6."
    ),
  )
  parser.add_argument(
    "--snapback",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
      "Restore the pixels an edit did not change from the first "
      "--reference-image exactly, so they don't drift over repeated edits (ON "
      "by default; pass --no-snapback for the raw model output). Applies only "
      "when the output is the reference's size."
    ),
  )
  parser.add_argument(
    "--seed",
    type=int,
    default=0,
    help="Random seed; the same seed and settings give the same image (default: 0).",
  )
  parser.add_argument(
    "--device",
    default=_default_device(),
    help="Torch device to run on (default: cuda if available, else mps, else cpu).",
  )
  parser.add_argument(
    "--magic-prompt",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
      "Expand the plain --prompt into a structured JSON caption using a "
      "magic-prompt LLM, which gives better images than the plain prompt (ON "
      "by default; pass --no-magic-prompt to feed --prompt to the model "
      "verbatim, either as natural language or as a structured caption you "
      "already have)."
    ),
  )
  parser.add_argument(
    "--magic-prompt-model",
    choices=sorted([*MAGIC_PROMPTS, LORA_MAGIC_PROMPT]),
    default=None,
    help=(
      "Which magic-prompt configuration to use (a model + system-prompt "
      f"version). Default: {DEFAULT_MAGIC_PROMPT}. {LORA_MAGIC_PROMPT} runs "
      "on this machine, on the pipeline's own text encoder with a magic-prompt "
      "LoRA from the magic_prompt_lora/ folder of --weights-repo: it needs "
      "no API key and sends nothing out."
    ),
  )
  parser.add_argument(
    "--magic-prompt-url",
    default=None,
    metavar="URL",
    help=(
      f"Run {LORA_MAGIC_PROMPT} on a separate OpenAI-compatible server instead of "
      "the pipeline's text encoder, e.g. http://localhost:8000/v1 for a vLLM "
      "server set up as in docs/prompting.md. Much faster, and works with "
      "quantized weights. Your prompt and reference images are sent to that "
      "server."
    ),
  )
  parser.add_argument(
    "--magic-prompt-url-key",
    default=os.environ.get("MAGIC_PROMPT_URL_KEY"),
    help=(
      "Bearer token for the --magic-prompt-url server, if it requires one (or "
      "set MAGIC_PROMPT_URL_KEY). --magic-prompt-key is never sent to it."
    ),
  )
  parser.add_argument(
    "--magic-prompt-key",
    default=os.environ.get("MAGIC_PROMPT_API_KEY"),
    help=(
      "API key for the magic-prompt model (or set MAGIC_PROMPT_API_KEY). "
      "Only for the hosted configurations, which call OpenRouter (get a key "
      f"at https://openrouter.ai); {LORA_MAGIC_PROMPT} does not use it."
    ),
  )
  parser.add_argument(
    "--warn-on-caption-issues",
    action="store_true",
    help=(
      "If set, caption verifier issues are emitted as warnings instead of "
      "aborting with an error."
    ),
  )
  parser.add_argument(
    "--hive-text-key",
    default=os.environ.get("HIVE_TEXT_MODERATION_KEY"),
    help=(
      "Hive Text Moderation API key (or set HIVE_TEXT_MODERATION_KEY). "
      "Screens the prompt for sexual content / child safety / hate / violence "
      "/ self-harm / bullying / drugs before generation. We strongly discourage running this inference code "
      "without a Hive key configured: doing so disables prompt safety "
      "screening entirely. Sign up at https://thehive.ai and create a Text "
      "Moderation project for the key."
    ),
  )
  parser.add_argument(
    "--hive-visual-key",
    default=os.environ.get("HIVE_VISUAL_MODERATION_KEY"),
    help=(
      "Hive Visual Content Moderation API key (or set "
      "HIVE_VISUAL_MODERATION_KEY). Screens every reference image before "
      "generation, and the generated image, for NSFW / suggestive content / "
      "gore / animal abuse / self-harm / hate symbols. We strongly discourage running "
      "this inference code without a Hive key configured: doing so disables "
      "reference and output safety screening entirely. Sign up at https://thehive.ai and "
      "create a Visual Content Moderation project."
    ),
  )
  args = parser.parse_args()
  if (args.width is None) != (args.height is None):
    parser.error("pass both --width and --height, or neither")
  if args.width is None and not args.reference_image:
    parser.error("--width and --height are required without --reference-image")
  if args.magic_prompt_model is None:
    args.magic_prompt_model = DEFAULT_MAGIC_PROMPT
    if args.magic_prompt and args.magic_prompt_key:
      print(
        f"NOTE: a magic-prompt API key is set but the default is {DEFAULT_MAGIC_PROMPT}, "
        f"which does not use it. Pass --magic-prompt-model {DEFAULT_HOSTED_MAGIC_PROMPT} "
        "for the hosted magic prompt.",
        file=sys.stderr,
      )
  use_lora_magic_prompt = (
    args.magic_prompt and args.magic_prompt_model == LORA_MAGIC_PROMPT
  )
  if args.magic_prompt_url and not use_lora_magic_prompt:
    parser.error(f"--magic-prompt-url needs --magic-prompt-model {LORA_MAGIC_PROMPT}")

  reference_images = [Image.open(path).convert("RGB") for path in args.reference_image]

  config = Ideogram4_6PipelineConfig(
    torchao_quantization=args.torchao_linear, compile_model=args.compile_model
  )
  if args.weights_repo:
    config.weights_repo = args.weights_repo
  # Checked before the slow steps (model load, magic prompt), which would otherwise
  # run to completion before the pipeline rejects the size.
  try:
    check_sizes([reference_images], height=args.height, width=args.width, config=config)
  except ValueError as error:
    parser.error(str(error))

  if args.hive_text_key:
    flags = moderate_prompt(args.prompt, args.hive_text_key)
    if flags:
      _print_flags("Prompt rejected by Hive text moderation", flags)
      sys.exit(2)
  else:
    print(
      "WARNING: no Hive text moderation key configured -- prompt safety "
      "screening is DISABLED. We strongly discourage using this inference code "
      "without a Hive key. Set HIVE_TEXT_MODERATION_KEY or pass "
      "--hive-text-key to enable.",
      file=sys.stderr,
    )

  if args.hive_visual_key:
    for path, reference_image in zip(args.reference_image, reference_images):
      flags = moderate_image(reference_image, args.hive_visual_key)
      if flags:
        _print_flags(
          f"Reference image {path} rejected by Hive visual moderation", flags
        )
        sys.exit(2)
  elif reference_images:
    print(
      "WARNING: no Hive visual moderation key configured -- reference image "
      "safety screening is DISABLED. We strongly discourage using this "
      "inference code without a Hive key. Set HIVE_VISUAL_MODERATION_KEY or "
      "pass --hive-visual-key to enable.",
      file=sys.stderr,
    )

  def load_pipeline() -> Ideogram4_6Pipeline:
    return Ideogram4_6Pipeline.from_pretrained(
      config=config,
      device=args.device,
      dtype=torch.bfloat16,
    )

  prompt = args.prompt
  pipe = None
  if args.magic_prompt:
    magic: MagicPrompt
    if use_lora_magic_prompt and args.magic_prompt_url:
      magic = Qwen3VlLoraServerMagicPrompt(
        args.magic_prompt_url,
        resolve_lora_dir(config.weights_repo, weights=False),
        api_key=args.magic_prompt_url_key,
        seed=args.seed,
      )
    elif use_lora_magic_prompt:
      # Resolved first so a repo without the adapter fails before the slow pipeline load.
      lora_dir = resolve_lora_dir(config.weights_repo)
      pipe = load_pipeline()
      magic = Qwen3VlLoraMagicPrompt.from_pipeline(pipe, lora_dir, seed=args.seed)
    elif not args.magic_prompt_key:
      print(
        "ERROR: magic prompt is enabled but no API key was found. Set "
        "MAGIC_PROMPT_API_KEY, pass --magic-prompt-key, pick "
        f"--magic-prompt-model {LORA_MAGIC_PROMPT} (runs locally, no key), or "
        "disable expansion with --no-magic-prompt.",
        file=sys.stderr,
      )
      sys.exit(2)
    else:
      magic = MAGIC_PROMPTS[args.magic_prompt_model](api_key=args.magic_prompt_key)  # type: ignore[call-arg]
    # Image-to-image expansion reads the reference images, not the aspect ratio.
    aspect_ratio = (
      "1:1" if args.width is None else aspect_ratio_from_size(args.width, args.height)
    )
    task = "image-to-image" if reference_images else f"text-to-image, {aspect_ratio}"
    print(
      f"Magic prompt ({args.magic_prompt_model}): expanding prompt ({task})...",
      file=sys.stderr,
    )
    prompt = magic.expand(
      args.prompt, aspect_ratio=aspect_ratio, reference_images=reference_images
    )
    print(f"Expanded caption:\n{prompt}", file=sys.stderr)

  if pipe is None:
    pipe = load_pipeline()
  preset = PRESETS_4_6[args.sampler_preset]
  images = pipe(
    prompt,
    reference_images=[reference_images],
    height=args.height,
    width=args.width,
    num_steps=preset.num_steps,
    mu=preset.mu,
    std=preset.std,
    alpha=preset.alpha,
    seed=args.seed,
    raise_on_caption_issues=not args.warn_on_caption_issues,
    snapback=args.snapback,
  )

  if args.hive_visual_key:
    flags = moderate_image(images[0], args.hive_visual_key)
    if flags:
      _print_flags("Generated image rejected by Hive visual moderation", flags)
      sys.exit(2)
  else:
    print(
      "WARNING: no Hive visual moderation key configured -- output safety "
      "screening is DISABLED. We strongly discourage using this inference code "
      "without a Hive key. Set HIVE_VISUAL_MODERATION_KEY or pass "
      "--hive-visual-key to enable.",
      file=sys.stderr,
    )

  images[0].save(args.output)
  print(f"Saved {args.output}")


if __name__ == "__main__":
  main()
