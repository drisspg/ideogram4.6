"""Generate with Ideogram 4.6 dev and a LoRA trained by train_lora.sh.

# image-to-image: the output is the size of the input image
python infer_lora.py --lora my-lora/ema --prompt "<your instruction>" --input in.png --output out.png
# text-to-image
python infer_lora.py --lora my-lora/ema --prompt "<your caption>" --width 1024 --height 1024 --output out.png
"""

from __future__ import annotations

import argparse

import torch
from diffusers import Ideogram46Pipeline
from PIL import Image


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("--model", default="ideogram-ai/Ideogram-4.6-dev")
  parser.add_argument(
    "--lora",
    required=True,
    help="the trainer's output dir (raw weights), its ema/ subdir (the EMA), or a checkpoint-N dir",
  )
  parser.add_argument(
    "--prompt", required=True, help="use the same style of caption as in training"
  )
  parser.add_argument(
    "--input", default=None, help="the input image, for image-to-image"
  )
  parser.add_argument(
    "--width", type=int, default=None, help="required for text-to-image"
  )
  parser.add_argument(
    "--height", type=int, default=None, help="required for text-to-image"
  )
  parser.add_argument("--output", required=True)
  parser.add_argument("--num-steps", type=int, default=48, help="sampling steps")
  parser.add_argument(
    "--guidance-scale",
    type=float,
    default=3.0,
    help="above 1 adds a pass with no caption and no input image (needs a LoRA trained with "
    "--caption_dropout_prob); 1 is the model's usual single pass",
  )
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()
  if args.input is None and (args.width is None or args.height is None):
    parser.error("text-to-image needs --width and --height")

  pipe = Ideogram46Pipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(
    "cuda"
  )
  pipe.load_lora_weights(args.lora)
  reference_images = None
  if args.input is not None:
    reference_images = [[Image.open(args.input).convert("RGB")]]
  image = pipe(
    args.prompt,
    reference_images=reference_images,
    width=args.width,
    height=args.height,
    num_inference_steps=args.num_steps,
    guidance_scale=args.guidance_scale,
    # Snapback copies back input pixels an edit left unchanged; a whole-image restyle wants the raw output.
    snapback=False,
    generator=torch.Generator("cuda").manual_seed(args.seed),
  ).images[0]
  image.save(args.output)
  print(f"wrote {args.output}")


if __name__ == "__main__":
  main()
