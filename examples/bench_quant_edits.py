"""Run one held-out edit profile per process against saved BF16 gold.

CPU input check: python examples/bench_quant_edits.py --preflight --assets-dir DIR
Gold: python examples/bench_quant_edits.py --mode bf16 --output GOLD --assets-dir DIR
Compare: python examples/bench_quant_edits.py --mode nvfp4 --gold-dir GOLD --output RUN --assets-dir DIR

DIR supplies Northan_lights_by_mizuno.webp and grace_hopper.jpg; other inputs
are repository demo assets. The manifest pins resized RGB pixels, not file bytes.
Experimental mixed and fitting modes use private projection helpers and are not
service profiles. Separate-process timings are not paired AB/BA measurements.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/benchmarks/edit-cases.json"
PROJECTIONS = (
  "attention.qkv",
  "attention.o",
  "feed_forward.w1",
  "feed_forward.w2",
  "feed_forward.w3",
)
MODES = ("bf16", "fp8", "nvfp4", "mxfp8", "mixed", "weight-fit", "fit-both")


def digest(image: Image.Image) -> str:
  return hashlib.sha256(image.tobytes()).hexdigest()


def inputs(manifest: dict, assets: Path) -> dict[str, Image.Image]:
  images = {}
  for case in manifest["cases"]:
    source = Path(case["source"])
    source = ROOT / source if source.parts[0] == "assets" else assets / source
    with Image.open(source) as image:
      image.seek(0)
      image = ImageOps.fit(
        image.convert("RGB"), tuple(case["size"]), Image.Resampling.LANCZOS
      )
    actual = digest(image)
    if actual != case["source_rgb_sha256"]:
      raise ValueError(
        f"{case['name']}: source RGB hash {actual} does not match frozen manifest"
      )
    images[case["name"]] = image
  return images


def install_experimental(pipe, mode: str, recipe: dict) -> None:
  import torch
  from ideogram4.low_precision import (
    _NativeBlockLinear,
    _native_packer,
    _nvfp4_scale,
    require_native_support,
  )
  from ideogram4.native_quant import (
    quantize_nvfp4_activation_fit,
    quantize_nvfp4_weight,
  )

  require_native_support("nvfp4")
  if mode == "mixed":
    require_native_support("mxfp8")
  base = _native_packer("nvfp4")
  mx = _native_packer("mxfp8") if mode == "mixed" else None

  def fitted(fn):
    def pack(x):
      scale = _nvfp4_scale(x)
      data, blocks = fn(x, scale)
      return data, blocks, scale

    return pack

  weight_pack = fitted(quantize_nvfp4_weight)
  activation_pack = fitted(quantize_nvfp4_activation_fit)
  model = pipe.conditional_transformer
  if len(model.layers) != 34:
    raise ValueError("Expected 34 transformer layers")
  overrides = recipe["overrides"]
  targets = {f"layers.{i}.{name}" for i in range(34) for name in PROJECTIONS}
  if (
    recipe["default_precision"] != "nvfp4"
    or set(overrides) - targets
    or set(overrides.values()) - {"bf16", "mxfp8"}
  ):
    raise ValueError("Invalid frozen mixed recipe")
  for name in sorted(targets):
    dense = model.get_submodule(name)
    if (
      type(dense) is not torch.nn.Linear
      or dense.weight.dtype != torch.bfloat16
      or dense.bias is not None
    ):
      raise ValueError(f"Unexpected projection: {name}")
    upgrade = overrides.get(name) if mode == "mixed" else None
    if upgrade == "bf16":
      continue
    pack = (
      mx
      if upgrade == "mxfp8"
      else weight_pack
      if mode in ("weight-fit", "fit-both")
      else base
    )
    layer = _NativeBlockLinear(dense, pack)
    layer._pack = (
      activation_pack if mode == "fit-both" else mx if upgrade == "mxfp8" else base
    )
    model.set_submodule(name, layer)
  for block in model.layers:
    mlp = block.feed_forward
    share = (
      isinstance(mlp.w1, _NativeBlockLinear)
      and isinstance(mlp.w3, _NativeBlockLinear)
      and mlp.w1.qdata.dtype == mlp.w3.qdata.dtype
    )
    mlp.prepare_up_input = mlp.w1.pack_input if share else None


def edit(pipe, case: dict, ref: Image.Image, steps: int):
  import torch
  from ideogram4 import pipeline_ideogram4_6 as pipeline
  from ideogram4.editor import image_url
  from ideogram4.snapback import diff_snapback

  raw, previews = [], []

  def capture(image, source):
    raw.append(image)
    return diff_snapback(image, source)

  def preview(step, total, frame):
    previews.append(step)
    image_url(frame, "JPEG")

  with patch.object(pipeline, "diff_snapback", capture):
    torch.cuda.synchronize()
    start = time.perf_counter()
    delivered = pipe(
      case["prompt"],
      reference_images=[[ref]],
      seed=case["seed"],
      num_steps=steps,
      on_preview=preview,
    )[0]
    image_url(delivered, "PNG")
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
  if len(raw) != 1 or raw[0].size != ref.size or delivered.size != ref.size:
    raise ValueError("Unexpected snapback output")
  if steps == 12 and len(previews) != 4:
    raise ValueError(f"Expected 4 previews, got {len(previews)}")
  return raw[0], delivered, seconds


def errors(image: Image.Image, gold: Image.Image) -> dict[str, float]:
  delta = np.asarray(image, dtype=np.float32) - np.asarray(gold, dtype=np.float32)
  return {
    "mae": float(np.abs(delta).mean()),
    "rmse": float(np.sqrt(np.square(delta).mean())),
  }


def run(args, manifest: dict, refs: dict[str, Image.Image]) -> None:
  import torch
  from ideogram4.editor import CHECKPOINTS, EditorModels
  from ideogram4.pipeline_ideogram4_6 import Ideogram4_6PipelineConfig

  checkpoint = CHECKPOINTS["bf16"].revision
  if args.mode != "bf16":
    if args.gold_dir is None:
      raise ValueError("--gold-dir is required for comparisons")
    saved = json.loads((args.gold_dir / "manifest.json").read_text())
    if (
      saved.get("mode") != "bf16"
      or saved["cases"] != manifest["cases"]
      or saved["steps"] != manifest["steps"]
      or saved["checkpoint"] != checkpoint
    ):
      raise ValueError("BF16 gold inputs, steps or checkpoint do not match")
  args.output.mkdir(parents=True, exist_ok=False)
  metadata = dict(
    manifest,
    mode=args.mode,
    checkpoint=checkpoint,
    model_checkpoint=CHECKPOINTS["fp8" if args.mode == "fp8" else "bf16"].revision,
    torch=str(torch.__version__),
    device=torch.cuda.get_device_name(),
    timing="synchronized wall seconds: 12 steps, four preview JPEG data URLs, snapback and final PNG data URL; excludes setup and disk I/O",
  )
  (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
  models = EditorModels(
    default="bf16",
    config=Ideogram4_6PipelineConfig(
      unmasked_single_sample=True, optimize_denoiser=True
    ),
  )
  profile = args.mode if args.mode in ("bf16", "fp8", "nvfp4", "mxfp8") else "bf16"
  with torch.inference_mode():
    pipe = models.select(profile)
    if args.mode in ("mixed", "weight-fit", "fit-both"):
      install_experimental(pipe, args.mode, manifest["mixed_recipe"])
    for case in manifest["cases"]:
      name = case["name"]
      gold = {}
      if args.mode != "bf16":
        for kind in ("raw", "delivered"):
          with Image.open(args.gold_dir / f"{name}-bf16-0-{kind}.png") as im:
            gold[kind] = im.convert("RGB")
            if gold[kind].size != refs[name].size:
              raise ValueError(f"Invalid gold image size: {name} {kind}")
      edit(pipe, case, refs[name], 1)
      for n in range(1 if args.mode == "bf16" else 2):
        raw, delivered, seconds = edit(pipe, case, refs[name], manifest["steps"])
        row = {"case": name, "mode": args.mode, "round": n, "seconds": seconds}
        for kind, image in (("raw", raw), ("delivered", delivered)):
          image.save(args.output / f"{name}-{args.mode}-{n}-{kind}.png")
          row[kind + "_sha256"] = digest(image)
          if gold:
            row[kind] = errors(image, gold[kind])
        with (args.output / "rows.jsonl").open("a") as output:
          print(json.dumps(row), file=output)
        print(json.dumps(row), flush=True)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--assets-dir", type=Path, required=True)
  parser.add_argument(
    "--preflight", action="store_true", help="validate frozen source pixels on CPU"
  )
  parser.add_argument("--mode", choices=MODES)
  parser.add_argument("--gold-dir", type=Path)
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  if not args.preflight and (args.mode is None or args.output is None):
    parser.error("--mode and --output are required unless --preflight is set")
  manifest = json.loads(MANIFEST.read_text())
  refs = inputs(manifest, args.assets_dir)
  print(json.dumps({"cases": len(refs), "source_hashes_valid": True}), flush=True)
  if not args.preflight:
    run(args, manifest, refs)


if __name__ == "__main__":
  main()
