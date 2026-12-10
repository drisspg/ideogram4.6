"""Synchronized whole-edit timing and a separate, instrumented one-step profile.

Run only inside an exclusive GPU reservation. CUDA totals are sums of kernel
activity, not critical-path time; nested named ranges overlap and must not be
added. The profiled one-step schedule is not the 12-step schedule.
"""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image, ImageOps
from ideogram4.editor import EditorModels, image_url
from ideogram4.pipeline_ideogram4_6 import Ideogram4_6PipelineConfig

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "Add a potted lemon tree in a terracotta planter on the balcony. Keep the building, railings and view unchanged."
SEED = 843203


def emit(**data):
  print(json.dumps(data), flush=True)


def edit(pipe, ref, steps):
  previews = []

  def preview(step, total, frame):
    image_url(frame, "JPEG")
    previews.append(step)

  image = pipe(
    PROMPT, reference_images=[[ref]], seed=SEED, num_steps=steps, on_preview=preview
  )[0]
  image_url(image, "PNG")
  assert image.size == ref.size
  assert len(previews) == (4 if steps == 12 else 1)
  return image


def timed_edit(pipe, ref, steps, save=None):
  torch.cuda.synchronize()
  start = time.perf_counter()
  image = edit(pipe, ref, steps)
  torch.cuda.synchronize()
  seconds = time.perf_counter() - start
  if save is not None:
    image.save(save)
  return seconds, hashlib.sha256(image.tobytes()).hexdigest()


def install_markers(pipe):
  handles = []
  contexts = {}
  shapes = []
  model = pipe.conditional_transformer
  families = (
    "attention.qkv",
    "attention.o",
    "feed_forward.w1",
    "feed_forward.w2",
    "feed_forward.w3",
  )
  for index, block in enumerate(model.layers):
    for family in families:
      module = block.get_submodule(family)
      name = "projection/" + family

      def before(module, args, name=name, index=index, family=family):
        if index == 0 and family == "attention.qkv":
          shapes.append(list(args[0].shape))
        ctx = torch.profiler.record_function(name)
        contexts.setdefault(id(module), []).append(ctx)
        ctx.__enter__()

      def after(module, args, result):
        contexts[id(module)].pop().__exit__(None, None, None)

      handles.extend(
        (module.register_forward_pre_hook(before), module.register_forward_hook(after))
      )
  return handles, shapes


def run(args):
  from ideogram4 import pipeline_ideogram4_6 as pipeline
  from ideogram4 import modeling_ideogram4_6 as model_module

  ref_path = ROOT / "assets/demo/balcony_puzzle_4x5.webp"
  with Image.open(ref_path) as src:
    ref = ImageOps.fit(src.convert("RGB"), (1024, 1280), Image.Resampling.LANCZOS)
  config = Ideogram4_6PipelineConfig(
    unmasked_single_sample=args.unmasked, optimize_denoiser=args.optimize
  )
  emit(
    kind="environment",
    git=subprocess.check_output(
      ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip(),
    torch=str(torch.__version__),
    cuda=torch.version.cuda,
    gpu=torch.cuda.get_device_name(),
    capability=torch.cuda.get_device_capability(),
    precision=args.precision,
    config={
      "unmasked_single_sample": args.unmasked,
      "optimize_denoiser": args.optimize,
    },
    input_size=list(ref.size),
    input_rgb_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),
    prompt=PROMPT,
    seed=SEED,
    quack_env=os.environ.get("IDEOGRAM_FP8_BACKEND"),
  )
  models = EditorModels(default=args.precision, config=config)
  start = time.perf_counter()
  pipe = models.select(args.precision)
  torch.cuda.synchronize()
  emit(kind="load", wall_s=time.perf_counter() - start)
  warm_s, warm_hash = timed_edit(pipe, ref, 12)
  emit(kind="full_warm", wall_s=warm_s, image_sha256=warm_hash)
  for i in range(args.rounds):
    seconds, digest = timed_edit(pipe, ref, 12, args.output / f"full-{i}.png")
    emit(kind="full_12_step", round=i, wall_s=seconds, image_sha256=digest)
  short_s, _ = timed_edit(pipe, ref, 1)
  emit(kind="short_warm", wall_s=short_s)

  handles, shapes = install_markers(pipe)
  originals = {
    name: getattr(type(pipe), name)
    for name in ("_build_inputs", "_encode_text", "_decode")
  }

  def phase(name):
    original = originals[name]

    def wrapped(self, *args, **kwargs):
      label = name
      if name == "_decode":
        label = "preview_decode" if kwargs.get("max_side") else "final_decode"
      with torch.profiler.record_function("phase/" + label):
        return original(self, *args, **kwargs)

    return wrapped

  sdpa = model_module.F.scaled_dot_product_attention

  def wrapped_sdpa(*a, **kw):
    with torch.profiler.record_function("op/sdpa"):
      return sdpa(*a, **kw)

  denoiser = pipe.conditional_transformer
  stack = []

  def denoise_before(module, args):
    ctx = torch.profiler.record_function("phase/denoiser")
    stack.append(ctx)
    ctx.__enter__()

  def denoise_after(module, args, result):
    stack.pop().__exit__(None, None, None)

  handles.extend(
    (
      denoiser.register_forward_pre_hook(denoise_before),
      denoiser.register_forward_hook(denoise_after),
    )
  )
  encoder_stack = []

  def encoder_before(module, args):
    ctx = torch.profiler.record_function("phase/vae_encode")
    encoder_stack.append(ctx)
    ctx.__enter__()

  def encoder_after(module, args, result):
    encoder_stack.pop().__exit__(None, None, None)

  handles.extend(
    (
      pipe.autoencoder.encoder.register_forward_pre_hook(encoder_before),
      pipe.autoencoder.encoder.register_forward_hook(encoder_after),
    )
  )
  try:
    with (
      patch.object(type(pipe), "_build_inputs", phase("_build_inputs")),
      patch.object(type(pipe), "_encode_text", phase("_encode_text")),
      patch.object(type(pipe), "_decode", phase("_decode")),
      patch.object(model_module.F, "scaled_dot_product_attention", wrapped_sdpa),
    ):
      torch.cuda.synchronize()
      start = time.perf_counter()
      with torch.profiler.profile(
        activities=[
          torch.profiler.ProfilerActivity.CPU,
          torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=True,
      ) as prof:
        image = edit(pipe, ref, 1)
        torch.cuda.synchronize()
      profile_s = time.perf_counter() - start
  finally:
    for handle in handles:
      handle.remove()
  trace = args.output / "one-step.json.gz"
  prof.export_chrome_trace(str(trace))
  emit(
    kind="profile",
    wall_s=profile_s,
    trace=str(trace),
    shape=shapes,
    image_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
  )
  if len(shapes) != 1 or len(shapes[0]) != 3:
    raise RuntimeError(f"Unexpected qkv shape: {shapes}")
  m = shapes[0][0] * shapes[0][1]
  d, h = denoiser.config.emb_dim, denoiser.config.intermediate_size
  dims = {
    "attention.qkv": (d, 3 * d),
    "attention.o": (d, d),
    "feed_forward.w1": (d, h),
    "feed_forward.w2": (h, d),
    "feed_forward.w3": (d, h),
  }
  for family, (k, n) in dims.items():
    calls = len(denoiser.layers)
    emit(
      kind="projection_work",
      family=family,
      M=m,
      N=n,
      K=k,
      calls=calls,
      dense_logical_flops=2 * m * k * n * calls,
    )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--precision", choices=("fp8", "nvfp4"), default="fp8")
  parser.add_argument("--rounds", type=int, default=2)
  parser.add_argument("--unmasked", action="store_true")
  parser.add_argument("--optimize", action="store_true")
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  if args.rounds < 1:
    parser.error("--rounds must be positive")
  args.output.mkdir(parents=True, exist_ok=False)
  with torch.inference_mode():
    run(args)


if __name__ == "__main__":
  main()
