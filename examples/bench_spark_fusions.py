"""Compare two sets of Spark FP8 fusions on the same warmed edit.

Use an exclusive GPU reservation and a new output directory. Each backend is
warmed outside timing. The default measures A/B then B/A; in both cases the
checkpoint, input, precision, seed, encoding and device synchronization match.
Here 'baseline' retains the editor's existing rotary/SwiGLU compile and FP8 pack.

On the pinned stable SM121 runtime, use `--fusion residual-aten --trace` to
verify one `_aten_gated_residual` launch per `fusion/residual-aten` scope
(two scopes per block, 68 for the official checkpoint). In the editor, use
`--fp8-fusion residual-aten` instead of `--fp8-fusion residual`. For a comparison
against the original six fusions, repeat `--baseline-fusion` for each region
in A and `--fusion` for each region in B. By default A uses no optional regions.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from functools import wraps
import gc
import gzip
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image, ImageOps

from ideogram4 import pipeline_ideogram4_6 as pipeline
from ideogram4.editor import EditorModels, image_url
from ideogram4.spark_fusions import REGIONS, activate_spark_fusions
from profile_spark_edit import PROMPT, ROOT, SEED


@contextmanager
def trace_regions(pipe, regions):
  """Mark actual candidate calls separately from model setup and warmup."""

  def mark(fn, name):
    @wraps(fn)
    def wrapped(*args, **kwargs):
      with torch.profiler.record_function("fusion/" + name):
        return fn(*args, **kwargs)

    return wrapped

  with ExitStack() as stack:

    def instrument(obj, attr, name):
      stack.enter_context(patch.object(obj, attr, mark(getattr(obj, attr), name)))

    for block in pipe.conditional_transformer.layers:
      if "residual-aten" in regions:
        instrument(block, "_add_gated_residual", "residual-aten")
      elif "residual" in regions:
        instrument(block, "_add_gated_residual", "residual")
      if "qk" in regions:
        instrument(block.attention, "_normalize_and_rotate", "qk")
    if "text" in regions:
      for module in pipe.text_encoder.language_model.modules():
        target = getattr(module, "_compiled_dequant", None)
        if target is not None:
          device, fn = target
          stack.enter_context(
            patch.object(module, "_compiled_dequant", (device, mark(fn, "text")))
          )
    if "vae" in regions:
      for module in pipe.autoencoder.modules():
        if hasattr(module, "swish"):
          instrument(module, "swish", "vae")
    if "swiglu-pack" in regions:
      from ideogram4 import rowwise_fp8

      pack = rowwise_fp8.pack_rows
      fused_pack = mark(pack, "swiglu-pack")

      def dispatch(*args, **kwargs):
        return (fused_pack if kwargs.get("swiglu_up") is not None else pack)(
          *args, **kwargs
        )

      stack.enter_context(patch.object(rowwise_fp8, "pack_rows", dispatch))
    if "norm-pack" in regions:
      from ideogram4 import norm_fp8_pack

      instrument(norm_fp8_pack, "maybe_pack_norm_fp8", "norm-pack")
    yield


def check_kernel_trace(path, counts):
  """Join real CUDA kernels to their host launch inside a marked candidate."""
  with gzip.open(path, "rt") as stream:
    events = json.load(stream)["traceEvents"]
  kernels = [e for e in events if e.get("cat") == "kernel" and e["ph"] == "X"]
  if not kernels:
    raise RuntimeError(f"No CUDA kernels recorded: {path}")
  launches = defaultdict(list)
  for k in kernels:
    launches[k["args"]["correlation"]].append(k)
  host = [
    e
    for e in events
    if e.get("cat") in ("cuda_runtime", "cuda_driver") and "LaunchKernel" in e["name"]
  ]
  regions = [
    e
    for e in events
    if e.get("cat") == "user_annotation" and e["name"].startswith("fusion/")
  ]
  observed = Counter()
  names = defaultdict(Counter)
  for scope in regions:
    region = scope["name"].split("/", 1)[1]
    ids = {
      e["args"]["correlation"]
      for e in host
      if e["tid"] == scope["tid"]
      and e["pid"] == scope["pid"]
      and scope["ts"] <= e["ts"] < scope["ts"] + scope["dur"]
    }
    actual = [k for corr in ids for k in launches[corr]]
    # Norm-pack retains native RMSNorm and fuses its modulation and pack.
    expected = {"norm-pack": 2, "residual": 2, "qk": 4}.get(region, 1)
    if len(actual) != expected:
      raise ValueError(
        f"{region}: expected {expected} GPU kernel(s), recorded {[k['name'] for k in actual]}"
      )
    # A launch count alone also accepts an unfused pack or an unrelated copy.
    required_kernel = {
      "swiglu-pack": "_pack_rows",
      "norm-pack": "_pack_modulated_rows",
      "residual-aten": "_aten_gated_residual",
    }.get(region)
    if required_kernel is not None and not any(
      required_kernel == k["name"] for k in actual
    ):
      raise ValueError(f"{region}: missing {required_kernel} kernel")
    observed[region] += 1
    names[region].update(k["name"] for k in actual)
  if observed.keys() != counts.keys():
    raise ValueError(f"Missing fusion scopes: {observed} vs {counts}")
  for name, n in counts.items():
    # Both frozen one-step fixtures encode once and decode a preview and final.
    expected_calls = (
      79 if name == "vae" else n * (2 if name in ("residual", "residual-aten") else 1)
    )
    if observed[name] != expected_calls:
      raise ValueError(
        f"Wrong invocation count for {name}: {observed[name]} for {n} sites"
      )
  return dict(
    kernel_count=len(kernels), verified_calls=dict(observed), kernel_names=dict(names)
  )


def measure(pipe, reference, prompt, steps):
  frames = {}
  snap = pipeline.diff_snapback

  def preview(step, total, frame):
    image_url(frame, "JPEG")
    frames[f"preview-{step}"] = frame

  def snapback(image, original):
    frames["raw"] = image
    return snap(image, original)

  with patch.object(pipeline, "diff_snapback", snapback):
    torch.cuda.synchronize()
    start = time.perf_counter()
    final = pipe(
      prompt,
      reference_images=[[reference]],
      seed=SEED,
      num_steps=steps,
      on_preview=preview,
    )[0]
    image_url(final, "PNG")
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
  frames["final"] = final
  expected = [f"preview-{i}" for i in ((1,) if steps == 1 else (3, 6, 9, 12))] + [
    "raw",
    "final",
  ]
  if list(frames) != expected or any(
    frames[k].size != reference.size for k in ("raw", "final")
  ):
    raise ValueError(f"Incomplete edit: {list(frames)}")
  return seconds, frames


def run(args):
  if os.environ.get("HF_HUB_OFFLINE") != "1":
    raise ValueError("Use HF_HUB_OFFLINE=1 and the local official weights")
  if torch.cuda.get_device_capability() != (12, 1):
    raise ValueError("This benchmark targets the Spark (SM121)")
  if args.case == "balcony":
    name, size, prompt = "balcony_puzzle_4x5.webp", (1024, 1280), PROMPT
  else:
    name, size = "jacket_campaign.webp", (512, 512)
    prompt = "Recolor the jacket cherry red. Preserve the fabric, seams and background."
  with Image.open(ROOT / "assets/demo" / name) as src:
    ref = ImageOps.fit(src.convert("RGB"), size, Image.Resampling.LANCZOS)
  config = pipeline.Ideogram4_6PipelineConfig(
    optimize_denoiser=True, unmasked_single_sample=True
  )

  def log(**fields):
    print(json.dumps(fields), flush=True)

  order = "AB" if args.probe else "ABBA" * args.repeats
  log(
    kind="contract",
    regions=args.fusion,
    baseline_regions=sorted(set(args.baseline_fusion)),
    order=order,
    case=args.case,
    size=size,
    prompt=prompt,
    seed=SEED,
    input_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),
    device=torch.cuda.get_device_name(),
    torch=str(torch.__version__),
    torch_git=torch.version.git_version,
    cuda=torch.version.cuda,
    backend=os.environ.get("IDEOGRAM_FP8_BACKEND"),
  )
  gold = {}
  samples = {v: [] for v in "AB"}

  def sample(v, steps, label):
    wall, frames = measure(pipe, ref, prompt, steps)
    hashes = {
      k: hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
      for k, im in frames.items()
    }
    log(kind=label, variant=v, steps=steps, seconds=wall, rgb=hashes)
    if steps not in gold:
      assert v == "A"
      gold[steps] = hashes
      for k, im in frames.items():
        im.save(args.output / f"baseline-{steps}-{k}.png")
    elif hashes != gold[steps]:
      for k, im in frames.items():
        im.save(args.output / f"mismatch-{v}-{steps}-{k}.png")
      raise ValueError(
        f"{v} differs from baseline at {[k for k in hashes if hashes[k] != gold[steps][k]]}"
      )
    return wall

  pipe = last = None
  traced = set()
  for v in order:
    if v != last:
      del pipe
      gc.collect()
      torch.cuda.empty_cache()
      pipe = EditorModels(config=config).select("fp8")
      counts = activate_spark_fusions(
        pipe, set(args.fusion if v == "B" else args.baseline_fusion)
      )
      log(kind="configured", variant=v, modules=counts)
      sample(v, 1, "short_warm")
      if args.trace and v not in traced:
        with torch.profiler.profile(
          activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
          ],
          record_shapes=True,
        ) as prof:
          with trace_regions(pipe, counts):
            sample(v, 1, "profile")
        trace = args.output / f"one-step-{v}.json.gz"
        prof.export_chrome_trace(str(trace))
        log(kind="kernels", variant=v, **check_kernel_trace(trace, counts))
        traced.add(v)
      last = v
      if args.probe:
        continue
      sample(v, 12, "full_warm")
    samples[v].append(sample(v, 12, "measured"))
  if args.probe:
    log(kind="one_step_gate", identical=True)
    return
  log(
    kind="summary",
    samples_s=samples,
    speedup=statistics.median(samples["A"]) / statistics.median(samples["B"]),
    identical=True,
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--fusion", choices=REGIONS, action="append", required=True)
  parser.add_argument("--baseline-fusion", choices=REGIONS, action="append", default=[])
  parser.add_argument("--case", choices=("balcony", "jacket"), default="balcony")
  parser.add_argument("--repeats", type=int, default=1, help="Number of ABBA sets")
  parser.add_argument(
    "--probe",
    action="store_true",
    help="Run only the single-step fidelity gate; no latency claim",
  )
  parser.add_argument(
    "--trace",
    action="store_true",
    help="Capture one warmed one-step trace per variant outside timing",
  )
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  if args.repeats < 1:
    parser.error("--repeats must be positive")
  args.output.mkdir(parents=True, exist_ok=False)
  with torch.inference_mode():
    run(args)


if __name__ == "__main__":
  main()
