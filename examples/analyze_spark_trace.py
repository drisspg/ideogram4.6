"""Summarize the Spark one-step Chrome traces offline (stdlib only).

Attribute GPU kernels to CPU launches, not coincident GPU timestamps. Phase
and kernel detail are separate views; only the exclusive breakdown is additive.
"""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from math import prod
from pathlib import Path
from typing import Any

# Kineto Chrome events have heterogeneous args, including lists and objects.
Event = dict[str, Any]
TRANSFER_CATEGORIES = ("gpu_memcpy", "gpu_memset")
PHASES = {
  "phase/_build_inputs": "build inputs",
  "phase/_encode_text": "text",
  "phase/denoiser": "denoiser",
  "phase/vae_encode": "VAE encode",
  "phase/preview_decode": "VAE preview",
  "phase/final_decode": "VAE final",
}
SDPA = "aten::scaled_dot_product_attention"


def point(event: Event) -> tuple[int, int, float]:
  return event["pid"], event["tid"], event["ts"]


def contains(parent: Event, child: Event) -> bool:
  return (
    point(parent)[:2] == point(child)[:2]
    and parent["ts"] <= child["ts"]
    # Chrome trace timestamps and durations are rounded independently.
    and child["ts"] + child["dur"] <= parent["ts"] + parent["dur"] + 0.002
  )


def enclosing(scopes: list[Event], event: Event, prefix: str) -> Event | None:
  return min(
    (
      scope
      for scope in scopes
      if scope["name"].startswith(prefix) and contains(scope, event)
    ),
    key=lambda scope: scope["dur"],
    default=None,
  )


def projection_stage(kernel: str, owner: str) -> str:
  if "flex_gemm_epilogue" in kernel or "gemm_block_scaled" in kernel:
    return "GEMM"
  if kernel in {"_pack_rows", "_pack_blocks"}:
    return "pack"
  if kernel == "_rescale_nvfp4":
    return "rescale"
  if owner == "aten::aminmax":
    return "aminmax"
  return "other"


def attention_work(sdpa: Event) -> tuple[str, int]:
  args = sdpa["args"]
  (batch, heads, q_len, q_dim), (_, _, k_len, _), (_, _, _, v_dim) = args["Input Dims"][
    :3
  ]
  causal = args["Concrete Inputs"][5] == "True"
  if causal and q_len != k_len:
    raise ValueError("Only square causal SDPA is modeled")
  pairs = q_len * (q_len + 1) // 2 if causal else q_len * k_len
  return (
    f"{heads}x{q_len}x{k_len} d={q_dim} causal={causal}",
    2 * batch * heads * pairs * (q_dim + v_dim),
  )


def matrix_work(owner: Event) -> int:
  args = owner["args"]
  inputs = args["Input Dims"]
  match owner["name"]:
    case "aten::mm" | "aten::_scaled_mm" | "aten::addmm":
      (m, k), (_, n) = inputs[1:3] if owner["name"] == "aten::addmm" else inputs[:2]
      return 2 * m * n * k
    case "aten::cudnn_convolution":
      (batch, _, height, width), (n, c, kh, kw) = inputs[:2]
      concrete = args["Concrete Inputs"]
      padding, stride, dilation = (json.loads(value) for value in concrete[2:5])
      out = [
        (size + 2 * pad - dil * (window - 1) - 1) // step + 1
        for size, pad, dil, window, step in zip(
          (height, width), padding, dilation, (kh, kw), stride, strict=True
        )
      ]
      return 2 * batch * n * c * kh * kw * prod(out)
  raise ValueError(f"Unmodeled matrix work: {owner['name']}")


def report(path: Path, log: Path, top: int) -> None:
  with gzip.open(path, "rt") as source:
    events: list[Event] = json.load(source)["traceEvents"]
  with log.open() as source:
    projections = {
      row["family"]: row
      for line in source
      if line.startswith('{"kind": "projection_work"')
      for row in [json.loads(line)]
    }
  categories: dict[str, list[Event]] = defaultdict(list)
  for event in events:
    if event["ph"] == "X":
      categories[event["cat"]].append(event)
  cpu = categories["cpu_op"] + categories["user_annotation"]
  external = {event["args"]["External id"]: event for event in cpu}
  if len(external) != len(cpu):
    raise ValueError("Duplicate CPU external IDs")
  scopes = [
    event
    for event in cpu
    if event["name"].startswith(("phase/", "projection/")) or event["name"] == SDPA
  ]
  launches: dict[int, list[Event]] = defaultdict(list)
  for event in categories["cuda_runtime"] + categories["cuda_driver"]:
    launches[event["args"]["correlation"]].append(event)
  flows = {
    (event["id"], event["ph"], point(event))
    for event in events
    if event.get("cat") == "ac2g"
  }

  sections: dict[str, Counter] = defaultdict(Counter)
  counts: Counter = Counter()
  work: dict[str, dict[str, int]] = defaultdict(dict)
  for kernel in categories["kernel"]:
    args = kernel["args"]
    name = kernel["name"]
    owner = external.get(args.get("External id"))
    duration_ms = kernel["dur"] / 1000
    link = "external id"
    if owner is None:
      correlation = args["correlation"]
      hosts = [
        event
        for event in launches[correlation]
        if (correlation, "s", point(event)) in flows
      ]
      if len(hosts) == 1 and (correlation, "f", point(kernel)) in flows:
        owner = external.get(hosts[0]["args"].get("External id"), hosts[0])
        link = "launch flow"
      else:
        link = "unlinked"
    sections["Join"][link] += duration_ms
    counts["Join", link] += 1
    phase = "outside named phases"
    bucket = "other"
    if owner is not None:
      phase_scope = enclosing(scopes, owner, "phase/")
      if phase_scope:
        phase = PHASES[phase_scope["name"]]
      projection = enclosing(scopes, owner, "projection/")
      sdpa = enclosing(scopes, owner, SDPA)
      if projection:
        family = projection["name"].split("/", 1)[1]
        stage = projection_stage(name, owner["name"])
        bucket = f"{family}: {stage}"
        if stage == "GEMM":
          work[f"{phase} / {bucket}"][str(projection["args"]["External id"])] = (
            projections[family]["dense_logical_flops"] // projections[family]["calls"]
          )
      elif sdpa:
        shape, flops = attention_work(sdpa)
        bucket = f"SDPA {shape}"
        work[f"{phase} / {bucket}"][str(sdpa["args"]["External id"])] = flops
      elif name in {"_pack_rows", "_pack_blocks"}:
        bucket = "pack outside projection"
      elif phase == "denoiser" and owner["name"] == "aten::aminmax":
        bucket = "aminmax outside projection"
      elif phase == "text" and owner["name"] in {
        "aten::mm",
        "aten::_scaled_mm",
        "aten::addmm",
      }:
        bucket = owner["name"]
        work[f"{phase} / {bucket}"][str(owner["args"]["External id"])] = matrix_work(
          owner
        )
      elif owner["name"] == "aten::cudnn_convolution":
        if "ToNhwcKernel" in name or "ToNchwKernel" in name:
          bucket = "cuDNN layout conversion"
        else:
          bucket = "cuDNN convolution compute"
          work[f"{phase} / {bucket}"][str(owner["args"]["External id"])] = matrix_work(
            owner
          )
    for section, key in (
      ("Phase", phase),
      ("Exclusive breakdown", f"{phase} / {bucket}"),
      (f"Top kernel owners: {phase}", owner["name"] if owner else link),
    ):
      sections[section][key] += duration_ms
      counts[section, key] += 1

  print(f"\n{path}")
  for category in ("kernel", *TRANSFER_CATEGORIES, "gpu_user_annotation"):
    rows = categories[category]
    print(
      f"{category}: {len(rows):,} events, {sum(row['dur'] for row in rows) / 1000:,.3f} ms"
    )
  for section, group in sections.items():
    if section.startswith("Top kernel owners:") and top == 0:
      continue
    print(section)
    for key, ms in group.most_common(
      top if section.startswith("Top kernel owners:") else None
    ):
      modeled = work.get(key) if section == "Exclusive breakdown" else None
      rate = (
        f"  {len(modeled):3} ops  {sum(modeled.values()) / ms / 1e9:8.2f} TFLOP/s"
        if modeled
        else ""
      )
      print(f"  {ms:9.3f} ms  {counts[section, key]:5} kernels  {key}{rate}")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("trace", type=Path)
  parser.add_argument(
    "log",
    type=Path,
    help="corresponding profile_edit.py log (projection shapes and FLOPs)",
  )
  parser.add_argument(
    "--top", type=int, default=0, help="show this many CPU kernel owners per phase"
  )
  args = parser.parse_args()
  report(args.trace, args.log, args.top)


if __name__ == "__main__":
  main()
