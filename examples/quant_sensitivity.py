"""Rank native projection errors on official BF16 edit trajectories (NVIDIA SM121).

  HF_HUB_OFFLINE=1 .venv/bin/python examples/quant_sensitivity.py

All 170 teacher projections are captured early, mid, and late on three fixed
procedural edits. Replay samples real output, reference, and text tokens, but
uses the entire activation to calculate each NVFP4 tensor scale. Scores are
local reconstruction errors, not image-quality predictions. The generated
mixed recipe must pass an independent image holdout before use.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch import nn

from ideogram4.constants import (
  INPUT_IMAGE_LATENT_INDICATOR,
  LLM_TOKEN_INDICATOR,
  OUTPUT_IMAGE_INDICATOR,
)
from ideogram4.editor import CHECKPOINTS, EditorModels
from ideogram4.low_precision import (
  _BLOCK_PROJECTIONS,
  _NativeActivation,
  _NativeBlockLinear,
  _NativePack,
  _native_packer,
  _nvfp4_scale,
  require_native_support,
)
from ideogram4.native_quant import quantize_nvfp4
from ideogram4.pipeline_ideogram4_6 import (
  Ideogram4_6Pipeline,
  Ideogram4_6PipelineConfig,
)

LAYERS = 34
STEPS = 12
CAPTURE_STEPS = (1, 6, 12)
HADAMARD_BLOCK = 16
HADAMARD_SEED = 460
TOKEN_ROLES = {
  "output_image": (OUTPUT_IMAGE_INDICATOR, 32),
  "reference_image": (INPUT_IMAGE_LATENT_INDICATOR, 16),
  "text": (LLM_TOKEN_INDICATOR, 16),
}
MODES = ("nvfp4", "mxfp8", "nvfp4_h16", "bf16_h16")
FITTED_MODE = "nvfp4_fitted"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / ".gitignored/sensitivity"


@dataclass(frozen=True)
class Case:
  name: str
  prompt: str
  size: tuple[int, int]
  seed: int

  def image(self) -> Image.Image:
    image = Image.new("RGB", self.size)
    draw = ImageDraw.Draw(image)
    width, height = self.size
    match self.name:
      case "cube-color":
        draw.rectangle((0, 0, width, 268), fill="#ecdcc4")
        draw.rectangle((0, 268, width, height), fill="#c4a786")
        draw.ellipse((166, 250, 402, 304), fill="#9d8065")
        draw.polygon([(149, 134), (253, 87), (342, 140), (238, 184)], fill="#eb6051")
        draw.polygon([(149, 134), (238, 184), (238, 296), (149, 244)], fill="#bb3027")
        draw.polygon([(238, 184), (342, 140), (342, 248), (238, 296)], fill="#8c241f")
      case "scene-removal":
        draw.rectangle((0, 0, width, 290), fill="#94bfe3")
        for left, top, color in [
          (0, 200, "#ca9c80"),
          (92, 135, "#f3d4ad"),
          (248, 174, "#c18878"),
        ]:
          draw.rectangle((left, top, left + 132, 378), fill=color, outline="#925e58")
          for x in range(left + 16, left + 110, 26):
            for y in range(top + 17, 342, 39):
              draw.rectangle((x, y, x + 13, y + 22), fill="#546b82")
        draw.rectangle((0, 378, width, height), fill="#73797e")
        draw.line((0, 408, width, 408), fill="#e5ba89", width=4)
        draw.rounded_rectangle((118, 386, 290, 438), radius=10, fill="#f4c735")
        draw.polygon([(146, 390), (171, 365), (238, 365), (261, 390)], fill="#d99f18")
        for x in (144, 242):
          draw.ellipse((x, 419, x + 26, 445), fill="#26272b")
      case "sign-text":
        draw.rectangle((0, 0, width, height), fill="#263f43")
        draw.rounded_rectangle(
          (25, 29, width - 25, height - 29), radius=32, fill="#deb871"
        )
        draw.rounded_rectangle(
          (53, 60, width - 53, height - 60), radius=28, fill="#fbebc7"
        )
        draw.text(
          (width // 2, height // 2), "CLOSED", anchor="mm", fill="#263f43", font_size=74
        )
      case _:
        raise ValueError(f"Unknown calibration case {self.name}")
    return image


CASES = (
  Case(
    "cube-color",
    "Change the red cube to blue while keeping its shading and the background.",
    (512, 384),
    46011,
  ),
  Case(
    "scene-removal",
    "Remove the yellow car and fill in the street behind it. Keep the buildings unchanged.",
    (384, 512),
    46012,
  ),
  Case(
    "sign-text",
    'Replace the word "CLOSED" with "OPEN". Keep the color, type size, and frame.',
    (576, 384),
    46013,
  ),
)


@dataclass(frozen=True)
class Sample:
  x: torch.Tensor
  rotated_x: torch.Tensor
  gold: torch.Tensor
  scale: torch.Tensor
  rotated_scale: torch.Tensor


@dataclass(frozen=True)
class Sampling:
  flow_time: float
  full_rows: int
  sampled_rows: dict[str, int]
  row_indices: list[int]


@dataclass(frozen=True)
class Capture:
  case: Case
  layout: dict[int, Sampling]
  samples: dict[str, dict[int, Sample]]


def sample_rows(
  indicator: torch.Tensor, seed: int
) -> tuple[torch.Tensor, dict[str, int]]:
  indicator = indicator.cpu().flatten()
  generator = torch.Generator().manual_seed(seed)
  rows = {}
  for name, (role, limit) in TOKEN_ROLES.items():
    positions = (indicator == role).nonzero().flatten()
    if not positions.numel():
      raise RuntimeError(f"Calibration edit is missing {name} tokens")
    picked = positions[torch.randperm(positions.numel(), generator=generator)[:limit]]
    rows[name] = picked.sort().values
  return torch.cat(list(rows.values())), {name: r.numel() for name, r in rows.items()}


def hadamard(device: torch.device) -> torch.Tensor:
  h = torch.ones((1, 1))
  for _ in range(HADAMARD_BLOCK.bit_length() - 1):
    h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
  rng = torch.Generator().manual_seed(HADAMARD_SEED)
  signs = 2 * torch.randint(2, (HADAMARD_BLOCK, 1), generator=rng) - 1
  return (signs * h / math.sqrt(HADAMARD_BLOCK)).to(device=device, dtype=torch.bfloat16)


def rotate(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
  # The same orthogonal right transform on X and W cancels in X @ W.T.
  return (x.reshape(-1, HADAMARD_BLOCK) @ h).view_as(x)


def capture_case(
  pipe: Ideogram4_6Pipeline, layers: dict[str, nn.Linear], case: Case, h: torch.Tensor
) -> Capture:
  capture = Capture(case, {}, {name: {} for name in layers})
  step = 0
  rows = None

  def start_step(_module: nn.Module, _args: tuple, kwargs: dict) -> None:
    nonlocal step, rows
    step += 1
    rows = None
    if step in CAPTURE_STEPS:
      indicator = kwargs["indicator"]
      indices, counts = sample_rows(indicator, case.seed + step)
      rows = indices.to(indicator.device)
      capture.layout[step] = Sampling(
        kwargs["t"].item(), indicator.numel(), counts, indices.tolist()
      )

  def hook_for(name: str):
    def hook(
      _module: nn.Module, args: tuple[torch.Tensor, ...], gold: torch.Tensor
    ) -> None:
      if rows is None:
        return
      x, gold = args[0].flatten(0, -2), gold.flatten(0, -2)
      if x.dtype != torch.bfloat16 or gold.dtype != torch.bfloat16:
        raise RuntimeError(f"{name}: expected BF16 activation and output")
      if x.size(0) != gold.size(0) or x.size(0) != capture.layout[step].full_rows:
        raise RuntimeError(
          f"{name}: projection row count differs from teacher token count"
        )
      if step in capture.samples[name]:
        raise RuntimeError(f"{name} ran twice during step {step}")
      rotated = rotate(x, h)
      capture.samples[name][step] = Sample(
        x.index_select(0, rows),
        rotated.index_select(0, rows),
        gold.index_select(0, rows),
        _nvfp4_scale(x),
        _nvfp4_scale(rotated),
      )

    return hook

  with ExitStack() as hooks:
    handle = pipe.conditional_transformer.register_forward_pre_hook(
      start_step, with_kwargs=True
    )
    hooks.callback(handle.remove)
    for name, layer in layers.items():
      hooks.callback(layer.register_forward_hook(hook_for(name)).remove)
    pipe(
      case.prompt,
      reference_images=[[case.image()]],
      seed=case.seed,
      num_steps=STEPS,
      snapback=False,
    )
  if step != STEPS or any(
    set(samples) != set(CAPTURE_STEPS) for samples in capture.samples.values()
  ):
    raise RuntimeError(f"Incomplete BF16 projection capture for {case.name}")
  return capture


def pack_sample(x: torch.Tensor, scale: torch.Tensor) -> _NativeActivation:
  data, scales = quantize_nvfp4(x, scale)
  return _NativeActivation(x, (data, scales, scale))


def fitted_packer() -> _NativePack:
  try:
    from ideogram4.native_quant import quantize_nvfp4_weight
  except ImportError as exc:
    raise ValueError(
      "--fit-weight requires experimental quantize_nvfp4_weight support"
    ) from exc

  def pack(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    scale = _nvfp4_scale(x)
    data, scales = quantize_nvfp4_weight(x, scale)
    return data, scales, scale

  return pack


def relative_mse(
  y: torch.Tensor, gold: torch.Tensor, counts: dict[str, int], parts: int
) -> torch.Tensor:
  """Independently normalize token roles and output parts (Q, K, V for QKV)."""
  y, gold = (t.float().unflatten(-1, (parts, -1)) for t in (y, gold))
  err2, gold2 = (y - gold).square(), gold.square()
  return torch.stack(
    [
      err.sum((0, 2)) / ref.sum((0, 2))
      for err, ref in zip(
        err2.split(list(counts.values())),
        gold2.split(list(counts.values())),
        strict=True,
      )
    ]
  )


def score_projection(
  name: str,
  layer: nn.Linear,
  h: torch.Tensor,
  captures: list[Capture],
  packers: dict[str, _NativePack],
) -> dict[str, Any]:
  nvfp4 = _NativeBlockLinear(layer, packers["nvfp4"])
  mxfp8 = _NativeBlockLinear(layer, packers["mxfp8"])
  rotated = nn.Linear(layer.in_features, layer.out_features, bias=False, device="meta")
  rotated.weight = nn.Parameter(rotate(layer.weight, h), requires_grad=False)
  nvfp4_h16 = _NativeBlockLinear(rotated, packers["nvfp4"])
  fitted = (
    _NativeBlockLinear(layer, packers[FITTED_MODE]) if FITTED_MODE in packers else None
  )
  modes = (*MODES, FITTED_MODE) if fitted is not None else MODES
  parts = ("q", "k", "v") if name.endswith("attention.qkv") else ("projection",)
  coordinates = [
    (c, step, c.samples[name][step]) for c in captures for step in CAPTURE_STEPS
  ]
  # Batch the BF16 rotation control so it reads the dense weight only once.
  bf16_h16 = F.linear(
    torch.cat([s.rotated_x for _, _, s in coordinates]), rotated.weight
  )
  bf16_h16 = bf16_h16.split([s.x.size(0) for _, _, s in coordinates])
  measurements = []
  for (capture, step, s), bf16_out in zip(coordinates, bf16_h16, strict=True):
    packed = pack_sample(s.x, s.scale)
    outputs = [
      nvfp4(packed),
      mxfp8(s.x),
      nvfp4_h16(pack_sample(s.rotated_x, s.rotated_scale)),
      bf16_out,
    ]
    if fitted is not None:
      outputs.append(fitted(packed))
    counts = capture.layout[step].sampled_rows
    measurements.append(
      torch.stack([relative_mse(y, s.gold, counts, len(parts)) for y in outputs])
    )
  values = torch.stack(measurements).cpu()
  if not values.isfinite().all():
    raise RuntimeError(f"Non-finite relative MSE for {name}")
  by_case: dict[str, dict[str, Any]] = {c.case.name: {} for c in captures}
  for (capture, step, _), metrics in zip(coordinates, values.tolist(), strict=True):
    by_case[capture.case.name][str(step)] = {
      mode: {
        role: dict(zip(parts, mse, strict=True))
        for role, mse in zip(TOKEN_ROLES, role_mses, strict=True)
      }
      for mode, role_mses in zip(modes, metrics, strict=True)
    }
  # Equal weight per sampled step, token role and output part, then per case.
  per_case = values.view(
    len(captures), len(CAPTURE_STEPS), len(modes), len(TOKEN_ROLES), len(parts)
  )
  per_case = per_case.double().mean(dim=(1, 3, 4))
  gains = (per_case[:, 0] - per_case[:, 1]).tolist()
  return {
    "projection": name,
    "weight_shape": list(layer.weight.shape),
    "cases": by_case,
    "balanced_nrmse": dict(zip(modes, per_case.mean(0).sqrt().tolist(), strict=True)),
    "mxfp8_mse_gain_by_case": dict(zip(by_case, gains, strict=True)),
    "mxfp8_min_case_mse_gain": min(gains),
  }


def select_recipe(records: list[dict[str, Any]], upgrade_count: int) -> dict[str, Any]:
  records.sort(key=lambda r: (-r["mxfp8_min_case_mse_gain"], r["projection"]))
  chosen = [r for r in records if r["mxfp8_min_case_mse_gain"] > 0][:upgrade_count]
  return {
    "schema_version": 1,
    "default_precision": "nvfp4",
    "overrides": {r["projection"]: "mxfp8" for r in chosen},
    "selector": "top_min_case_relative_mse_gain",
    "requested_upgrade_count": upgrade_count,
    "upgrade_weight_fraction": sum(math.prod(r["weight_shape"]) for r in chosen)
    / sum(math.prod(r["weight_shape"]) for r in records),
  }


def write_json(path: Path, data: dict[str, Any]) -> None:
  staged = path.with_suffix(".json.tmp")
  staged.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
  staged.replace(path)


@torch.inference_mode()
def run(
  weights: str | None, out_dir: Path, upgrade_count: int, fit_weight: bool
) -> None:
  for mode in ("nvfp4", "mxfp8"):
    require_native_support(mode)
  packers = {mode: _native_packer(mode) for mode in ("nvfp4", "mxfp8")}
  if fit_weight:
    packers[FITTED_MODE] = fitted_packer()
  start = time.monotonic()
  pipe = EditorModels(
    default="bf16",
    weights=weights,
    config=Ideogram4_6PipelineConfig(unmasked_single_sample=True),
  ).select("bf16")
  model = pipe.conditional_transformer
  if len(model.layers) != LAYERS:
    raise RuntimeError(
      f"Expected {LAYERS} BF16 checkpoint blocks, got {len(model.layers)}"
    )
  layers = {}
  for i in range(LAYERS):
    for projection in _BLOCK_PROJECTIONS:
      name = f"layers.{i}.{projection}"
      layer = model.get_submodule(name)
      if (
        type(layer) is not nn.Linear
        or layer.weight.dtype != torch.bfloat16
        or layer.bias is not None
      ):
        raise RuntimeError(f"{name} is not a dense bias-free BF16 projection")
      layers[name] = layer
  print(
    f"Loaded {len(layers)} BF16 teacher projections ({time.monotonic() - start:.1f}s)",
    flush=True,
  )
  h = hadamard(model.device)
  captures = []
  for case in CASES:
    captures.append(capture_case(pipe, layers, case, h))
    torch.cuda.synchronize()
    print(
      f"Captured {case.name}: steps {CAPTURE_STEPS} ({time.monotonic() - start:.1f}s)",
      flush=True,
    )
  records = []
  for i, (name, layer) in enumerate(layers.items(), 1):
    records.append(score_projection(name, layer, h, captures, packers))
    if i % 25 == 0 or i == len(layers):
      print(
        f"Scored {i}/{len(layers)} projections ({time.monotonic() - start:.1f}s)",
        flush=True,
      )
  recipe = select_recipe(records, upgrade_count)
  out_dir.mkdir(parents=True, exist_ok=True)
  write_json(
    out_dir / "scores.json",
    {
      "schema_version": 1,
      "teacher": {
        "repo": CHECKPOINTS["bf16"].repo,
        "revision": CHECKPOINTS["bf16"].revision,
      },
      "device": torch.cuda.get_device_name(model.device),
      "torch": torch.__version__,
      "num_projections": len(records),
      "modes": (*MODES, FITTED_MODE) if fit_weight else MODES,
      "num_teacher_steps": STEPS,
      "captured_steps": CAPTURE_STEPS,
      "hadamard": {"block": HADAMARD_BLOCK, "sign_seed": HADAMARD_SEED},
      "measurement": "sum((candidate - BF16 output)^2) / sum(BF16 output^2) per token role and output part. "
      "Every case, sampled step, role and QKV component receives equal weight in aggregate. "
      "Rank by minimum per-case reduction in relative MSE from NVFP4 to MXFP8. "
      "NVFP4 variants use amax of all activation rows, not only sampled rows.",
      "cases": [
        {
          **asdict(c.case),
          "captures": {step: asdict(layout) for step, layout in c.layout.items()},
        }
        for c in captures
      ],
      "ranked_projections": records,
    },
  )
  write_json(out_dir / "recipe.json", recipe)
  print(json.dumps(recipe), flush=True)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--weights", help="Local official BF16 snapshot (default: HF cache)"
  )
  parser.add_argument(
    "--out-dir",
    type=Path,
    default=DEFAULT_OUT,
    help="Output directory (default: %(default)s)",
  )
  parser.add_argument(
    "--upgrade-count",
    type=int,
    default=8,
    help="Maximum number of MXFP8 overrides (default: %(default)s)",
  )
  parser.add_argument(
    "--fit-weight",
    action="store_true",
    help="Also score experimental NVFP4 weight scale fitting",
  )
  args = parser.parse_args()
  if not 1 <= args.upgrade_count <= LAYERS * len(_BLOCK_PROJECTIONS):
    parser.error("--upgrade-count must be within the number of projections")
  run(args.weights, args.out_dir, args.upgrade_count, args.fit_weight)


if __name__ == "__main__":
  main()
