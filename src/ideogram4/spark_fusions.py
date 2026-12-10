"""Shared opt-in activation for the Spark editor and its FP8 fusion benchmark."""

from __future__ import annotations

from collections.abc import Set
from typing import TYPE_CHECKING

import torch
from torch.utils import _triton

from ideogram4 import autoencoder, quantized_loading
from ideogram4.checkpoint_fp8 import _CheckpointFP8Linear, enable_norm_pack
from ideogram4.modeling_ideogram4_6 import Ideogram4_6TransformerBlock

if TYPE_CHECKING:
  from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline

REGIONS = ("residual", "qk", "text", "vae", "swiglu-pack", "norm-pack")


def require_spark_fusions(regions: Set[str], device: torch.device) -> None:
  if not regions:
    return
  unknown = set(regions).difference(REGIONS)
  if unknown:
    raise ValueError(f"Unknown FP8 fusion regions: {', '.join(sorted(unknown))}")
  if (
    device.type != "cuda"
    or torch.version.cuda is None
    or torch.cuda.get_device_capability(device) != (12, 1)
    or not _triton.has_triton_package()
  ):
    raise ValueError("Spark FP8 fusions require NVIDIA CUDA SM121 with Triton.")
  if "vae" in regions and autoencoder.compiled_vae_swish_backend() is None:
    raise ValueError(
      "Spark FP8 VAE fusion requires Inductor with strict_pointwise or PyTorch 2.12.0+cu130."
    )


def activate_spark_fusions(
  pipe: Ideogram4_6Pipeline, regions: Set[str]
) -> dict[str, int]:
  """Configure requested sites on a converted checkpoint FP8 pipeline, or raise."""
  if not regions:
    return {}
  require_spark_fusions(regions, pipe.device)
  model = pipe.conditional_transformer
  counts: dict[str, int] = {}
  if regions & {"residual", "qk"}:
    model.enable_denoiser_fusion(
      gated_residual="residual" in regions, qk_rotary="qk" in regions
    )
    counts.update({r: len(model.layers) for r in regions & {"residual", "qk"}})
  if "text" in regions:
    counts["text"] = quantized_loading.enable_compiled_fp8_dequant(
      pipe.text_encoder.language_model
    )
  if "vae" in regions:
    counts["vae"] = autoencoder.enable_compiled_vae_swish(pipe.autoencoder)
  if "swiglu-pack" in regions:
    for block in model.layers:
      assert isinstance(block, Ideogram4_6TransformerBlock)
      mlp = block.feed_forward
      if not isinstance(mlp.w2, _CheckpointFP8Linear):
        raise ValueError("SwiGLU packing requires an FP8 checkpoint down projection.")
      mlp.project_swiglu = mlp.w2.forward_swiglu
    counts["swiglu-pack"] = len(model.layers)
  if "norm-pack" in regions:
    counts["norm-pack"] = enable_norm_pack(model)
  inactive = sorted(region for region in regions if not counts.get(region))
  if inactive:
    raise ValueError(f"No eligible sites for FP8 fusion regions: {', '.join(inactive)}")
  return counts
