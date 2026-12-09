"""Use the denoiser's published row-scaled FP8 weights directly in CUDA W8A8 GEMMs."""

from __future__ import annotations

from functools import cache
from importlib.util import find_spec

import torch
import torch.nn.functional as F
from torch import nn

from ideogram4.quantized_loading import FP8_E4M3_MAX, FP8_WEIGHT_DTYPE, Fp8Linear


def pack_rows_eager(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  m = rows.size(0)
  if m % 16:
    rows = F.pad(rows, (0, 0, 0, -m % 16))
  low, high = rows.aminmax(dim=1, keepdim=True)
  scale = torch.maximum(-low, high).float().div_(FP8_E4M3_MAX)
  # A zero row (including padding) must quantize to zero, not 0/0.
  scale.clamp_min_(torch.finfo(torch.float32).tiny)
  return (rows / scale).to(
    FP8_WEIGHT_DTYPE, memory_format=torch.contiguous_format
  ), scale


@cache
def _supports_fused_pack(device: torch.device) -> bool:
  return (
    device.type == "cuda"
    and torch.version.cuda is not None
    and torch.cuda.get_device_capability(device) == (12, 1)
    and find_spec("triton") is not None
  )


def pack_rows(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  # One CTA holds one row: cover the 12288-wide MLP but not the 53248-wide
  # conditioning projection.
  if (
    rows.shape[1] <= 16384
    and rows.dtype == torch.bfloat16
    and rows.is_contiguous()
    and not rows.requires_grad
    and _supports_fused_pack(rows.device)
  ):
    from ideogram4.rowwise_fp8 import pack_rows as pack_rows_fused

    return pack_rows_fused(rows)
  return pack_rows_eager(rows)


class _CheckpointFP8Linear(nn.Module):
  weight: torch.Tensor
  weight_scale: torch.Tensor
  bias: torch.Tensor | None
  compute_dtype = torch.bfloat16

  def __init__(self, layer: Fp8Linear, name: str) -> None:
    super().__init__()
    n, k = layer.out_features, layer.in_features
    device = layer.weight.device
    if (
      layer.weight.dtype != FP8_WEIGHT_DTYPE
      or layer.weight.shape != (n, k)
      or not layer.weight.is_contiguous()
      or layer.weight_scale.shape != (n,)
      or layer.weight_scale.dtype != torch.float32
      or not layer.weight_scale.is_contiguous()
      or layer.weight_scale.device != device
    ):
      raise ValueError(
        f"{name}: expected checkpoint E4M3 weight ({n}, {k}) and one FP32 scale per output row"
      )
    if k % 16 or n % 16:
      raise ValueError(f"{name}: FP8 GEMM needs K and N divisible by 16, got {k}, {n}")
    if layer.compute_dtype != self.compute_dtype or (
      layer.bias is not None
      and (layer.bias.dtype != self.compute_dtype or layer.bias.device != device)
    ):
      raise ValueError(
        f"{name}: checkpoint FP8 compute requires BF16 activations and bias"
      )
    if (
      device.type != "cuda"
      or torch.version.cuda is None
      or torch.cuda.get_device_capability(device) < (9, 0)
    ):
      raise ValueError(
        f"{name}: row-wise FP8 requires NVIDIA CUDA SM 9.0+; got {device}"
      )
    self.in_features = k
    self.out_features = n
    self.register_buffer("weight", layer.weight)
    self.register_buffer("weight_scale", layer.weight_scale)
    self.register_buffer("bias", layer.bias)
    self.train(layer.training)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    if x.dtype != self.compute_dtype or x.device != self.weight.device:
      raise ValueError(f"expected a BF16 activation on {self.weight.device}")
    if x.shape[-1] != self.in_features:
      raise ValueError(f"expected {self.in_features} input features, got {x.shape[-1]}")
    rows = x.reshape(-1, self.in_features)
    m = rows.size(0)
    output_shape = (*x.shape[:-1], self.out_features)
    if m == 0:
      return x.new_empty(output_shape)
    activation, scale = pack_rows(rows)
    result = torch._scaled_mm(
      activation,
      self.weight.t(),
      scale_a=scale,
      scale_b=self.weight_scale[None, :],
      out_dtype=self.compute_dtype,
      use_fast_accum=True,
    )[:m]
    if self.bias is not None:
      result = result + self.bias
    return result.reshape(output_shape)


def enable_checkpoint_fp8_compute(model: nn.Module) -> int:
  """Enable W8A8 on the loaded denoiser's Fp8Linear children; return their count.

  Ordinary linears are untouched. Reject unsupported checkpoint layouts and
  devices before replacing any layer, rather than silently running BF16 GEMMs.
  """
  replacements = [
    (name, _CheckpointFP8Linear(layer, name))
    for name, layer in model.named_modules()
    if isinstance(layer, Fp8Linear)
  ]
  for name, replacement in replacements:
    model.set_submodule(name, replacement)
  return len(replacements)
