"""Use the denoiser's published row-scaled FP8 weights directly in CUDA W8A8 GEMMs."""

from __future__ import annotations

from functools import cache
from importlib import metadata
from importlib.util import find_spec
import json
import math
import os
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from ideogram4.modeling_ideogram4_6 import (
  Ideogram4_6RMSNorm,
  Ideogram4_6TransformerBlock,
)
from ideogram4.quantized_loading import FP8_E4M3_MAX, FP8_WEIGHT_DTYPE, Fp8Linear


class PackedFP8Rows(NamedTuple):
  """Trusted rowwise FP8 activations and FP32 scales, with the unpadded leading shape."""

  activation: torch.Tensor
  scale: torch.Tensor
  row_shape: torch.Size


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


# One CTA holds one row: cover the 12288-wide MLP but not the 53248-wide
# conditioning projection.
_MAX_FUSED_PACK_FEATURES = 16384


def pack_rows(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  if (
    rows.shape[1] <= _MAX_FUSED_PACK_FEATURES
    and rows.dtype == torch.bfloat16
    and rows.is_contiguous()
    and not rows.is_neg()
    and not rows.requires_grad
    and _supports_fused_pack(rows.device)
  ):
    from ideogram4.rowwise_fp8 import pack_rows as pack_rows_fused

    return pack_rows_fused(rows)
  return pack_rows_eager(rows)


FLEX_TORCH_REVISION = "bb6a67499572a6101c53a0e26cb0f0df45793794"
QUACK_REVISION = "8bfb6922996e72e2898f575b96d7fb19f46fb8d9"
QUACK_SHAPES = {(4608, 12288), (12288, 4608), (4608, 13824), (4608, 4608)}
QUACK_ROWS = (4096, 24576)


def requested_fp8_backend() -> str:
  backend = os.environ.get("IDEOGRAM_FP8_BACKEND")
  if backend is not None:
    if backend not in {"auto", "torch", "flex", "quack"}:
      raise ValueError("IDEOGRAM_FP8_BACKEND must be auto, torch, flex or quack")
    return backend
  legacy = os.environ.get("IDEOGRAM_QUACK_FP8")
  if legacy is None:
    return "auto"
  if legacy not in {"0", "1"}:
    raise ValueError("IDEOGRAM_QUACK_FP8 must be 0 or 1")
  return "quack" if legacy == "1" else "torch"


@cache
def _has_flex_build() -> bool:
  # The scale expression must see the FP32 accumulator, not the eager FP8 mm result.
  return (
    torch.version.git_version == FLEX_TORCH_REVISION
    and find_spec("cutlass") is not None
    and find_spec("tvm_ffi") is not None
    and find_spec("torch._higher_order_ops.flex_gemm") is not None
  )


@cache
def flex_backend():
  from torch._higher_order_ops.flex_gemm import flex_gemm  # type: ignore[import-not-found]

  def scaled(a, b, sa, sb):
    if not torch.compiler.is_compiling():
      raise RuntimeError("FP8 FlexGEMM must run compiled to scale before rounding")
    return flex_gemm(
      torch.mm,
      (a, b),
      lambda acc: (acc * sa * sb).to(torch.bfloat16),
      kernel_options={"backend": "QUACK"},
    )

  return torch.compile(scaled, fullgraph=True, dynamic=True)


def resolve_fp8_backend(device: torch.device) -> str:
  selected = requested_fp8_backend()
  if (
    selected == "torch"
    or device.type != "cuda"
    or torch.version.cuda is None
    or torch.cuda.get_device_capability(device) != (12, 1)
  ):
    return "torch"
  if selected == "quack":
    quack_backend(device)
    return "quack"
  if _has_flex_build():
    return "flex"
  if selected == "flex":
    raise RuntimeError(
      "Spark FlexGEMM requires the verified PyTorch 2.17.0.dev20261209 nightly, CuTeDSL and TVM FFI"
    )
  return "torch"


def supports_quack(device: torch.device, k: int, n: int) -> bool:
  return (
    (k, n) in QUACK_SHAPES
    and device.type == "cuda"
    and torch.version.cuda is not None
    and torch.cuda.get_device_capability(device) == (12, 1)
  )


@cache
def quack_backend(device: torch.device):
  try:
    distribution = metadata.distribution("quack-kernels")
    direct_url = json.loads(distribution.read_text("direct_url.json") or "{}")
    if (
      direct_url.get("url", "").removesuffix(".git")
      != "https://github.com/Dao-AILab/quack"
      or direct_url.get("vcs_info", {}).get("commit_id") != QUACK_REVISION
    ):
      raise ValueError("installed quack-kernels is not the pinned Git revision")
    from quack.epilogue.library import scaled_mm
    from quack.gemm_config import default_config

    return scaled_mm, default_config(device)
  except (ImportError, metadata.PackageNotFoundError, ValueError, OSError) as exc:
    raise RuntimeError(
      "The direct FP8 backend requires the pinned QuACK installation; "
      "install the project with the quack extra (Python 3.11+ and CUDA 13)."
    ) from exc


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
    self.backend = (
      resolve_fp8_backend(device) if supports_quack(device, k, n) else "torch"
    )
    self.register_buffer("weight", layer.weight)
    self.register_buffer("weight_scale", layer.weight_scale)
    self.register_buffer("bias", layer.bias)
    self.train(layer.training)

  def forward(self, x: torch.Tensor | PackedFP8Rows) -> torch.Tensor:
    if isinstance(x, PackedFP8Rows):
      return self.forward_packed(x.activation, x.scale, x.row_shape)
    if x.dtype != self.compute_dtype or x.device != self.weight.device:
      raise ValueError(f"expected a BF16 activation on {self.weight.device}")
    if x.shape[-1] != self.in_features:
      raise ValueError(f"expected {self.in_features} input features, got {x.shape[-1]}")
    rows = x.reshape(-1, self.in_features)
    if rows.size(0) == 0:
      return x.new_empty((*x.shape[:-1], self.out_features))
    activation, scale = pack_rows(rows)
    return self.forward_packed(activation, scale, x.shape[:-1])

  def forward_swiglu(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor | None:
    """Project fused SwiGLU rows, or return None so the caller can fall back."""
    device = self.weight.device
    if (
      not 0 < self.in_features <= _MAX_FUSED_PACK_FEATURES
      or gate.ndim == 0
      or gate.size(-1) != self.in_features
      or gate.shape != up.shape
      or gate.dtype != self.compute_dtype
      or up.dtype != self.compute_dtype
      or gate.device != device
      or up.device != device
      or gate.requires_grad
      or up.requires_grad
      or not gate.is_contiguous()
      or not up.is_contiguous()
      or gate.is_neg()
      or up.is_neg()
      or not _supports_fused_pack(device)
    ):
      return None
    from ideogram4.rowwise_fp8 import pack_rows as pack_rows_fused

    k = self.in_features
    activation, scale = pack_rows_fused(gate.view(-1, k), swiglu_up=up.view(-1, k))
    return self.forward_packed(activation, scale, gate.shape[:-1])

  def forward_packed(
    self, activation: torch.Tensor, scale: torch.Tensor, row_shape: torch.Size
  ) -> torch.Tensor:
    """Project trusted row-packer outputs with the unpadded leading shape."""
    m = math.prod(row_shape)
    output_shape = (*row_shape, self.out_features)
    if m == 0:
      return activation.new_empty(output_shape, dtype=self.compute_dtype)
    backend = self.backend if QUACK_ROWS[0] <= m <= QUACK_ROWS[1] else "torch"
    if backend == "flex":
      result = flex_backend()(
        activation, self.weight.t(), scale, self.weight_scale[None, :]
      )[:m]
    elif backend == "quack":
      scaled_mm, config = quack_backend(activation.device)
      result = scaled_mm(
        activation,
        self.weight.t(),
        sa=scale.view(-1),
        sb=self.weight_scale,
        out_dtype=self.compute_dtype,
        tuned=False,
        config=config,
      )["D"][:m]
    else:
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
  requested_fp8_backend()  # Validate configuration even for an empty checkpoint.
  replacements = [
    (name, _CheckpointFP8Linear(layer, name))
    for name, layer in model.named_modules()
    if isinstance(layer, Fp8Linear)
  ]
  for name, replacement in replacements:
    model.set_submodule(name, replacement)
  return len(replacements)


def enable_norm_pack(model: nn.Module) -> int:
  """Opt in after checkpoint conversion; return the number of configured sites.

  Select QKV and the shared w1/w3 input independently, only for checkpoint
  rowwise FP8 projections. Ineligible inputs still use eager norm and modulation.
  """
  from ideogram4 import norm_fp8_pack

  def pack(
    x: torch.Tensor, weight: torch.Tensor, modulation: torch.Tensor, eps: float
  ) -> PackedFP8Rows | None:
    rows = norm_fp8_pack.maybe_pack_norm_fp8(x, weight, modulation, eps)
    if rows is None:
      return None
    return PackedFP8Rows(*rows, x.shape[:-1])

  sites = 0
  for block in model.modules():
    if not isinstance(block, Ideogram4_6TransformerBlock):
      continue
    attention = (
      type(block.attention_norm1) is Ideogram4_6RMSNorm
      and type(block.attention.qkv) is _CheckpointFP8Linear
    )
    mlp = block.feed_forward
    shared_up = (
      type(block.ffn_norm1) is Ideogram4_6RMSNorm
      and type(mlp.w1) is _CheckpointFP8Linear
      and type(mlp.w3) is _CheckpointFP8Linear
      and mlp.prepare_up_input is None
    )
    block.pack_attention_input = pack if attention else None
    block.pack_mlp_input = pack if shared_up else None
    sites += attention + shared_up
  return sites
