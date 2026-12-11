"""Optional inference engines for the denoiser, not the shared magic-prompt encoder.

Materialize weight-only FP8 one Linear at a time so conversion doesn't require
an additional dense copy of the entire transformer on the device.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import NamedTuple

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from torch import nn

from ideogram4.cuda_support import BLOCK_SCALED_CAPABILITY, has_capability
from ideogram4.modeling_ideogram4_6 import (
  Ideogram4_6Transformer,
  Ideogram4_6TransformerBlock,
)
from ideogram4.quantized_loading import Fp8Linear

TORCHAO_MODES = (
  "bf16",
  "fp8",
  "fp8_row",
  "fp8_row_mlp",
  "mxfp8",
  "mxfp8_floor",
  "mxfp8_even",
  "mxfp8_ceil",
  "mxfp8_mlp",
  "mxfp8_mlp_padded",
  "nvfp4",
  "nvfp4_mlp",
  "nvfp4_mlp_up",
  "nvfp4_mlp_down",
)


def _nvfp4_scale(x: torch.Tensor) -> torch.Tensor:
  low, high = x.aminmax()
  # One global scale spans the product of the E4M3 and E2M1 maxima.
  scale = torch.maximum(-low, high).float() / (448 * 6)
  # Keep 1 / (tensor_scale * block_scale) finite even for an all-zero tensor.
  return scale.clamp_min_(
    torch.finfo(torch.float32).tiny / torch.finfo(torch.float8_e4m3fn).tiny
  )


class _NVFP4Linear(nn.Linear):
  def forward(self, x: torch.Tensor) -> torch.Tensor:
    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor

    # torchao 0.17's implicit activation cast does not bound its tensor scale.
    activation = NVFP4Tensor.to_nvfp4(
      x.reshape(-1, self.in_features).contiguous(),
      per_tensor_scale=_nvfp4_scale(x),
      is_swizzled_scales=True,
    )
    if self.bias is None:
      result = torch.mm(activation, self.weight.t())
    else:
      result = torch.addmm(self.bias, activation, self.weight.t())
    return result.reshape(*x.shape[:-1], self.out_features)


def _linear_quantizer(engine: str) -> Callable[[nn.Module], nn.Module]:
  if engine == "nvfp4":
    from torchao.prototype.mx_formats.nvfp4_tensor import (
      NVFP4Tensor,
      QuantizeTensorToNVFP4Kwargs,
    )

    # The fused activation cast needs a separately built MSLK extension.
    act_kwargs = QuantizeTensorToNVFP4Kwargs(
      use_dynamic_per_tensor_scale=True,
      use_triton_kernel=False,
      is_swizzled_scales=True,
    )

    def quantize_nvfp4(layer: nn.Module) -> nn.Module:
      assert isinstance(layer, nn.Linear)
      result = _NVFP4Linear(
        layer.in_features, layer.out_features, bias=False, device="meta"
      )
      weight = NVFP4Tensor.to_nvfp4(
        layer.weight,
        per_tensor_scale=_nvfp4_scale(layer.weight),
        is_swizzled_scales=True,
        act_quant_kwargs=act_kwargs,
      )
      result.weight = nn.Parameter(weight, requires_grad=False)
      result.bias = layer.bias
      return result

    return quantize_nvfp4
  if engine.startswith("mxfp8"):
    from torchao.prototype.mx_formats import MXDynamicActivationMXWeightConfig
    from torchao.prototype.mx_formats.config import ScaleCalculationMode
    from torchao.quantization import quantize_

    rounding = engine.removeprefix("mxfp8").lstrip("_") or "rceil"
    config = MXDynamicActivationMXWeightConfig(
      scaling_mode=ScaleCalculationMode(rounding)
    )

    def quantize_mxfp8(layer: nn.Module) -> nn.Module:
      quantize_(layer, config=config)
      return layer

    return quantize_mxfp8

  from torchao.float8.inference import Float8MMConfig
  from torchao.quantization import PerRow, PerTensor
  from torchao.quantization.quantize_.common.kernel_preference import KernelPreference
  from torchao.quantization.quantize_.workflows import (
    Float8Tensor,
    QuantizeTensorToFloat8Kwargs,
  )
  from torchao.quantization.utils import recommended_inductor_config_setter

  rowwise = engine == "fp8_row"
  recommended_inductor_config_setter()
  # torchao 0.17's module config only bounds the activation amax. Use the
  # tensor API to keep the reciprocal finite for zero weights as well.
  granularity = PerRow() if rowwise else PerTensor()
  lb = torch.finfo(torch.float32).tiny * torch.finfo(torch.float8_e4m3fn).max
  act_kwargs = QuantizeTensorToFloat8Kwargs(
    granularity=granularity, hp_value_lb=lb, kernel_preference=KernelPreference.TORCH
  )

  def quantize_float8(layer: nn.Module) -> nn.Module:
    assert isinstance(layer, nn.Linear)
    weight = Float8Tensor.from_hp(
      layer.weight,
      granularity=granularity,
      hp_value_lb=lb,
      kernel_preference=KernelPreference.TORCH,
      act_quant_kwargs=act_kwargs,
      mm_config=Float8MMConfig(use_fast_accum=True),
    )
    layer.weight = nn.Parameter(weight, requires_grad=False)
    return layer

  return quantize_float8


def _eligible(
  linear: nn.Linear | Fp8Linear, name: str, engine: str, scope: str
) -> bool:
  if scope:
    if ".feed_forward." not in name:
      return False
    if scope == "_mlp_up" and not name.endswith((".w1", ".w3")):
      return False
    if scope == "_mlp_down" and not name.endswith(".w2"):
      return False
  if "embed" in name:
    return False
  n, k = linear.out_features, linear.in_features
  block = 32 if engine.startswith("mxfp8") else 16
  return k % block == 0 and n % 16 == 0 and n > 64 and max(n, k) > 1024


def _materialize(layer: Fp8Linear) -> nn.Linear:
  dtype = layer.compute_dtype
  dense = nn.Linear(
    layer.in_features,
    layer.out_features,
    bias=layer.bias is not None,
    device="meta",
    dtype=dtype,
  )
  dense.weight = nn.Parameter(
    layer.weight.to(dtype).mul_(layer.weight_scale.to(dtype)[:, None]),
    requires_grad=False,
  )
  if layer.bias is not None:
    dense.bias = nn.Parameter(layer.bias.to(dtype), requires_grad=False)
  return dense


class AdaptiveOutputPaddedLinear(nn.Module):
  """Use the 4.0 Spark padded GEMM shape for short sequences only."""

  def __init__(self, linear: nn.Linear, padded_out: int, token_threshold: int = 6144):
    super().__init__()
    self.linear = linear
    self.token_threshold = token_threshold
    self.padded = nn.Linear(
      linear.in_features,
      padded_out,
      bias=linear.bias is not None,
      device="meta",
      dtype=linear.weight.dtype,
    )
    padding = padded_out - linear.out_features
    self.padded.weight = nn.Parameter(
      F.pad(linear.weight, (0, 0, 0, padding)), requires_grad=False
    )
    if linear.bias is not None:
      self.padded.bias = nn.Parameter(
        F.pad(linear.bias, (0, padding)), requires_grad=False
      )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    if x.shape[-2] <= self.token_threshold:
      return self.padded(x)[..., : self.linear.out_features]
    return self.linear(x)


class _PackedNF4Projection(nn.Module):
  packed: torch.Tensor
  absmax: torch.Tensor
  code: torch.Tensor

  def __init__(self, layer: bnb.nn.Linear4bit) -> None:
    super().__init__()
    state = layer.weight.quant_state
    if (
      state is None
      or state.quant_type != "nf4"
      or state.blocksize != 64
      or state.nested
      or state.dtype not in (torch.float32, torch.bfloat16)
      or layer.compute_dtype != torch.bfloat16
      or layer.weight.device.type != "cuda"
      or torch.version.cuda is None
      or layer.in_features % 64
    ):
      raise ValueError(
        "Fused NF4 requires CUDA BF16 compute and non-nested NF4 weights in blocks of 64."
      )
    from ideogram4.nf4_gemm import nf4_linear

    self._linear = nf4_linear
    self.register_buffer("packed", layer.weight.data)
    self.register_buffer("absmax", state.absmax)
    self.register_buffer("code", state.code)
    self.bias = layer.bias

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self._linear(
      x,
      self.packed,
      self.absmax,
      self.code,
      self.bias,
    )


_BLOCK_PROJECTIONS = (
  "attention.qkv",
  "attention.o",
  "feed_forward.w1",
  "feed_forward.w2",
  "feed_forward.w3",
)

_NativeOperand = tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
_NativePack = Callable[[torch.Tensor], _NativeOperand]


class _NativeActivation(NamedTuple):
  source: torch.Tensor
  packed: _NativeOperand | None


def _native_packer(mode: str) -> _NativePack:
  if mode not in ("nvfp4", "mxfp8"):
    raise ValueError(f"Unknown native block format: {mode}")
  try:
    from ideogram4.native_quant import quantize_mxfp8, quantize_nvfp4
  except (ImportError, OSError) as error:
    raise ValueError(
      f"{mode} requires Triton for block quantization: {error}"
    ) from error

  if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::_scaled_mm", "CUDA"):
    raise ValueError(f"{mode} requires a CUDA build of PyTorch with native scaled_mm")

  def pack(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if mode == "nvfp4":
      tensor_scale = _nvfp4_scale(x)
      qdata, scales = quantize_nvfp4(x, tensor_scale)
      return qdata, scales, tensor_scale
    qdata, scales = quantize_mxfp8(x)
    return qdata, scales, None

  return pack


def _require_native_device(mode: str, device: torch.device) -> None:
  if not torch.cuda.is_available() or not has_capability(
    device, BLOCK_SCALED_CAPABILITY
  ):
    raise ValueError(f"{mode} requires NVIDIA CUDA SM100+ on {device}")
  if tuple(map(int, torch.version.cuda.split(".")[:2])) < (12, 8):
    raise ValueError(f"{mode} requires CUDA 12.8 or newer for block-scaled GEMM")


def _optional_nvfp4_gemm(mode: str, device: torch.device):
  if mode != "nvfp4":
    return None
  backend = os.environ.get("IDEOGRAM_NVFP4_BACKEND", "torch")
  if backend == "torch":
    return None
  if backend != "flex":
    raise ValueError("IDEOGRAM_NVFP4_BACKEND must be torch or flex")
  from ideogram4.nvfp4_flex import nvfp4_flex_backend

  gemm = nvfp4_flex_backend(device)
  if gemm is None:
    raise ValueError("NVFP4 FlexGEMM requires the verified FlexGEMM nightly on SM100+")
  return gemm


def require_native_support(mode: str) -> None:
  """Check native block support on the current CUDA device without running a kernel."""
  _require_native_device(mode, torch.device("cuda"))
  _native_packer(mode)
  _optional_nvfp4_gemm(mode, torch.device("cuda"))


class _NativeBlockLinear(nn.Module):
  qdata: torch.Tensor
  block_scales: torch.Tensor
  tensor_scale: torch.Tensor | None

  def __init__(self, layer: nn.Linear, pack: _NativePack, *, flex_gemm=None) -> None:
    super().__init__()
    self.in_features = layer.in_features
    self.out_features = layer.out_features
    self._pack = pack
    self._flex_gemm = flex_gemm
    qdata, block_scales, tensor_scale = pack(layer.weight)
    self.register_buffer("qdata", qdata)
    self.register_buffer("block_scales", block_scales)
    self.register_buffer("tensor_scale", tensor_scale)
    self.train(layer.training)

  def _validate_input(self, x: torch.Tensor) -> None:
    if x.dtype != torch.bfloat16 or x.device != self.qdata.device:
      raise ValueError(f"Expected BF16 activation on {self.qdata.device}")
    if x.shape[-1] != self.in_features:
      raise ValueError(f"Expected {self.in_features} input features, got {x.shape[-1]}")

  def pack_input(self, x: torch.Tensor) -> _NativeActivation:
    self._validate_input(x)
    packed = (
      self._pack(x.reshape(-1, self.in_features).contiguous()) if x.numel() else None
    )
    return _NativeActivation(x, packed)

  def forward(self, x: torch.Tensor | _NativeActivation) -> torch.Tensor:
    if isinstance(x, _NativeActivation):
      activation = x
      self._validate_input(activation.source)
    else:
      activation = self.pack_input(x)
    output_shape = (*activation.source.shape[:-1], self.out_features)
    if activation.packed is None:
      return activation.source.new_empty(output_shape)
    qdata, block_scales, tensor_scale = activation.packed
    if self._flex_gemm is not None:
      from ideogram4.nvfp4_flex import supports_nvfp4_flex_shape

      if supports_nvfp4_flex_shape(qdata.shape[0], self.in_features, self.out_features):
        assert tensor_scale is not None and self.tensor_scale is not None
        return self._flex_gemm(
          qdata,
          self.qdata.t(),
          block_scales,
          self.block_scales,
          tensor_scale,
          self.tensor_scale,
        ).reshape(output_shape)
    # Typed packed operands and swizzled scales select block-scaled GEMM directly;
    # torchao's tensor subclasses also have emulated/weight-only dispatch paths.
    result = torch._scaled_mm(
      qdata, self.qdata.t(), block_scales, self.block_scales, out_dtype=torch.bfloat16
    )
    if tensor_scale is not None:
      from ideogram4.native_quant import rescale_nvfp4_

      assert self.tensor_scale is not None
      rescale_nvfp4_(result, tensor_scale, self.tensor_scale)
    return result.reshape(output_shape)


@torch.no_grad()
def enable_native_blocks(model: Ideogram4_6Transformer, mode: str) -> None:
  """Replace the five BF16 attention/MLP projections per block with native W4A4/W8A8."""
  if not model.layers:
    raise ValueError("No denoiser blocks to convert")
  names = [
    f"layers.{i}.{projection}"
    for i in range(len(model.layers))
    for projection in _BLOCK_PROJECTIONS
  ]
  devices: set[torch.device] = set()
  for name in names:
    layer = model.get_submodule(name)
    if (
      type(layer) is not nn.Linear
      or type(layer.weight) is not nn.Parameter
      or layer.weight.dtype != torch.bfloat16
      or layer.bias is not None
      or layer.weight.shape != (layer.out_features, layer.in_features)
      or not layer.weight.is_contiguous()
    ):
      raise ValueError(
        f"{name}: expected a dense, bias-free BF16 checkpoint projection"
      )
    if layer.in_features % 32 or layer.out_features % 16:
      raise ValueError(
        f"{name}: native block GEMM requires K % 32 == 0 and N % 16 == 0"
      )
    devices.add(layer.weight.device)
  backends = {}
  for device in devices:
    _require_native_device(mode, device)
    backends[device] = _optional_nvfp4_gemm(mode, device)
  pack = _native_packer(mode)
  # Preflight all sources but retain only their paths. Each replacement releases
  # its dense weight before the next projection is packed.
  for name in names:
    layer = model.get_submodule(name)
    assert isinstance(layer, nn.Linear)
    model.set_submodule(
      name, _NativeBlockLinear(layer, pack, flex_gemm=backends[layer.weight.device])
    )
  for block in model.layers:
    assert isinstance(block, Ideogram4_6TransformerBlock)
    mlp = block.feed_forward
    assert isinstance(mlp.w1, _NativeBlockLinear)
    mlp.prepare_up_input = mlp.w1.pack_input


@torch.no_grad()
def fuse_nf4_blocks(model: Ideogram4_6Transformer) -> None:
  """Keep checkpoint NF4 codes packed and decode tiles inside each block GEMM."""
  if not model.layers:
    raise ValueError("No NF4 attention or MLP weights found in the denoiser")
  for i, block in enumerate(model.layers):
    assert isinstance(block, Ideogram4_6TransformerBlock)
    for name in _BLOCK_PROJECTIONS:
      layer = block.get_submodule(name)
      if not isinstance(layer, bnb.nn.Linear4bit):
        raise ValueError(f"Expected packed NF4 weights at layers.{i}.{name}")
      block.set_submodule(name, _PackedNF4Projection(layer))


@torch.no_grad()
def configure_transformer_precision(
  model: nn.Module, mode: str, *, dtype: torch.dtype
) -> None:
  """Convert a BF16 or weight-only FP8 transformer in place before inference."""
  if mode not in TORCHAO_MODES:
    raise ValueError(f"Unknown torchao Linear mode: {mode}")
  if dtype != torch.bfloat16:
    raise ValueError(f"{mode} requires dtype=torch.bfloat16")
  if any(isinstance(layer, bnb.nn.Linear4bit) for layer in model.modules()):
    raise ValueError(
      f"{mode} cannot consume NF4 weights; use a BF16 or weight-only FP8 checkpoint"
    )
  engine, separator, suffix = mode.partition("_mlp")
  # Preflight every target before replacing even the first packed FP8 layer.
  names = []
  targets = set()
  devices = set()
  for name, layer in model.named_modules():
    if isinstance(layer, (Fp8Linear, nn.Linear)):
      names.append(name)
      if mode != "bf16" and _eligible(layer, name, engine, separator + suffix):
        targets.add(name)
        devices.add(layer.weight.device)
  if mode != "bf16":
    if not targets:
      raise ValueError(f"{mode} found no eligible transformer Linear layers")
    required = {"fp8": (8, 9), "fp8_row": (9, 0)}.get(engine, (10, 0))
    for device in devices:
      if (
        device.type != "cuda"
        or torch.version.cuda is None
        or torch.cuda.get_device_capability(device) < required
      ):
        raise ValueError(
          f"{mode} requires CUDA compute capability >= {required[0]}.{required[1]} "
          f"on target device {device}"
        )
    try:
      quantize_linear = _linear_quantizer(engine)
    except ImportError as error:
      raise RuntimeError(
        f"{mode} requires a compatible torchao installation (tested API: 0.17.0)"
      ) from error

  for name in names:
    layer = model.get_submodule(name)
    if isinstance(layer, Fp8Linear):
      layer = _materialize(layer)
      model.set_submodule(name, layer)
    assert isinstance(layer, nn.Linear)
    if name not in targets:
      continue
    target: nn.Module = layer
    if (
      mode == "mxfp8_mlp_padded"
      and name.endswith((".w1", ".w3"))
      and layer.out_features == 12288
    ):
      target = AdaptiveOutputPaddedLinear(layer, 14336)
    model.set_submodule(name, quantize_linear(target))
