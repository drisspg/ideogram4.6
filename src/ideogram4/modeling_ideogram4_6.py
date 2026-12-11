"""Ideogram 4.6 dev transformer backbone.

The transformer consumes Qwen3-VL embeddings, latent encoded reference images, and
flow-matching noise tokens to produce velocity predictions on image latents.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from types import MethodType
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules import module as nn_module
from torch.utils import _triton

from ideogram4.constants import (
  INPUT_IMAGE_LATENT_INDICATOR,
  LLM_TOKEN_INDICATOR,
  OUTPUT_IMAGE_INDICATOR,
  QWEN3_VL_ACTIVATION_LAYERS,
)

if TYPE_CHECKING:
  from ideogram4.checkpoint_fp8 import PackedFP8Rows

  _Rotary = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
  ]
  _NormPacker = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, float], PackedFP8Rows | None
  ]
  _AtenResidual = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float], torch.Tensor | None
  ]


@dataclass
class Ideogram4_6Config:
  emb_dim: int = 4608
  num_layers: int = 34
  num_heads: int = 18
  intermediate_size: int = 12288
  adanln_dim: int = 512

  # Latent dimension after patchification: ae_channels (32) * patch_size**2 (4) = 128.
  in_channels: int = 128

  ref_in_channels: int = 512

  # Hidden size of Qwen3-VL-8B-Instruct multiplied by the number of layers we extract
  # Qwen3-VL hidden size = 4096
  llm_features_dim: int = 4096 * len(QWEN3_VL_ACTIVATION_LAYERS)

  rope_theta: int = 5_000_000
  mrope_section: tuple[int, ...] = (24, 20, 20)

  norm_eps: float = 1e-5


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
  half = x.shape[-1] // 2
  x1 = x[..., :half]
  x2 = x[..., half:]
  return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
  q: torch.Tensor,
  k: torch.Tensor,
  cos: torch.Tensor,
  sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  # q, k: (B, num_heads, L, head_dim); cos/sin: (B, L, head_dim).
  cos = cos.unsqueeze(1)
  sin = sin.unsqueeze(1)
  q_embed = (q * cos) + (_rotate_half(q) * sin)
  k_embed = (k * cos) + (_rotate_half(k) * sin)
  return q_embed, k_embed


def _gated_residual(
  residual: torch.Tensor, gate: torch.Tensor, normalized: torch.Tensor
) -> torch.Tensor:
  return residual + gate * normalized


def _tensor_has_names(t: torch.Tensor) -> bool:
  # Named tensors and their introspection API were removed in the Spark nightly.
  return hasattr(torch.Tensor, "has_names") and t.has_names()


def _supports_denoiser_fusion(x: torch.Tensor) -> bool:
  # In particular, CPU Inductor does not preserve these eager BF16 boundaries.
  return x.is_cuda and torch.version.cuda is not None


def _pointwise_compiler():
  # Preserve eager intermediate BF16 rounding within the fused region.
  return torch.compile(
    dynamic=True, fullgraph=True, options={"emulate_precision_casts": True}
  )


@dataclass
class DenoiserConditioning:
  """Step-invariant input embeddings and positions for one packed request."""

  text_and_reference: torch.Tensor
  output_mask: torch.Tensor
  image_embedding: torch.Tensor
  reference_embedding: torch.Tensor
  cos: torch.Tensor
  sin: torch.Tensor


class Ideogram4_6MRoPE(nn.Module):
  inv_freq: torch.Tensor

  def __init__(
    self,
    head_dim: int,
    base: int,
    mrope_section: tuple[int, ...],
  ) -> None:
    super().__init__()
    inv_freq = 1.0 / (
      base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    self.register_buffer("inv_freq", inv_freq, persistent=False)
    self.mrope_section = tuple(mrope_section)
    self.head_dim = head_dim

  @torch.no_grad()
  def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # position_ids: (B, L, 3) of int.
    assert position_ids.ndim == 3 and position_ids.shape[-1] == 3
    batch_size, seq_len, _ = position_ids.shape

    # (3, B, inv_freq_size, L)
    pos = position_ids.permute(2, 0, 1).to(dtype=torch.float32)  # type: ignore[arg-type]
    inv_freq = self.inv_freq.to(dtype=torch.float32)[None, None, :, None].expand(
      3, batch_size, -1, 1
    )  # type: ignore[index]
    freqs = inv_freq @ pos.unsqueeze(2)
    freqs = freqs.transpose(2, 3)  # (3, B, L, inv_freq_size)

    # interleaved mrope: pull H freqs into idx 1 mod 3, W freqs into idx 2 mod 3.
    freqs_t = freqs[0].clone()
    for axis, offset in ((1, 1), (2, 2)):
      length = self.mrope_section[axis] * 3
      idx = torch.arange(offset, length, 3, device=freqs_t.device)
      freqs_t[..., idx] = freqs[axis][..., idx]

    emb = torch.cat((freqs_t, freqs_t), dim=-1)
    return emb.cos(), emb.sin()


class Ideogram4_6RMSNorm(nn.Module):
  def __init__(self, dim: int, eps: float = 1e-6) -> None:
    super().__init__()
    self.weight = nn.Parameter(torch.ones(dim))
    self.eps = eps

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, self.weight.shape, self.weight, self.eps)


def _prepare_projection_input(
  x: torch.Tensor,
  norm: Ideogram4_6RMSNorm,
  modulation: torch.Tensor,
  pack: _NormPacker | None,
) -> torch.Tensor | PackedFP8Rows:
  if pack is not None:
    packed = pack(x, norm.weight, modulation, norm.eps)
    if packed is not None:
      return packed
  return norm(x) * modulation


class Ideogram4_6Attention(nn.Module):
  def __init__(self, hidden_size: int, num_heads: int, eps: float = 1e-5) -> None:
    super().__init__()
    assert hidden_size % num_heads == 0
    self.hidden_size = hidden_size
    self.num_heads = num_heads
    self.head_dim = hidden_size // num_heads
    self.apply_rotary: _Rotary = _apply_rotary_pos_emb
    self.packed_qk_rotary: _Rotary | None = None
    self._warpdrive_rotary: _Rotary | None = None

    self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=False)
    self.norm_q = Ideogram4_6RMSNorm(self.head_dim, eps=eps)
    self.norm_k = Ideogram4_6RMSNorm(self.head_dim, eps=eps)
    self.o = nn.Linear(hidden_size, hidden_size, bias=False)

  def forward(
    self,
    x: torch.Tensor | PackedFP8Rows,
    segment_ids: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
  ) -> torch.Tensor:
    qkv = self.qkv(x)
    batch_size, seq_len, _ = qkv.shape
    qkv = qkv.view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
    q, k = self._normalize_and_rotate(qkv, cos, sin)
    v = qkv.select(2, 2).transpose(1, 2)

    # Block-diagonal mask from segment ids: (B, 1, L, L), True = attend.
    attn_mask = None
    if segment_ids is not None:
      attn_mask = (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).unsqueeze(1)

    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    out = out.transpose(1, 2).reshape(batch_size, seq_len, self.hidden_size)
    return self.o(out)

  def _normalize_and_rotate(
    self, qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    rotary = self.apply_rotary
    if self.packed_qk_rotary is not None and _supports_denoiser_fusion(qkv):
      # An explicit rotary override still takes precedence over the fused kernel.
      if (
        self.packed_qk_rotary is self._warpdrive_rotary
        and not torch.compiler.is_compiling()
      ):
        from ideogram4.warpdrive_qk import maybe_warpdrive_qk

        fused = maybe_warpdrive_qk(self, qkv, cos, sin)
        if fused is not None:
          return fused
      # Native RMSNorm otherwise copies these two strided inputs separately.
      q, k = qkv[:, :, :2].movedim(2, 0).contiguous().unbind(0)
      rotary = self.packed_qk_rotary
    else:
      q, k, _ = qkv.unbind(2)
    q = self.norm_q(q).transpose(1, 2)
    k = self.norm_k(k).transpose(1, 2)
    return rotary(q, k, cos, sin)


_NATIVE_ATTENTION_FORWARD = Ideogram4_6Attention.forward
_NATIVE_RMS_NORM_FORWARD = Ideogram4_6RMSNorm.forward


def _silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
  return F.silu(gate) * up


class Ideogram4_6MLP(nn.Module):
  def __init__(self, dim: int, hidden_dim: int) -> None:
    super().__init__()
    self.w1 = nn.Linear(dim, hidden_dim, bias=False)
    self.w2 = nn.Linear(hidden_dim, dim, bias=False)
    self.w3 = nn.Linear(dim, hidden_dim, bias=False)
    self.silu_mul: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None
    self.prepare_up_input: Callable[[torch.Tensor], object] | None = None
    self.project_swiglu: (
      Callable[[torch.Tensor, torch.Tensor], torch.Tensor | None] | None
    ) = None

  def forward(self, x: torch.Tensor | PackedFP8Rows) -> torch.Tensor:
    up_input: object = x
    if self.prepare_up_input is not None and isinstance(x, torch.Tensor):
      up_input = self.prepare_up_input(x)
    gate = self.w1(up_input)
    if self.project_swiglu is None and self.silu_mul is None:
      return self.w2(F.silu(gate) * self.w3(up_input))
    up = self.w3(up_input)
    if self.project_swiglu is not None:
      out = self.project_swiglu(gate, up)
      if out is not None:
        return out
    return self.w2((self.silu_mul or _silu_mul)(gate, up))


class Ideogram4_6TransformerBlock(nn.Module):
  def __init__(
    self,
    hidden_size: int,
    intermediate_size: int,
    num_heads: int,
    norm_eps: float,
    adanln_dim: int,
  ) -> None:
    super().__init__()
    self.attention = Ideogram4_6Attention(hidden_size, num_heads, eps=1e-5)
    self.feed_forward = Ideogram4_6MLP(hidden_size, intermediate_size)

    self.attention_norm1 = Ideogram4_6RMSNorm(hidden_size, eps=norm_eps)
    self.ffn_norm1 = Ideogram4_6RMSNorm(hidden_size, eps=norm_eps)
    self.attention_norm2 = Ideogram4_6RMSNorm(hidden_size, eps=norm_eps)
    self.ffn_norm2 = Ideogram4_6RMSNorm(hidden_size, eps=norm_eps)
    self.pack_attention_input: _NormPacker | None = None
    self.pack_mlp_input: _NormPacker | None = None

    self.adaln_modulation = nn.Linear(adanln_dim, 4 * hidden_size, bias=True)
    self.gated_residual: (
      Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None
    ) = None
    self.aten_gated_residual: _AtenResidual | None = None

  def _add_gated_residual(
    self,
    residual: torch.Tensor,
    gate: torch.Tensor,
    branch: torch.Tensor,
    norm: Ideogram4_6RMSNorm,
  ) -> torch.Tensor:
    # The fused kernel bypasses norm(branch), including its hook dispatch.
    if (
      self.aten_gated_residual is not None
      and type(norm) is Ideogram4_6RMSNorm
      and (
        "forward" not in vars(norm)
        or (
          isinstance(forward := norm.forward, MethodType)
          and forward.__self__ is norm
          and forward.__func__ is Ideogram4_6RMSNorm.forward
        )
      )
      and not (
        norm._forward_pre_hooks
        or norm._forward_hooks
        or nn_module._global_forward_pre_hooks
        or nn_module._global_forward_hooks
      )
    ):
      result = self.aten_gated_residual(residual, gate, branch, norm.weight, norm.eps)
      if result is not None:
        return result
    # Keep the native weighted reduction and its BF16 rounding boundary.
    normalized = norm(branch)
    if (
      self.gated_residual is not None
      and _supports_denoiser_fusion(branch)
      # Compiled pointwise ops may discard names; Dynamo cannot trace has_names().
      and (
        torch.compiler.is_compiling()
        or not any(
          isinstance(t, torch.Tensor) and _tensor_has_names(t)
          for t in (residual, gate, normalized)
        )
      )
    ):
      return self.gated_residual(residual, gate, normalized)
    return _gated_residual(residual, gate, normalized)

  def forward(
    self,
    x: torch.Tensor,
    segment_ids: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    adaln_input: torch.Tensor,
  ) -> torch.Tensor:
    mod = self.adaln_modulation(adaln_input)
    scale_msa, gate_msa, scale_mlp, gate_mlp = mod.chunk(4, dim=-1)
    gate_msa = torch.tanh(gate_msa)
    gate_mlp = torch.tanh(gate_mlp)
    scale_msa = 1.0 + scale_msa
    scale_mlp = 1.0 + scale_mlp

    attn_out = self.attention(
      _prepare_projection_input(
        x, self.attention_norm1, scale_msa, self.pack_attention_input
      ),
      segment_ids=segment_ids,
      cos=cos,
      sin=sin,
    )
    x = self._add_gated_residual(x, gate_msa, attn_out, self.attention_norm2)
    mlp_out = self.feed_forward(
      _prepare_projection_input(x, self.ffn_norm1, scale_mlp, self.pack_mlp_input)
    )
    return self._add_gated_residual(x, gate_mlp, mlp_out, self.ffn_norm2)


def _sinusoidal_embedding(
  t: torch.Tensor, dim: int, scale: float = 1e4
) -> torch.Tensor:
  t = t.to(torch.float32)
  half = dim // 2
  freq = math.log(scale) / (half - 1)
  freq = torch.exp(torch.arange(half, dtype=torch.float32, device=t.device) * -freq)  # type: ignore[assignment]
  emb = t.unsqueeze(-1) * freq
  emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
  if dim % 2 == 1:
    emb = F.pad(emb, (0, 1))
  return emb


class Ideogram4_6EmbedScalar(nn.Module):
  def __init__(self, dim: int, input_range: tuple[float, float]) -> None:
    super().__init__()
    self.dim = dim
    self.range_min, self.range_max = input_range
    assert self.range_max > self.range_min
    self.mlp_in = nn.Linear(dim, dim, bias=True)
    self.mlp_out = nn.Linear(dim, dim, bias=True)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # x is shape (..., 1) or (...,) holding a scalar per token.
    x = x.to(torch.float32)
    scaled = 1e4 * (x - self.range_min) / (self.range_max - self.range_min)
    emb = _sinusoidal_embedding(scaled, self.dim)
    emb = emb.to(
      getattr(self.mlp_in, "compute_dtype", None) or self.mlp_in.weight.dtype
    )
    emb = F.silu(self.mlp_in(emb))
    return self.mlp_out(emb)


class Ideogram4_6FinalLayer(nn.Module):
  def __init__(self, hidden_size: int, out_channels: int, adanln_dim: int) -> None:
    super().__init__()
    self.norm_final = nn.LayerNorm(hidden_size, eps=1e-6, elementwise_affine=False)
    self.linear = nn.Linear(hidden_size, out_channels, bias=True)
    self.adaln_modulation = nn.Linear(adanln_dim, hidden_size, bias=True)

  def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    scale = 1.0 + self.adaln_modulation(F.silu(c))
    return self.linear(self.norm_final(x) * scale)


class Ideogram4_6Transformer(nn.Module):
  """Ideogram 4.6 dev flow-matching transformer with reference image conditioning.

  Three token types share one packed sequence, each masked to its own positions,
  projected to ``emb_dim`` and summed: LLM tokens, output image (noise) tokens, and
  reference image latent tokens.
  """

  def __init__(self, config: Ideogram4_6Config) -> None:
    super().__init__()
    self.config = config

    head_dim = config.emb_dim // config.num_heads

    self.input_proj = nn.Linear(config.in_channels, config.emb_dim, bias=True)
    self.ref_latent_proj = nn.Linear(config.ref_in_channels, config.emb_dim, bias=True)
    self.llm_cond_norm = Ideogram4_6RMSNorm(config.llm_features_dim, eps=1e-6)
    self.llm_cond_proj = nn.Linear(config.llm_features_dim, config.emb_dim, bias=True)
    self.t_embedding = Ideogram4_6EmbedScalar(config.emb_dim, input_range=(0.0, 1.0))
    self.adaln_proj = nn.Linear(config.emb_dim, config.adanln_dim, bias=True)

    self.embed_image_indicator = nn.Embedding(2, config.emb_dim)
    self.reference_latent_indicator = nn.Embedding(2, config.emb_dim)

    self.rotary_emb = Ideogram4_6MRoPE(
      head_dim=head_dim,
      base=config.rope_theta,
      mrope_section=config.mrope_section,
    )

    self.layers = nn.ModuleList(
      [
        Ideogram4_6TransformerBlock(
          hidden_size=config.emb_dim,
          intermediate_size=config.intermediate_size,
          num_heads=config.num_heads,
          norm_eps=config.norm_eps,
          adanln_dim=config.adanln_dim,
        )
        for _ in range(config.num_layers)
      ]
    )

    self.final_layer = Ideogram4_6FinalLayer(
      hidden_size=config.emb_dim,
      out_channels=config.in_channels,
      adanln_dim=config.adanln_dim,
    )

  @property
  def device(self) -> torch.device:
    return next(self.parameters()).device

  def compile_pointwise(self) -> None:
    """Fuse repeated rotary and SwiGLU operations without compiling quantized modules."""
    compile_pointwise = _pointwise_compiler()
    rotary = compile_pointwise(_apply_rotary_pos_emb)
    silu_mul = compile_pointwise(_silu_mul)
    for layer in self.layers:
      assert isinstance(layer, Ideogram4_6TransformerBlock)
      layer.attention.apply_rotary = rotary
      layer.feed_forward.silu_mul = silu_mul

  def enable_denoiser_fusion(
    self,
    *,
    gated_residual: bool | Literal["aten"] = False,
    qk_rotary: bool | Literal["warpdrive"] = False,
  ) -> None:
    """Opt in to experimental NVIDIA CUDA fusion for this transformer only.

    With `gated_residual="aten"`, try fusing RMSNorm into the residual, falling
    back to native RMSNorm and compiled gate/add. With `qk_rotary="warpdrive"`,
    try fusing Q/K split, normalization and RoPE, falling back to the packed
    native normalization and compiled rotary used by `qk_rotary=True`.
    Neither option changes SwiGLU or projection paths.
    """
    if not (gated_residual or qk_rotary):
      return
    compile_pointwise = _pointwise_compiler()
    residual = compile_pointwise(_gated_residual) if gated_residual else None
    rotary = compile_pointwise(_apply_rotary_pos_emb) if qk_rotary else None
    aten_residual: _AtenResidual | None = None
    if gated_residual == "aten" and _triton.has_triton_package():
      from ideogram4.aten_residual import maybe_aten_gated_residual

      aten_residual = maybe_aten_gated_residual
    for layer in self.layers:
      assert isinstance(layer, Ideogram4_6TransformerBlock)
      if residual is not None:
        layer.gated_residual = residual
        layer.aten_gated_residual = aten_residual
      if rotary is not None:
        layer.attention.packed_qk_rotary = rotary
        layer.attention._warpdrive_rotary = rotary if qk_rotary == "warpdrive" else None

  def prepare_conditioning(
    self,
    llm_features: torch.Tensor,
    ref_latents: torch.Tensor,
    position_ids: torch.Tensor,
    indicator: torch.Tensor,
  ) -> DenoiserConditioning:
    dtype = (
      getattr(self.input_proj, "compute_dtype", None) or self.input_proj.weight.dtype
    )
    assert ref_latents.shape[-1] == self.config.ref_in_channels
    indicator = indicator.to(torch.long)
    text_end = llm_features.shape[1]
    image = indicator == OUTPUT_IMAGE_INDICATOR
    reference = indicator == INPUT_IMAGE_LATENT_INDICATOR
    text_mask = (indicator[:, :text_end] == LLM_TOKEN_INDICATOR).to(dtype).unsqueeze(-1)
    ref_mask = reference.to(dtype).unsqueeze(-1)
    text = self.llm_cond_norm(llm_features.to(dtype) * text_mask)
    text = self.llm_cond_proj(text) * text_mask
    refs = self.ref_latent_proj(ref_latents.to(dtype) * ref_mask) * ref_mask
    if text_end < indicator.shape[1]:
      text = F.pad(text, (0, 0, 0, indicator.shape[1] - text_end))
    cos, sin = self.rotary_emb(position_ids)
    # The three projected modalities have disjoint support, so summing the two
    # static ones first does not change the BF16 accumulation on any row.
    return DenoiserConditioning(
      text + refs,
      image.to(dtype).unsqueeze(-1),
      self.embed_image_indicator(image.long()),
      self.reference_latent_indicator(reference.long()),
      cos.to(dtype),
      sin.to(dtype),
    )

  def forward(
    self,
    *,
    llm_features: torch.Tensor,
    x: torch.Tensor,
    ref_latents: torch.Tensor,
    t: torch.Tensor,
    position_ids: torch.Tensor,
    segment_ids: torch.Tensor | None,
    indicator: torch.Tensor,
    conditioning: DenoiserConditioning | None = None,
  ) -> torch.Tensor:
    """Velocity prediction.

    Args:
      llm_features: (B, T, llm_features_dim) Qwen3-VL features. The prefix
        of length T must contain all text positions; T may equal L.
      x: (B, L, in_channels) noise tokens.
      ref_latents: (B, L, ref_in_channels) reference image latents for img2img
        conditioning.
      t: (B,) or (B, L) flow-matching time in [0, 1].
      position_ids: (B, L, 3) (t, h, w) positions for MRoPE.
      segment_ids: (B, L) sample id within a packed batch, or None when every
        row is an unpadded single sample.
      indicator: (B, L) per-token role: LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR or
        INPUT_IMAGE_LATENT_INDICATOR.
      conditioning: Optional embeddings prepared from this request's static inputs.

    Returns:
      (B, L, in_channels) velocity prediction in float32. Only the positions
      with ``indicator == OUTPUT_IMAGE_INDICATOR`` are meaningful.
    """
    assert x.shape[-1] == self.config.in_channels
    if conditioning is None:
      conditioning = self.prepare_conditioning(
        llm_features, ref_latents, position_ids, indicator
      )
    mask = conditioning.output_mask
    x = self.input_proj(x.to(mask.dtype) * mask) * mask
    h = (
      x
      + conditioning.text_and_reference
      + conditioning.image_embedding
      + conditioning.reference_embedding
    )

    # Keep shape (B, 1, ...) when t is per-sample so downstream adaln_modulation
    # projections don't pay for L identical copies.
    t_cond = self.t_embedding(t.to(mask.dtype))
    if t.dim() == 1:
      t_cond = t_cond.unsqueeze(1)
    adaln_input = F.silu(self.adaln_proj(t_cond))

    for layer in self.layers:
      h = layer(
        h,
        segment_ids=segment_ids,
        cos=conditioning.cos,
        sin=conditioning.sin,
        adaln_input=adaln_input,
      )

    out = self.final_layer(h, c=adaln_input)
    return out.to(torch.float32)
