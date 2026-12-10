import copy
import math
import os
from unittest.mock import Mock

import pytest
import torch
from torch.nn import functional as F

from ideogram4 import modeling_ideogram4_6 as modeling
from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer


def small_denoiser() -> Ideogram4_6Transformer:
  return Ideogram4_6Transformer(
    Ideogram4_6Config(
      num_layers=1,
      emb_dim=32,
      num_heads=4,
      intermediate_size=64,
      adanln_dim=16,
      llm_features_dim=32,
    )
  ).eval()


@pytest.mark.parametrize(
  "gated_residual,qk_rotary,supports_cuda_fusion",
  [
    (False, False, True),
    (True, False, True),
    (False, True, True),
    (True, True, True),
    (True, True, False),
  ],
)
@torch.inference_mode()
def test_activation_is_local_and_composes_with_existing_pointwise(
  monkeypatch: pytest.MonkeyPatch,
  gated_residual: bool,
  qk_rotary: bool,
  supports_cuda_fusion: bool,
) -> None:
  eager = small_denoiser().bfloat16()
  model = copy.deepcopy(eager)
  compiled = {}

  def compile_stub(**kwargs):
    assert kwargs["fullgraph"] and kwargs["options"]["emulate_precision_casts"]

    def wrap(fn):
      compiled[fn.__name__] = Mock(wraps=fn)
      return compiled[fn.__name__]

    return wrap

  monkeypatch.setattr(torch, "compile", compile_stub)
  if supports_cuda_fusion:
    monkeypatch.setattr(modeling, "_supports_denoiser_fusion", lambda _: True)
    model.compile_pointwise()
  model.enable_denoiser_fusion(gated_residual=gated_residual)
  model.enable_denoiser_fusion(qk_rotary=qk_rotary)
  generator = torch.Generator().manual_seed(41)
  inputs = (
    torch.randn(2, 9, 32, dtype=torch.bfloat16, generator=generator),
    None,
    torch.randn(2, 9, 8, dtype=torch.bfloat16, generator=generator),
    torch.randn(2, 9, 8, dtype=torch.bfloat16, generator=generator),
    torch.randn(2, 1, 16, dtype=torch.bfloat16, generator=generator),
  )
  torch.testing.assert_close(
    model.layers[0](*inputs), eager.layers[0](*inputs), rtol=0, atol=0
  )
  expected_calls = {}
  if supports_cuda_fusion:
    expected_calls.update(_apply_rotary_pos_emb=int(not qk_rotary), _silu_mul=1)
  if gated_residual:
    expected_calls["_rmsnorm_gated_residual"] = 2 * supports_cuda_fusion
  if qk_rotary:
    expected_calls["_rmsnorm_qk_rotary"] = int(supports_cuda_fusion)
  assert {name: fn.call_count for name, fn in compiled.items()} == expected_calls


cuda_fusion = pytest.mark.skipif(
  os.getenv("IDEOGRAM_TEST_CUDA_FUSION") != "1",
  reason="set IDEOGRAM_TEST_CUDA_FUSION=1 to run real CUDA Inductor fusion tests",
)


def cuda_generator() -> torch.Generator:
  if not torch.version.cuda or not torch.cuda.is_available():
    pytest.skip("CUDA Inductor fusion tests require NVIDIA CUDA")
  return torch.Generator(device="cuda").manual_seed(43)


def integer_samples(
  shape: tuple[int, ...], dtype: torch.dtype, generator: torch.Generator
) -> torch.Tensor:
  return torch.randint(-8, 9, shape, device="cuda", generator=generator).to(dtype)


def norm_samples(
  shape: tuple[int, ...], dtype: torch.dtype, generator: torch.Generator
) -> torch.Tensor:
  # Exact sums of squares and a few distinct row energies keep the BF16 parity
  # gate away from borderline norm rounding and independent of the sum tree.
  scales = 1 + torch.arange(math.prod(shape[:-1]), device="cuda") % 3
  magnitudes = 1 + torch.arange(shape[-1], device="cuda") % 7
  signs = 2 * torch.randint(0, 2, shape, device="cuda", generator=generator) - 1
  return (scales.reshape(*shape[:-1], 1) * magnitudes * signs).to(dtype)


def staged_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
  high = x.double()
  return (
    high * (high.square().mean(-1, keepdim=True) + eps).rsqrt() * weight.double()
  ).to(x.dtype)


def assert_region_output(
  actual: torch.Tensor, eager: torch.Tensor, staged: torch.Tensor
) -> None:
  # The BF16 cases have exact integer sums of squares, so bitwise value parity
  # across the rounding stages is expected. FP32 permits rounding of the
  # normalization statistic and possible multiply-add contraction.
  rtol, atol = (0, 0) if actual.dtype == torch.bfloat16 else (2e-6, 2e-6)
  torch.testing.assert_close(eager, staged, rtol=rtol, atol=atol)
  torch.testing.assert_close(actual, staged, rtol=rtol, atol=atol)


@cuda_fusion
@pytest.mark.parametrize(
  "shape,token_gate,eps,dtype",
  [
    ((1, 33, 4608), False, 1e-5, torch.bfloat16),
    ((2, 63, 128), True, 3e-3, torch.bfloat16),
    ((1, 17, 32), True, 2e-4, torch.float32),
  ],
)
@torch.inference_mode()
def test_cuda_rmsnorm_gated_residual(
  shape: tuple[int, int, int], token_gate: bool, eps: float, dtype: torch.dtype
) -> None:
  generator = cuda_generator()
  model = small_denoiser()
  model.enable_denoiser_fusion(gated_residual=True)
  fused = model.layers[0].norm_gated_residual
  branch = norm_samples(shape, dtype, generator)
  weight = integer_samples((shape[-1],), dtype, generator) / 8
  gate_shape = shape if token_gate else (shape[0], 1, shape[-1])
  gate = integer_samples(gate_shape, dtype, generator) / 16 + 1 / 256
  eager_product = gate * F.rms_norm(branch, weight.shape, weight, eps)
  staged_product = (gate.double() * staged_norm(branch, weight, eps).double()).to(dtype)
  residual = integer_samples(shape, dtype, generator) / 4
  residual[:, 0] = -eager_product[:, 0]  # Detect loss of the eager product rounding.
  assert_region_output(
    fused(residual, gate, branch, weight, eps),
    residual + eager_product,
    (residual.double() + staged_product.double()).to(dtype),
  )


@cuda_fusion
@pytest.mark.parametrize(
  "shape,epsilons,dtype",
  [
    ((1, 37, 18, 256), (1e-5, 1e-5), torch.bfloat16),
    ((2, 63, 3, 32), (4e-3, 2e-2), torch.bfloat16),
    ((1, 17, 2, 16), (3e-4, 6e-3), torch.float32),
  ],
)
@torch.inference_mode()
def test_cuda_qk_norm_rotary_on_strided_qkv_views(
  shape: tuple[int, int, int, int], epsilons: tuple[float, float], dtype: torch.dtype
) -> None:
  generator = cuda_generator()
  model = small_denoiser()
  model.enable_denoiser_fusion(qk_rotary=True)
  fused = model.layers[0].attention.norm_qk_rotary
  b, length, heads, dim = shape
  qkv = norm_samples((b, length, 3, heads, dim), dtype, generator) / 16
  q, k, _ = qkv.unbind(2)
  assert not q.is_contiguous() and k.storage_offset() != 0
  q_weight, k_weight = integer_samples((2, dim), dtype, generator) / 8
  angles = torch.randn((b, length, dim // 2), device="cuda", generator=generator)
  angles = torch.cat((angles, angles), dim=-1)
  cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
  actual = fused(q, k, q_weight, k_weight, cos, sin, *epsilons)
  col = torch.arange(dim, device="cuda")
  rotated_col = (col + dim // 2) % dim
  sign = torch.where(col < dim // 2, -1, 1)
  for out, x, weight, eps in zip(actual, (q, k), (q_weight, k_weight), epsilons):
    normalized = F.rms_norm(x, weight.shape, weight, eps).transpose(1, 2)
    left, right = normalized.chunk(2, dim=-1)
    eager = normalized * cos[:, None] + torch.cat((-right, left), dim=-1) * sin[:, None]
    staged = staged_norm(x, weight, eps).double().transpose(1, 2)
    first = (staged * cos[:, None].double()).to(dtype)
    second = (staged[..., rotated_col] * sign * sin[:, None].double()).to(dtype)
    assert_region_output(out, eager, (first.double() + second.double()).to(dtype))
