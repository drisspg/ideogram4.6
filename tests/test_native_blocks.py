import copy
import weakref
from unittest.mock import Mock

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ideogram4 import low_precision
from ideogram4.low_precision import enable_native_blocks, require_native_support
from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer


PROJECTIONS = (
  "attention.qkv",
  "attention.o",
  "feed_forward.w1",
  "feed_forward.w2",
  "feed_forward.w3",
)


def small_denoiser(layers: int) -> Ideogram4_6Transformer:
  return (
    Ideogram4_6Transformer(
      Ideogram4_6Config(
        num_layers=layers,
        emb_dim=128,
        num_heads=2,
        intermediate_size=256,
        adanln_dim=32,
        llm_features_dim=64,
      )
    )
    .bfloat16()
    .eval()
  )


def test_rejects_non_bf16_source_without_replacing_other_projections():
  model = small_denoiser(2)
  first = model.layers[0].attention.qkv
  model.layers[-1].feed_forward.w3.float()
  with pytest.raises(ValueError, match=r"layers\.1\.feed_forward\.w3.*BF16"):
    enable_native_blocks(model, "nvfp4")
  assert model.layers[0].attention.qkv is first


def test_request_preflight_rejects_other_cuda_devices(monkeypatch):
  monkeypatch.setattr(torch.version, "cuda", "13.0")
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
  with pytest.raises(ValueError, match="mxfp8 requires NVIDIA CUDA SM121"):
    require_native_support("mxfp8")


def test_native_preflight_rejects_cuda_build_before_block_scaling(monkeypatch):
  monkeypatch.setattr(torch.version, "cuda", "12.6")
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 1))
  with pytest.raises(ValueError, match="requires CUDA 12.8"):
    require_native_support("nvfp4")


@pytest.mark.parametrize("compiled_pointwise", [False, True])
@torch.inference_mode()
def test_native_mlp_shares_only_the_current_gate_and_up_input(
  monkeypatch, compiled_pointwise
):
  model = small_denoiser(1)
  mlp = model.layers[0].feed_forward
  reference = copy.deepcopy(mlp)
  if compiled_pointwise:
    monkeypatch.setattr(torch, "compile", lambda **kwargs: lambda fn: Mock(wraps=fn))
    model.compile_pointwise()
  silu_mul = mlp.silu_mul

  packs, gemms = [], []

  def pack(x):
    packs.append(x)
    return x.clone(), x.new_ones(()), None

  def scaled_mm(a, b, sa, sb, *, out_dtype):
    gemms.append((a, sa))
    return (a @ b).to(out_dtype)

  monkeypatch.setattr(
    low_precision, "_require_native_device", lambda mode, device: None
  )
  monkeypatch.setattr(low_precision, "_native_packer", lambda mode: pack)
  monkeypatch.setattr(torch, "_scaled_mm", scaled_mm)
  enable_native_blocks(model, "mxfp8")
  packs.clear()
  mlp = model.layers[0].feed_forward
  x = torch.randn(2, 128, 3, dtype=torch.bfloat16).transpose(1, 2)
  for _ in range(2):
    x.neg_()  # Same object and storage, new contents on the next forward.
    before = x.clone()
    torch.testing.assert_close(mlp(x), reference(x), rtol=0, atol=0)
    torch.testing.assert_close(x, before, rtol=0, atol=0)
    assert len(packs) == 2  # One shared gate/up input, one distinct down input.
    assert len(gemms) == 3
    assert gemms[0][0] is gemms[1][0] and gemms[0][1] is gemms[1][1]
    packs.clear()
    gemms.clear()
  if compiled_pointwise:
    assert silu_mul.call_count == 2
  with pytest.raises(ValueError, match="Expected BF16 activation"):
    mlp(x.float())
  with pytest.raises(ValueError, match="Expected 128 input features"):
    mlp(x[..., :-1])
  assert mlp(x[:, :0]).shape == (2, 0, 128)
  assert not packs and not gemms


@pytest.mark.parametrize("exponent", [-60, -65])
@torch.inference_mode()
def test_nvfp4_preserves_tiny_representable_output(exponent):
  if (
    not torch.version.cuda
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (12, 1)
  ):
    pytest.skip("native block projections require NVIDIA SM121")
  pytest.importorskip("triton")
  layer = torch.nn.Linear(32, 16, bias=False, device="cuda", dtype=torch.bfloat16)
  layer.weight.fill_(2.0**exponent)
  x = torch.full_like(layer.weight, 2.0**exponent)
  native = low_precision._NativeBlockLinear(
    layer, low_precision._native_packer("nvfp4")
  )
  actual = native(x)
  expected = torch.full_like(actual, 32 * 2.0 ** (2 * exponent))
  torch.testing.assert_close(
    actual, expected, rtol=torch.finfo(actual.dtype).eps, atol=0
  )


class GemmOperands(TorchDispatchMode):
  def __init__(self):
    self.scaled_mm = []
    self.activation_operands = []

  def __torch_dispatch__(self, func, types, args=(), kwargs=None):
    if func == torch.ops.aten._scaled_mm.default:
      self.scaled_mm.append(tuple(t.dtype for t in args[:4]))
      self.activation_operands.append((args[0], args[2]))
    assert func not in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default), (
      f"Unexpected dense fallback: {func}"
    )
    return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("mode", ["mxfp8", "nvfp4"])
@torch.inference_mode()
def test_all_block_projections_pack_weights_and_use_native_gemm(mode):
  if (
    not torch.version.cuda
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (12, 1)
  ):
    pytest.skip("native block projections require NVIDIA SM121")
  pytest.importorskip("triton")
  model = small_denoiser(34).cuda()
  paths = [f"layers.{i}.{name}" for i in range(34) for name in PROJECTIONS]
  weights = [weakref.ref(model.get_submodule(path).weight) for path in paths]
  # Other projections (including each block's AdaLN projection) stay untouched.
  dense = {
    name: layer
    for name, layer in model.named_modules()
    if isinstance(layer, torch.nn.Linear) and name not in paths
  }
  samples = {}
  rng = torch.Generator(device="cuda").manual_seed(460)

  # Signed powers of two within each block are exactly representable in both
  # formats. Vary scale along both axes to catch scale-layout mistakes.
  def values(rows, k):
    signs = torch.randint(2, (rows, k), device="cuda", generator=rng) * 2 - 1
    scales = torch.randint(4, (rows, k // 32), device="cuda", generator=rng)
    return (signs * (2**scales).repeat_interleave(32, dim=1)).bfloat16()

  for name in PROJECTIONS:
    weight = model.layers[0].get_submodule(name).weight
    n, k = weight.shape
    weight.copy_(values(n, k))
    x = values(38, k).reshape(2, 19, k)
    x[:, 0].zero_()
    expected = x.double() @ weight.double().t()
    samples[name] = x, expected
  del weight
  enable_native_blocks(model, mode)
  assert all(ref() is None for ref in weights)
  for name, layer in dense.items():
    assert model.get_submodule(name) is layer

  data = torch.float4_e2m1fn_x2 if mode == "nvfp4" else torch.float8_e4m3fn
  scale = torch.float8_e4m3fn if mode == "nvfp4" else torch.float8_e8m0fnu
  for name in paths:
    dtypes = {t.dtype for t in model.get_submodule(name).state_dict().values()}
    assert {data, scale} <= dtypes and torch.bfloat16 not in dtypes
  for name, (x, expected) in samples.items():
    with GemmOperands() as calls:
      actual = model.layers[0].get_submodule(name)(x)
    assert calls.scaled_mm == [(data, data, scale, scale)]
    assert actual.shape == expected.shape and actual.dtype == torch.bfloat16
    # NVFP4 rounds the native GEMM and its rescaled output to BF16.
    torch.testing.assert_close(
      actual.double(), expected, rtol=2 * torch.finfo(actual.dtype).eps, atol=0
    )

  mlp = model.layers[0].feed_forward
  x, _ = samples["feed_forward.w1"]
  expected = mlp.w2(torch.nn.functional.silu(mlp.w1(x)) * mlp.w3(x))
  with GemmOperands() as calls:
    actual = mlp(x)
  assert calls.scaled_mm == [(data, data, scale, scale)] * 3
  (gate, gate_scales), (up, up_scales), _ = calls.activation_operands
  assert gate.data_ptr() == up.data_ptr()
  assert gate_scales.data_ptr() == up_scales.data_ptr()
  torch.testing.assert_close(actual, expected, rtol=0, atol=0)
