import copy
import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from ideogram4.modeling_ideogram4_6 import (
  Ideogram4_6Config,
  Ideogram4_6RMSNorm,
  Ideogram4_6Transformer,
)
from ideogram4.spark_fusions import activate_spark_fusions, require_spark_fusions


@pytest.fixture
def stable_torch(monkeypatch: pytest.MonkeyPatch):
  pytest.importorskip("triton")
  from ideogram4 import aten_residual

  monkeypatch.setattr(torch.version, "git_version", aten_residual.ATEN_BUILD)
  monkeypatch.setattr(torch.version, "cuda", "13.0")
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 1))
  monkeypatch.setattr(torch.utils._triton, "has_triton_package", lambda: True)
  return aten_residual


def test_aten_residual_rejects_both_region_names():
  with pytest.raises(ValueError, match="either residual or residual-aten"):
    require_spark_fusions({"residual", "residual-aten"}, torch.device("cpu"))


def test_aten_residual_requires_exact_build_and_sm121(stable_torch, monkeypatch):
  device = torch.device("cuda")
  require_spark_fusions({"residual-aten"}, device)
  with monkeypatch.context() as other:
    other.setattr(torch.version, "git_version", "0" * 40)
    require_spark_fusions({"residual"}, device)
    with pytest.raises(ValueError, match=stable_torch.ATEN_BUILD):
      require_spark_fusions({"residual-aten"}, device)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
  with pytest.raises(ValueError, match="SM121"):
    require_spark_fusions({"residual-aten"}, device)


@pytest.fixture
def residual_pipeline(stable_torch, monkeypatch):
  # Emulate only the CUDA boundary; tensor layouts and the baseline run on CPU.
  monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
  monkeypatch.setattr(torch.cuda, "device", nullcontext)
  compiled_gate = Mock(
    side_effect=lambda residual, gate, normed: residual + gate * normed
  )
  monkeypatch.setattr(torch, "compile", lambda **_: lambda fn: compiled_gate)
  launch = Mock(side_effect=lambda *args, **kwargs: args[4].fill_(7))
  kernel = MagicMock()
  kernel.__getitem__.return_value = launch
  monkeypatch.setattr(stable_torch, "_aten_gated_residual", kernel)
  model = Ideogram4_6Transformer(
    Ideogram4_6Config(
      num_layers=1,
      emb_dim=32,
      num_heads=4,
      intermediate_size=64,
      adanln_dim=16,
      llm_features_dim=32,
    )
  ).eval()
  pipe = SimpleNamespace(conditional_transformer=model, device=torch.device("cuda"))
  return pipe, compiled_gate, launch


@pytest.mark.parametrize("gate_rows", [1, 3], ids=["batchwise", "tokenwise"])
@torch.inference_mode()
def test_aten_residual_is_local_and_launches_with_strided_gate(
  residual_pipeline, gate_rows
):
  pipe, compiled_gate, launch = residual_pipeline
  model = pipe.conditional_transformer
  unfused = copy.deepcopy(model)
  shape = (2, 3, 4608)
  norm = Ideogram4_6RMSNorm(4608, eps=1e-5).bfloat16()
  residual = torch.zeros(shape, dtype=torch.bfloat16)
  branch = torch.ones_like(residual)
  gate = torch.ones((2, gate_rows, 4616), dtype=torch.bfloat16)[..., :4608]
  assert activate_spark_fusions(pipe, {"residual-aten"}) == {"residual-aten": 1}
  result = model.layers[0]._add_gated_residual(residual, gate, branch, norm)
  torch.testing.assert_close(result, torch.full_like(branch, 7), rtol=0, atol=0)
  launch.assert_called_once()
  args = launch.call_args.args
  assert all(
    arg is original
    for arg, original in zip(args[:4], (residual, gate, branch, norm.weight))
  )
  assert args[5:8] == (3, gate.stride(0), 0 if gate_rows == 1 else gate.stride(1))
  compiled_gate.assert_not_called()
  expected = unfused.layers[0]._add_gated_residual(residual, gate, branch, norm)
  torch.testing.assert_close(expected, residual + gate * norm(branch), rtol=0, atol=0)
  launch.assert_called_once()
  assert activate_spark_fusions(pipe, {"residual"}) == {"residual": 1}
  torch.testing.assert_close(
    model.layers[0]._add_gated_residual(residual, gate, branch, norm),
    expected,
    rtol=0,
    atol=0,
  )
  launch.assert_called_once()
  compiled_gate.assert_called_once()


@pytest.mark.parametrize(
  "unsupported",
  [
    "grad",
    "dtype",
    "width",
    "branch-stride",
    "gate-stride",
    "unaligned",
    "negative",
    "eps",
  ],
)
def test_unsupported_aten_residual_keeps_native_norm_and_compiled_gate(
  residual_pipeline, unsupported
):
  pipe, compiled_gate, launch = residual_pipeline
  block = pipe.conditional_transformer.layers[0]
  width = 32 if unsupported == "width" else 4608
  shape = (2, 3, width)
  norm = Ideogram4_6RMSNorm(
    width, eps=1e-6 if unsupported == "eps" else 1e-5
  ).bfloat16()
  branch = torch.ones(shape, dtype=torch.bfloat16)
  residual = torch.full_like(branch, -1)
  gate = torch.full_like(branch, 0.5)
  if unsupported == "dtype":
    gate = gate.float()
  if unsupported == "branch-stride":
    branch = branch.transpose(0, 1).contiguous().transpose(0, 1)
  if unsupported == "gate-stride":
    gate = torch.full((2, 3, width * 2), 0.5, dtype=torch.bfloat16)[..., ::2]
  if unsupported == "unaligned":
    branch = torch.ones(branch.numel() + 1, dtype=torch.bfloat16)[1:].view(shape)
  if unsupported == "negative":
    gate = torch._neg_view(gate)
  activate_spark_fusions(pipe, {"residual-aten"})
  with torch.inference_mode(unsupported != "grad"):
    expected = residual + gate * norm(branch)
    actual = block._add_gated_residual(residual, gate, branch, norm)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if unsupported == "grad":
      actual.sum().backward()
      assert norm.weight.grad is not None
  launch.assert_not_called()
  compiled_gate.assert_called_once()
  assert compiled_gate.call_args.args[0] is residual
  assert compiled_gate.call_args.args[1] is gate


def test_aten_residual_compiles_offline_for_sm121(tmp_path, monkeypatch):
  triton = pytest.importorskip("triton")
  from triton.backends.compiler import GPUTarget
  from triton.compiler import ASTSource

  from ideogram4.aten_residual import _aten_gated_residual

  monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
  source = ASTSource(
    _aten_gated_residual,
    signature={
      "RESIDUAL": "*bf16",
      "GATE": "*bf16",
      "BRANCH": "*bf16",
      "WEIGHT": "*bf16",
      "OUT": "*bf16",
      "TOKENS": "i32",
      "GATE_BATCH_STRIDE": "i32",
      "GATE_TOKEN_STRIDE": "i32",
      "K": "constexpr",
      "BLOCK": "constexpr",
      "EPSILON": "constexpr",
    },
    constexprs={"K": 4608, "BLOCK": 8192, "EPSILON": 1e-5},
  )
  compiled = triton.compile(
    source,
    target=GPUTarget("cuda", 121, 32),
    options={"num_warps": 4, "enable_fp_fusion": False},
  )
  assert compiled.asm["cubin"]


@pytest.mark.skipif(
  os.environ.get("IDEOGRAM_TEST_ATEN_RESIDUAL_GPU") != "1",
  reason="requires reserved SM121 with pinned stable torch",
)
@pytest.mark.parametrize("gate_rows", [1, 63], ids=["broadcast", "tokenwise"])
@torch.inference_mode()
def test_cuda_residual_matches_native_bits(gate_rows):
  from ideogram4.aten_residual import maybe_aten_gated_residual

  gen = torch.Generator(device="cuda").manual_seed(843203)

  def draw(*shape):
    return torch.randn(shape, generator=gen, device="cuda", dtype=torch.bfloat16)

  branch = draw(2, 63, 4608)
  residual = draw(*branch.shape)
  weight = draw(4608)
  gate = draw(2, gate_rows, 4616)[..., :4608]
  expected = residual + gate * torch.nn.functional.rms_norm(
    branch, (4608,), weight, 1e-5
  )
  result = maybe_aten_gated_residual(residual, gate, branch, weight, 1e-5)
  assert result is not None
  assert torch.equal(result.view(torch.int16), expected.view(torch.int16))
