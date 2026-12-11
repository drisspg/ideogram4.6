import copy
import os
import re
import sys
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

  monkeypatch.setattr(torch, "__version__", "2.12.0+cu130")
  monkeypatch.setattr(torch.version, "git_version", aten_residual.ATEN_BUILD)
  monkeypatch.setattr(torch.version, "cuda", "13.0")
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 1))
  monkeypatch.setattr(torch.utils._triton, "has_triton_package", lambda: True)
  return aten_residual


def test_aten_residual_rejects_both_region_names():
  with pytest.raises(ValueError, match="either residual or residual-aten"):
    require_spark_fusions({"residual", "residual-aten"}, torch.device("cpu"))


def test_aten_residual_requires_exact_build_and_sm90(stable_torch, monkeypatch):
  device = torch.device("cuda")
  require_spark_fusions({"residual-aten"}, device)
  with monkeypatch.context() as other:
    other.setattr(torch.version, "git_version", "0" * 40)
    require_spark_fusions({"residual"}, device)
    with pytest.raises(ValueError, match=stable_torch.ATEN_BUILD):
      require_spark_fusions({"residual-aten"}, device)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
  with pytest.raises(ValueError, match="SM90"):
    require_spark_fusions({"residual-aten"}, device)


@pytest.mark.parametrize(
  "version_owner, field, wrong_version",
  [
    pytest.param(torch, "__version__", "2.12.0rc1+cu130", id="release-candidate"),
    pytest.param(torch, "__version__", "2.12.0", id="missing-wheel-tag"),
    pytest.param(torch.version, "cuda", "13.1", id="different-cuda"),
  ],
)
def test_aten_residual_needs_release_at_activation_and_launch(
  residual_pipeline, monkeypatch, version_owner, field, wrong_version
):
  pipe, compiled_gate, launch = residual_pipeline
  activate_spark_fusions(pipe, {"residual-aten"})
  monkeypatch.setattr(version_owner, field, wrong_version)
  require_spark_fusions({"residual"}, pipe.device)
  block = pipe.conditional_transformer.layers[0]
  norm = Ideogram4_6RMSNorm(4608, eps=1e-5).bfloat16()
  with torch.inference_mode():
    branch = torch.ones((1, 2, 4608), dtype=torch.bfloat16)
    residual = torch.zeros_like(branch)
    gate = torch.full_like(branch, 0.5)
    torch.testing.assert_close(
      block._add_gated_residual(residual, gate, branch, norm),
      residual + gate * norm(branch),
      rtol=0,
      atol=0,
    )
  launch.assert_not_called()
  compiled_gate.assert_called_once()
  with pytest.raises(ValueError, match=r"2\.12\.0\+cu130"):
    require_spark_fusions({"residual-aten"}, pipe.device)


def _residual_pipe(device: torch.device = torch.device("cuda")) -> SimpleNamespace:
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
  return SimpleNamespace(conditional_transformer=model, device=device)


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
  return _residual_pipe(), compiled_gate, launch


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


@torch.inference_mode()
def test_aten_residual_respects_replaced_norm_forward(residual_pipeline, monkeypatch):
  pipe, _, launch = residual_pipeline
  activate_spark_fusions(pipe, {"residual-aten"})
  block = pipe.conditional_transformer.layers[0]
  norm = Ideogram4_6RMSNorm(4608, eps=1e-5).bfloat16()
  x = torch.ones((1, 2, 4608), dtype=torch.bfloat16)
  # Offload wrappers such as Accelerate replace forward on the instance.
  original = norm.forward
  monkeypatch.setattr(norm, "forward", lambda x: original(x) + 3)
  actual = block._add_gated_residual(torch.zeros_like(x), x, x, norm)
  torch.testing.assert_close(actual, norm(x), rtol=0, atol=0)
  launch.assert_not_called()
  # On detach Accelerate assigns the original bound method back to the instance.
  monkeypatch.setattr(norm, "forward", original)
  block._add_gated_residual(torch.zeros_like(x), x, x, norm)
  launch.assert_called_once()


@pytest.mark.parametrize("hook_scope", ["local", "global"])
@pytest.mark.parametrize("when", ["pre", "post"])
@torch.inference_mode()
def test_aten_residual_preserves_norm_hook_replacements(
  residual_pipeline, hook_scope, when
):
  pipe, compiled_gate, launch = residual_pipeline
  activate_spark_fusions(pipe, {"residual-aten"})
  block = pipe.conditional_transformer.layers[0]
  norm = Ideogram4_6RMSNorm(4608, eps=1e-5).bfloat16()
  branch = torch.ones((1, 2, 4608), dtype=torch.bfloat16)
  residual = torch.zeros_like(branch)
  gate = torch.full_like(branch, 0.5)
  if when == "pre":
    hook = Mock(side_effect=lambda module, inputs: (-inputs[0],))
    register = (
      torch.nn.modules.module.register_module_forward_pre_hook
      if hook_scope == "global"
      else norm.register_forward_pre_hook
    )
    expected = residual + gate * norm(-branch)
  else:
    hook = Mock(side_effect=lambda module, inputs, output: output + 2)
    register = (
      torch.nn.modules.module.register_module_forward_hook
      if hook_scope == "global"
      else norm.register_forward_hook
    )
    expected = residual + gate * (norm(branch) + 2)
  with register(hook):
    actual = block._add_gated_residual(residual, gate, branch, norm)
  torch.testing.assert_close(actual, expected, rtol=0, atol=0)
  hook.assert_called_once()
  launch.assert_not_called()
  compiled_gate.assert_called_once()
  block._add_gated_residual(residual, gate, branch, norm)
  launch.assert_called_once()


@pytest.mark.parametrize("named", ["branch", "residual", "gate", "weight"])
@torch.inference_mode()
def test_aten_residual_preserves_named_tensor_behavior(residual_pipeline, named):
  pipe, compiled_gate, launch = residual_pipeline
  activate_spark_fusions(pipe, {"residual-aten"})
  block = pipe.conditional_transformer.layers[0]
  norm = Ideogram4_6RMSNorm(4608, eps=1e-5).bfloat16()
  inputs = {
    "branch": torch.ones((1, 2, 4608), dtype=torch.bfloat16),
    "residual": torch.zeros((1, 2, 4608), dtype=torch.bfloat16),
    "gate": torch.full((1, 2, 4608), 0.5, dtype=torch.bfloat16),
  }
  if named == "weight":
    norm.weight = torch.nn.Parameter(norm.weight.refine_names("C"))
  else:
    inputs[named] = inputs[named].refine_names("B", "T", "C")
  try:
    expected = inputs["residual"] + inputs["gate"] * norm(inputs["branch"])
  except RuntimeError as error:
    # Some native RMSNorm implementations reject names on branch or weight.
    assert "named tensors" in str(error)
    with pytest.raises(RuntimeError, match=re.escape(str(error))):
      block._add_gated_residual(**inputs, norm=norm)
  else:
    actual = block._add_gated_residual(**inputs, norm=norm)
    assert actual.names == expected.names
    torch.testing.assert_close(
      actual.rename(None), expected.rename(None), rtol=0, atol=0
    )
  launch.assert_not_called()
  compiled_gate.assert_not_called()


def test_direct_aten_residual_opt_in_needs_no_triton_on_cpu(monkeypatch):
  monkeypatch.setitem(sys.modules, "ideogram4.aten_residual", None)
  monkeypatch.setattr(torch.utils._triton, "has_triton_package", lambda: False)
  model = _residual_pipe(torch.device("cpu")).conditional_transformer
  model.enable_denoiser_fusion(gated_residual="aten")
  block = model.layers[0]
  branch = torch.ones((1, 2, 32))
  residual = torch.zeros_like(branch)
  gate = torch.full_like(branch, 0.5)
  norm = block.attention_norm2
  torch.testing.assert_close(
    block._add_gated_residual(residual, gate, branch, norm),
    residual + gate * norm(branch),
    rtol=0,
    atol=0,
  )


@pytest.mark.parametrize("arch", [90, 100, 121])
def test_aten_residual_compiles_offline(tmp_path, monkeypatch, arch):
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
    target=GPUTarget("cuda", arch, 32),
    options={"num_warps": 4, "enable_fp_fusion": False},
  )
  assert compiled.asm["cubin"]


@pytest.mark.skipif(
  os.environ.get("IDEOGRAM_TEST_ATEN_RESIDUAL_GPU") != "1",
  reason="requires a reserved SM90+ GPU with pinned stable torch",
)
@pytest.mark.parametrize("gate_rows", [1, 63], ids=["broadcast", "tokenwise"])
@torch.inference_mode()
def test_cuda_residual_matches_native_bits(gate_rows, monkeypatch):
  pipe = _residual_pipe()
  assert activate_spark_fusions(pipe, {"residual-aten"}) == {"residual-aten": 1}
  block = pipe.conditional_transformer.layers[0]
  fallback = Mock(side_effect=AssertionError("residual-aten fell back to gate/add"))
  monkeypatch.setattr(block, "gated_residual", fallback)
  norm = Ideogram4_6RMSNorm(4608, eps=1e-5).to(device="cuda", dtype=torch.bfloat16)
  gen = torch.Generator(device="cuda").manual_seed(843203)

  def draw(*shape):
    return torch.randn(shape, generator=gen, device="cuda", dtype=torch.bfloat16)

  branch = draw(2, 63, 4608)
  branch.mul_(2.0 ** (torch.arange(4608, device="cuda") % 15 - 7))
  residual = draw(*branch.shape)
  norm.weight.copy_(draw(4608))
  gate = draw(2, gate_rows, 4616)[..., :4608]
  gated = gate * norm(branch)
  residual[..., ::8] = -gated[..., ::8]
  near = -gated[..., 1::8]
  residual[..., 1::8] = torch.where(
    near == 0, 1, torch.nextafter(near, torch.full_like(near, torch.inf))
  )
  expected = residual + gated
  result = block._add_gated_residual(residual, gate, branch, norm)
  assert torch.equal(result.view(torch.int16), expected.view(torch.int16))
  fallback.assert_not_called()
