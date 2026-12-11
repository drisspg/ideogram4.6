import json
import math
import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from ideogram4 import modeling_ideogram4_6 as modeling
from ideogram4.modeling_ideogram4_6 import (
  Ideogram4_6Attention,
  Ideogram4_6Config,
  Ideogram4_6RMSNorm,
  Ideogram4_6Transformer,
)
from ideogram4.spark_fusions import activate_spark_fusions, require_spark_fusions


def test_qk_regions_are_mutually_exclusive_even_on_cpu():
  with pytest.raises(ValueError, match="either qk or qk-warpdrive"):
    require_spark_fusions({"qk", "qk-warpdrive"}, torch.device("cpu"))


def test_warpdrive_requires_fp8_fusion_device(monkeypatch):
  monkeypatch.setitem(sys.modules, "ideogram4._warpdrive_qk_kernel", None)
  with pytest.raises(ValueError, match="SM90"):
    require_spark_fusions({"qk-warpdrive"}, torch.device("cpu"))


class FixedQKV(nn.Module):
  def __init__(self, qkv: torch.Tensor) -> None:
    super().__init__()
    self.qkv = qkv

  def forward(self, _: torch.Tensor) -> torch.Tensor:
    return self.qkv.flatten(2)


def attention_pipeline(qkv):
  # Drive the real attention forward with a packed checkpoint projection result,
  # without constructing the production-width projections or running SDPA.
  with torch.device("meta"):
    model = Ideogram4_6Transformer(
      Ideogram4_6Config(
        num_layers=1,
        emb_dim=4608,
        num_heads=18,
        intermediate_size=8,
        adanln_dim=8,
        llm_features_dim=8,
      )
    )
  attention = model.layers[0].attention
  attention.qkv = FixedQKV(qkv)
  attention.o = nn.Identity()
  attention.norm_q = Ideogram4_6RMSNorm(256, eps=1e-5).to(qkv)
  attention.norm_k = Ideogram4_6RMSNorm(256, eps=1e-5).to(qkv)
  return SimpleNamespace(
    conditional_transformer=model.eval(), device=qkv.device
  ), attention


@pytest.fixture
def run_attention(monkeypatch):
  def run(
    attention: Ideogram4_6Attention, cos: torch.Tensor, sin: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    calls = []

    def capture_sdpa(
      q: torch.Tensor,
      k: torch.Tensor,
      v: torch.Tensor,
      *,
      attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
      calls.append((q, k, v))
      return v

    with monkeypatch.context() as patch:
      # Dynamo inspects the real torch.nn.functional when compiling rotary.
      patch.setattr(
        modeling,
        "F",
        SimpleNamespace(rms_norm=F.rms_norm, scaled_dot_product_attention=capture_sdpa),
      )
      attention(cos, None, cos, sin)  # Only FixedQKV consumes this dummy input.
    (operands,) = calls
    return operands

  return run


@pytest.fixture
def spark_on_cpu(monkeypatch, tmp_path):
  from ideogram4 import warpdrive_qk as policy

  # Only emulate the hardware/compile boundaries; use real CPU tensors and
  # execute the production model dispatch and native packed fallback.
  monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
  monkeypatch.setattr(torch.cuda, "device", nullcontext)
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 1))
  monkeypatch.setattr(torch.utils._triton, "has_triton_package", lambda: True)
  monkeypatch.setattr(torch, "__version__", "2.12.0+cu130")
  monkeypatch.setattr(
    torch.version, "git_version", "7661cd9c6b841b62b7f411aa52ec51f05457263b"
  )
  monkeypatch.setattr(torch.version, "cuda", "13.0")
  real_compile = torch.compile
  monkeypatch.setattr(torch, "compile", lambda **_: lambda fn: Mock(wraps=fn))
  monkeypatch.setattr(policy, "_launchable_shapes", {})
  versions = {
    "attn-gym": "0.0.22.dev16+g12487231b",
    "nvidia-cutlass-dsl": "4.8.1",
    "nvidia-cutlass-dsl-libs-core": "4.8.1",
    "nvidia-cutlass-dsl-libs-cu13": "4.8.1",
    "apache-tvm-ffi": "0.1.16",
  }
  source = {
    "url": "https://github.com/meta-pytorch/attention-gym.git",
    "vcs_info": {"commit_id": "12487231bc227c5c38f2f1faeeeec8541e35bb3f"},
  }
  specs = {
    module: SimpleNamespace(origin=str(tmp_path / module_path))
    for module, module_path in {
      "attn_gym": "attn_gym/__init__.py",
      "cutlass": "nvidia_cutlass_dsl/dsl_packages/cutlass/__init__.py",
      "tvm_ffi": "tvm_ffi/__init__.py",
    }.items()
  }
  monkeypatch.setattr(policy, "find_spec", specs.get)
  monkeypatch.setattr(
    policy,
    "distribution",
    lambda name: SimpleNamespace(
      version=versions[name],
      read_text=lambda _: json.dumps(source),
      locate_file=tmp_path.joinpath,
    ),
  )
  caches = (policy._package_problem, policy._supports_device, policy._compiled_qk)
  for cached in caches:
    cached.cache_clear()

  def launch(qkv, w_q, w_k, cos, sin, q, k):
    q.fill_(1)
    k.fill_(1)

  compile_kernel = Mock(return_value=Mock(side_effect=launch))
  monkeypatch.setitem(
    sys.modules,
    "ideogram4._warpdrive_qk_kernel",
    SimpleNamespace(compile_qk=compile_kernel),
  )
  yield SimpleNamespace(
    real_compile=real_compile,
    compile=compile_kernel,
    versions=versions,
    source=source,
    specs=specs,
  )
  for cached in caches:
    cached.cache_clear()


def test_warpdrive_pins_aten_and_kernel_runtime(spark_on_cpu, monkeypatch):
  device = torch.device("cuda")
  with monkeypatch.context() as patch:
    patch.setattr(torch.version, "git_version", "other-build")
    require_spark_fusions({"qk"}, device)
    with pytest.raises(ValueError, match=r"PyTorch 2\.12\.0\+cu130"):
      require_spark_fusions({"qk-warpdrive"}, device)
  spark_on_cpu.versions["nvidia-cutlass-dsl-libs-cu13"] = "4.8.0"
  with pytest.raises(ValueError, match=r"nvidia-cutlass-dsl-libs-cu13==4\.8\.1"):
    require_spark_fusions({"qk-warpdrive"}, device)


def test_warpdrive_checks_attn_gym_git_revision(spark_on_cpu):
  spark_on_cpu.source["vcs_info"]["commit_id"] = "other-commit"
  with pytest.raises(ValueError, match="pinned attn-gym Git revision"):
    require_spark_fusions({"qk-warpdrive"}, torch.device("cuda"))


@pytest.mark.parametrize(
  ("module", "diagnostic"),
  [("attn_gym", "attn-gym"), ("cutlass", "cutlass"), ("tvm_ffi", "tvm[-_]ffi")],
)
def test_warpdrive_rejects_shadowed_imports(spark_on_cpu, module, diagnostic):
  spark_on_cpu.specs[module].origin = f"/elsewhere/{module}/__init__.py"
  with pytest.raises(ValueError, match=diagnostic):
    require_spark_fusions({"qk-warpdrive"}, torch.device("cuda"))


def cpu_attention(tokens=1300):
  qkv = torch.ones((1, tokens, 3, 18, 256), dtype=torch.bfloat16)
  pipe, attention = attention_pipeline(qkv)
  # Spark setup sees a resolved CUDA device; operands remain physical CPU tensors.
  pipe.device = torch.device("cuda")
  cos = torch.ones((1, tokens, 256), dtype=qkv.dtype)
  return pipe, attention, cos, torch.zeros_like(cos)


@pytest.mark.parametrize("wrapped", ["attention", "norm_q"])
@torch.inference_mode()
def test_wrapped_forward_falls_back_and_restored_bound_method_launches(
  spark_on_cpu, run_attention, monkeypatch, wrapped
):
  compile_kernel = spark_on_cpu.compile
  pipe, attention, cos, sin = cpu_attention()
  assert activate_spark_fusions(pipe, {"qk-warpdrive"}) == {"qk-warpdrive": 1}
  module = attention if wrapped == "attention" else attention.norm_q
  native = module.forward
  wrapper = Mock(wraps=native)
  monkeypatch.setattr(module, "forward", wrapper)
  run_attention(attention, cos, sin)
  wrapper.assert_called_once()
  attention.packed_qk_rotary.assert_called_once()
  compile_kernel.assert_not_called()

  monkeypatch.setattr(module, "forward", native)
  q, k, v = run_attention(attention, cos, sin)
  compile_kernel.assert_called_once()
  attention.packed_qk_rotary.assert_called_once()
  assert q.stride() == k.stride() == (1300 * 4608, 256, 4608, 1)
  assert len({t.untyped_storage().data_ptr() for t in (q, k, v)}) == 3
  assert q[0, 0, 0, 0] == 1 and k[0, 0, 0, 0] == 1


@pytest.mark.parametrize(
  "ineligible",
  [
    "stride",
    "unaligned",
    "named",
    "training",
    "hook",
    "no-inference",
    "compiling",
  ],
)
def test_ineligible_call_uses_packed_fallback(
  spark_on_cpu, run_attention, ineligible, monkeypatch
):
  compile_kernel = spark_on_cpu.compile
  pipe, attention, cos, sin = cpu_attention()
  activate_spark_fusions(pipe, {"qk-warpdrive"})
  deltas = []
  match ineligible:
    case "stride":
      cos = cos.repeat_interleave(2, dim=-1)[..., ::2]
    case "unaligned":
      cos = cos.new_ones(cos.numel() + 1)[1:].view_as(cos)
    case "named":
      cos = cos.refine_names("B", "T", "C")
    case "training":
      attention.train()
    case "hook":
      attention.norm_q.register_forward_hook(
        lambda *args: deltas.append(1) or args[-1] + 2
      )
    case "compiling":
      monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
  with torch.inference_mode(ineligible != "no-inference"):
    if ineligible == "named":
      # The native rotary still raises its normal unsupported-names error.
      with pytest.raises(RuntimeError, match="named tensors"):
        run_attention(attention, cos, sin)
    else:
      q, k, _ = run_attention(attention, cos, sin)
      assert (q[0, 0, 0, 0], k[0, 0, 0, 0]) == ((3, 1) if deltas else (1, 1))
      assert deltas == ([1] if ineligible == "hook" else [])
  attention.packed_qk_rotary.assert_called_once()
  compile_kernel.assert_not_called()


@torch.inference_mode()
def test_effective_packed_rotary_override_takes_precedence(spark_on_cpu, run_attention):
  compile_kernel = spark_on_cpu.compile
  pipe, attention, cos, sin = cpu_attention()
  activate_spark_fusions(pipe, {"qk-warpdrive"})
  attention.apply_rotary = Mock(
    side_effect=AssertionError("unexpected unpacked rotary")
  )
  attention.packed_qk_rotary = Mock(side_effect=lambda q, k, *_: (q + 4, k - 2))
  q, k, _ = run_attention(attention, cos, sin)
  assert q[0, 0, 0, 0] == 5 and k[0, 0, 0, 0] == -1
  attention.packed_qk_rotary.assert_called_once()
  compile_kernel.assert_not_called()
  activate_spark_fusions(pipe, {"qk"})
  run_attention(attention, cos, sin)
  compile_kernel.assert_not_called()


@torch.inference_mode()
def test_cold_capture_falls_back_but_warm_capture_launches(
  spark_on_cpu, run_attention, monkeypatch
):
  compile_kernel = spark_on_cpu.compile
  pipe, attention, cos, sin = cpu_attention()
  activate_spark_fusions(pipe, {"qk-warpdrive"})
  capturing = True
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
  run_attention(attention, cos, sin)
  compile_kernel.assert_not_called()
  attention.packed_qk_rotary.assert_called_once()
  capturing = False
  run_attention(attention, cos, sin)
  capturing = True
  run_attention(attention, cos, sin)
  compile_kernel.assert_called_once()
  assert compile_kernel.return_value.call_count == 2
  attention.packed_qk_rotary.assert_called_once()


@pytest.fixture
def flex_nightly_on_cpu(spark_on_cpu, monkeypatch):
  monkeypatch.setattr(torch, "__version__", "2.17.0.dev20261209+cu132")
  monkeypatch.setattr(
    torch.version, "git_version", "bb6a67499572a6101c53a0e26cb0f0df45793794"
  )
  monkeypatch.setattr(torch.version, "cuda", "13.2")
  return spark_on_cpu.compile


def test_sm100_nightly_preset_selects_warpdrive(flex_nightly_on_cpu, monkeypatch):
  pytest.importorskip("starlette")
  pytest.importorskip("uvicorn")
  pytest.importorskip("typer")
  from ideogram4 import editor

  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _=None: (10, 0))
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr("torch._inductor.list_options", lambda: ["strict_pointwise"])
  preset = editor.default_fp8_fusions()
  assert "qk-warpdrive" in preset and "qk" not in preset


@pytest.mark.parametrize("available", [True, False])
@torch.inference_mode()
def test_nightly_runs_only_selected_implementation(
  flex_nightly_on_cpu, run_attention, available
):
  compile_kernel = flex_nightly_on_cpu
  pipe, attention, cos, sin = cpu_attention(1379)
  activate_spark_fusions(pipe, {"qk-warpdrive"})
  if available:

    def launch(qkv, w_q, w_k, cos, sin, q, k):
      q.fill_(7)
      k.fill_(-3)

    compile_kernel.return_value.side_effect = launch
  else:
    compile_kernel.side_effect = ImportError("unavailable WarpDrive compiler")
  for _ in range(2):
    q, k, _ = run_attention(attention, cos, sin)
    assert (q[0, 0, 0, 0], k[0, 0, 0, 0]) == ((7, -3) if available else (1, 1))
  compile_kernel.assert_called_once()
  assert compile_kernel.return_value.call_count == (2 if available else 0)
  assert attention.packed_qk_rotary.call_count == (0 if available else 2)


@torch.inference_mode()
@pytest.mark.parametrize("build", ["spark_on_cpu", "flex_nightly_on_cpu"])
def test_checks_new_shape_outside_capture(build, request, run_attention, monkeypatch):
  compile_kernel = request.getfixturevalue(build)
  if build == "spark_on_cpu":
    compile_kernel = compile_kernel.compile

  def launch(qkv, w_q, w_k, cos, sin, q, k):
    q.fill_(1)
    k.fill_(1)

  compile_kernel.return_value.side_effect = launch
  capturing = False
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
  pipe, attention, cos, sin = cpu_attention()
  activate_spark_fusions(pipe, {"qk-warpdrive"})
  run_attention(attention, cos, sin)
  compile_kernel.return_value.assert_called_once()

  # Warm a new launch outside graph capture.
  pipe, attention, cos, sin = cpu_attention(1379)
  activate_spark_fusions(pipe, {"qk-warpdrive"})
  capturing = True
  run_attention(attention, cos, sin)
  compile_kernel.return_value.assert_called_once()
  capturing = False
  run_attention(attention, cos, sin)
  capturing = True
  run_attention(attention, cos, sin)
  assert compile_kernel.return_value.call_count == 3
  attention.packed_qk_rotary.assert_called_once()


@torch.inference_mode()
def test_attention_capture_keeps_packed_rotary_compilable(monkeypatch, run_attention):
  gen = torch.Generator().manual_seed(843203)
  qkv = torch.randn(1, 3, 3, 18, 256, dtype=torch.bfloat16, generator=gen)
  pipe, attention = attention_pipeline(qkv)
  cos = torch.zeros((1, 3, 256), dtype=qkv.dtype)
  sin = torch.ones_like(cos)
  expected = run_attention(attention, cos, sin)
  graphs = []

  def record_graph(graph: torch.fx.GraphModule, _: list[object]):
    graphs.append(graph)
    return graph.forward

  monkeypatch.setattr(
    modeling,
    "_pointwise_compiler",
    lambda: torch.compile(backend=record_graph, dynamic=True, fullgraph=True),
  )
  monkeypatch.setattr(modeling, "_supports_denoiser_fusion", lambda _: True)
  pipe.conditional_transformer.enable_denoiser_fusion(qk_rotary=True)
  actual = run_attention(attention, cos, sin)
  assert len(graphs) == 1
  for operand, reference in zip(actual, expected, strict=True):
    torch.testing.assert_close(operand, reference, rtol=0, atol=0)


@pytest.mark.skipif(
  os.getenv("IDEOGRAM_TEST_WARPDRIVE_QK_GPU") != "1",
  reason="opt in on a reserved SM90+ GPU with stable CUDA PyTorch and pinned WarpDrive dependencies",
)
@pytest.mark.parametrize("tokens", [1300, 1379, 6432])
@torch.inference_mode()
def test_cuda_warpdrive_matches_packed_qk_bits_and_launches_one_kernel(
  tokens, run_attention, tmp_path
):
  device = torch.device("cuda", torch.cuda.current_device())
  require_spark_fusions({"qk-warpdrive"}, device)
  gen = torch.Generator(device=device).manual_seed(843203)

  def normal(*shape):
    return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=gen)

  # Unequal per-channel and per-token magnitudes stress the RMS sum order.
  qkv = normal(1, tokens, 3, 18, 256)
  qkv.mul_(2.0 ** (torch.arange(256, device=device) % 17 - 8))
  qkv.mul_(2.0 ** (torch.arange(tokens, device=device).view(1, -1, 1, 1, 1) % 9 - 4))
  pipe, attention = attention_pipeline(qkv)
  pipe.conditional_transformer.compile_pointwise()
  for norm in (attention.norm_q, attention.norm_k):
    norm.weight.copy_(normal(256))
    norm.weight[128:132] = norm.weight[:4]
  angles = torch.randn((1, tokens, 128), device=device, generator=gen)
  angles[:, 1:3, :4] = math.pi / 4
  angles = angles.repeat(1, 1, 2)
  cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
  qkv[:, 0, :2].zero_()
  qkv[:, 1:3, :2, :, 128:132] = qkv[:, 1:3, :2, :, :4]
  near = qkv[:, 2, :2, :, 128:132]
  near.copy_(torch.nextafter(near, torch.full_like(near, torch.inf)))

  assert activate_spark_fusions(pipe, {"qk"}) == {"qk": 1}
  expected_q, expected_k, expected_v = run_attention(attention, cos, sin)
  assert torch.count_nonzero(expected_q[0, :, 1, :4]) == 0
  assert torch.count_nonzero(expected_k[0, :, 1, :4]) == 0
  assert activate_spark_fusions(pipe, {"qk-warpdrive"}) == {"qk-warpdrive": 1}
  run_attention(attention, cos, sin)  # Compile before capturing actual device events.
  with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CUDA]
  ) as prof:
    q, k, v = run_attention(attention, cos, sin)
  trace = tmp_path / "attention.json"
  prof.export_chrome_trace(str(trace))
  events = json.loads(trace.read_text())["traceEvents"]
  kernels = [e["name"] for e in events if e.get("cat") == "kernel" and e["ph"] == "X"]
  assert len(kernels) == 1 and kernels[0].startswith(
    "ideogram4_warpdrive_qk_strict_"
  ), kernels
  for name, actual, expected in (("Q", q, expected_q), ("K", k, expected_k)):
    assert actual.shape == expected.shape == (1, 18, tokens, 256), name
    assert actual.dtype == expected.dtype == torch.bfloat16, name
    assert actual.stride() == expected.stride() == (tokens * 4608, 256, 4608, 1), name
    if torch.cuda.get_device_capability(device) == (12, 1):
      assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), name
    else:
      # On SM100 about 1 in 10^6 Q values round up to two BF16 steps apart.
      torch.testing.assert_close(
        actual,
        expected,
        rtol=1.6e-2,
        atol=1e-4,
        msg=lambda detail: f"{name}: {detail}",
      )
  source_v = qkv.select(2, 2).transpose(1, 2)
  assert v.data_ptr() == expected_v.data_ptr() == source_v.data_ptr()
  assert v.stride() == expected_v.stride() == source_v.stride()
  assert len({t.untyped_storage().data_ptr() for t in (q, k, v)}) == 3


@pytest.mark.parametrize(
  "compiler_mode",
  ["disabled-at-activation", "force-eager", "forced-backend", "config-disable"],
)
@torch.inference_mode()
def test_compiler_fallback(spark_on_cpu, run_attention, monkeypatch, compiler_mode):
  import torch._dynamo.config as config

  monkeypatch.setattr(torch, "compile", spark_on_cpu.real_compile)
  pipe, attn, cos, sin = cpu_attention()
  attn.qkv.qkv.zero_()
  for norm in (attn.norm_q, attn.norm_k):
    norm.weight.fill_(1)
    norm.weight[0] = -1
  sin.fill_(1)
  if compiler_mode == "disabled-at-activation":
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")
  activate_spark_fusions(pipe, {"qk-warpdrive"})
  if compiler_mode == "disabled-at-activation":
    # The unwrapped eager callable survives later environment changes.
    monkeypatch.delenv("TORCHDYNAMO_DISABLE")
    mode = nullcontext()
  elif compiler_mode == "config-disable":
    mode = config.patch(disable=True)
  elif compiler_mode == "forced-backend":
    mode = torch.compiler.set_stance("default", force_backend="eager")
  else:
    mode = torch.compiler.set_stance("force_eager")
  with mode:
    q, k, _ = run_attention(attn, cos, sin)
  spark_on_cpu.compile.assert_not_called()
  assert (
    q[0, 0, 0, 0].view(torch.int16).item()
    == k[0, 0, 0, 0].view(torch.int16).item()
    == -32768
  )


@pytest.mark.skipif(
  os.getenv("IDEOGRAM_TEST_WARPDRIVE_QK_GPU") != "1", reason="Reserved SM90+ GPU only"
)
@pytest.mark.parametrize("bypass", ["disable-at-activation", "runtime-force-eager"])
@torch.inference_mode()
def test_cuda_compile_bypass_matches_packed_bits(bypass, monkeypatch, run_attention):
  device = torch.device("cuda", torch.cuda.current_device())
  tokens = 1300
  qkv = torch.zeros((1, tokens, 3, 18, 256), dtype=torch.bfloat16, device=device)
  pipe, attn = attention_pipeline(qkv)
  cos = torch.ones((1, tokens, 256), dtype=torch.bfloat16, device=device)
  sin = cos.clone()
  for norm in (attn.norm_q, attn.norm_k):
    norm.weight.fill_(1)
    norm.weight[0] = -1
  out = []
  for route in ("qk", "qk-warpdrive"):
    with monkeypatch.context() as mp:
      if bypass == "disable-at-activation":
        mp.setenv("TORCHDYNAMO_DISABLE", "1")
      activate_spark_fusions(pipe, {route})
    with (
      torch.compiler.set_stance("force_eager")
      if bypass == "runtime-force-eager"
      else nullcontext()
    ):
      # On this fixture an actual custom launch flips this sign; the default-mode
      # tests independently require the named kernel and bit equality on both shapes.
      out.append(run_attention(attn, cos, sin))
  for q_or_k, ref in zip(out[1][:2], out[0][:2], strict=True):
    assert ref[0, 0, 0, 0].view(torch.int16).item() == -32768
    assert q_or_k.stride() == ref.stride() and torch.equal(
      q_or_k.view(torch.int16), ref.view(torch.int16)
    )
  assert out[0][2].data_ptr() == out[1][2].data_ptr() == qkv.select(2, 2).data_ptr()
