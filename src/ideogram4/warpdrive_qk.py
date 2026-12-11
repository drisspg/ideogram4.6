"""Select the strict packed Q/K kernel without importing its optional toolchain."""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Callable
from functools import cache
from importlib.metadata import Distribution, PackageNotFoundError, distribution
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from types import MethodType

import torch
from torch import Tensor, nn
from torch.nn.modules import module as nn_module
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from ideogram4.checkpoint_fp8 import FLEX_TORCH_REVISION
from ideogram4.cuda_support import gpu_arch
from ideogram4.modeling_ideogram4_6 import (
  _NATIVE_ATTENTION_FORWARD,
  _NATIVE_RMS_NORM_FORWARD,
  _apply_rotary_pos_emb,
  _tensor_has_names,
  Ideogram4_6Attention,
  Ideogram4_6RMSNorm,
)

logger = logging.getLogger(__name__)

_ATEN = ("2.12.0+cu130", "7661cd9c6b841b62b7f411aa52ec51f05457263b", "13.0")
_FLEX_NIGHTLY = ("2.17.0.dev20261209+cu132", FLEX_TORCH_REVISION, "13.2")
_ATTN_GYM_REVISION = "12487231bc227c5c38f2f1faeeeec8541e35bb3f"
_PACKAGES = (
  ("attn-gym", "0.0.22.dev16+g12487231b"),
  ("nvidia-cutlass-dsl", "4.8.1"),
  ("nvidia-cutlass-dsl-libs-cu13", "4.8.1"),
  ("nvidia-cutlass-dsl-libs-core", "4.8.1"),
  ("apache-tvm-ffi", "0.1.16"),
)
_HEADS, _HEAD_DIM = 18, 256
WARPDRIVE_CAPABILITY = (12, 1)
_EPS = 1e-5
_ALIGNMENT = 8  # one vector of four BF16 values
_CompiledQK = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], None]
# All other dimensions, dtypes and strides are fixed by the eligibility guards.
_launchable_shapes: dict[tuple[torch.device, int], bool] = {}
_launch_lock = Lock()


def _import_matches(installed: Distribution, module: str, init: str) -> bool:
  # Top-level lookup checks the active import path without loading the toolchain.
  try:
    spec = find_spec(module)
    return (
      spec is not None
      and spec.origin is not None
      and Path(spec.origin).resolve()
      == Path(str(installed.locate_file(init))).resolve()
    )
  except (ImportError, OSError, ValueError):
    return False


def _is_pinned_attn_gym(installed: Distribution) -> bool:
  # Check installation provenance and ordinary import shadowing, not local
  # modifications to the trusted installed package contents.
  try:
    source = json.loads(installed.read_text("direct_url.json") or "{}")
    if (
      source["url"].removesuffix(".git")
      != "https://github.com/meta-pytorch/attention-gym"
      or source["vcs_info"]["commit_id"] != _ATTN_GYM_REVISION
    ):
      return False
    return _import_matches(installed, "attn_gym", "attn_gym/__init__.py")
  except (AttributeError, KeyError, OSError, TypeError, ValueError):
    return False


@cache
def _package_problem() -> str | None:
  for package, required in _PACKAGES:
    try:
      installed = distribution(package)
    except PackageNotFoundError:
      return f"missing {package}=={required}; install the pinned WarpDrive dependencies"
    if installed.version != required:
      return f"requires {package}=={required}, found {installed.version}"
    if package == "attn-gym" and not _is_pinned_attn_gym(installed):
      return f"requires the pinned attn-gym Git revision {_ATTN_GYM_REVISION} without import shadowing"
    if package == "nvidia-cutlass-dsl-libs-core" and not _import_matches(
      installed, "cutlass", "nvidia_cutlass_dsl/dsl_packages/cutlass/__init__.py"
    ):
      return (
        "requires cutlass from the pinned CuTeDSL installation without import shadowing"
      )
    if package == "apache-tvm-ffi" and not _import_matches(
      installed, "tvm_ffi", "tvm_ffi/__init__.py"
    ):
      return (
        "requires tvm_ffi from the pinned TVM-FFI installation without import shadowing"
      )
  return None


def _torch_build() -> tuple[str, str | None, str | None]:
  return str(torch.__version__), torch.version.git_version, torch.version.cuda


def _runtime_problem() -> str | None:
  if sys.platform != "linux":
    return "requires Linux with NVIDIA CUDA SM121"
  if _torch_build() not in (_ATEN, _FLEX_NIGHTLY):
    torch_version, commit, cuda = _ATEN
    nightly, nightly_commit, nightly_cuda = _FLEX_NIGHTLY
    return (
      f"requires PyTorch {torch_version} (git revision {commit}, CUDA {cuda}) "
      f"or {nightly} (git revision {nightly_commit}, CUDA {nightly_cuda})"
    )
  return _package_problem()


def require_warpdrive_qk(device: torch.device) -> None:
  """Validate the device and pinned runtime after the FP8 fusion device check."""
  if not _supports_device(device):
    raise ValueError(
      "qk-warpdrive is bit-matched to packed Q/K only on SM121; use qk on this GPU."
    )
  if (problem := _runtime_problem()) is not None:
    raise ValueError(f"qk-warpdrive {problem}.")


def _plain_forward(module: nn.Module, native: Callable[..., Tensor]) -> bool:
  forward = module.forward
  return (
    # Tracing/offload may restore the original bound method on the instance.
    isinstance(forward, MethodType)
    and forward.__self__ is module
    and forward.__func__ is native
    and not (
      module.training
      or module._compiled_call_impl is not None
      or module._forward_pre_hooks
      or module._forward_hooks
      or module._backward_pre_hooks
      or module._backward_hooks
    )
  )


def _uses_native_norms(attention: Ideogram4_6Attention) -> bool:
  return (
    type(attention) is Ideogram4_6Attention
    and _plain_forward(attention, _NATIVE_ATTENTION_FORWARD)
    and not (
      nn_module._global_forward_pre_hooks
      or nn_module._global_forward_hooks
      or nn_module._global_backward_pre_hooks
      or nn_module._global_backward_hooks
    )
    and all(
      type(norm) is Ideogram4_6RMSNorm
      and _plain_forward(norm, _NATIVE_RMS_NORM_FORWARD)
      and norm.eps == _EPS
      and "weight" in norm._parameters
      for norm in (attention.norm_q, attention.norm_k)
    )
  )


def _regular_bf16(t: Tensor, device: torch.device) -> bool:
  return (
    type(t) in (Tensor, nn.Parameter)
    and t.device == device
    and t.dtype == torch.bfloat16
    and t.layout == torch.strided
    and not (t.is_nested or t.is_neg() or t.is_conj() or _tensor_has_names(t))
    and t.data_ptr() % _ALIGNMENT == 0
  )


def _packed_layout(
  qkv: Tensor, w_q: Tensor, w_k: Tensor, cos: Tensor, sin: Tensor
) -> bool:
  if qkv.ndim != 5 or qkv.shape[0] != 1 or qkv.shape[2:] != (3, _HEADS, _HEAD_DIM):
    return False
  tokens = qkv.size(1)
  width = _HEADS * _HEAD_DIM
  return (
    # Keep packed byte offsets representable in signed 32-bit index arithmetic.
    0 < qkv.numel() * qkv.element_size() <= 2**31 - 1
    and qkv.stride() == (tokens * 3 * width, 3 * width, width, _HEAD_DIM, 1)
    and all(w.shape == (_HEAD_DIM,) and w.stride() == (1,) for w in (w_q, w_k))
    and all(
      t.shape == (1, tokens, _HEAD_DIM)
      and t.stride() == (tokens * _HEAD_DIM, _HEAD_DIM, 1)
      for t in (cos, sin)
    )
  )


@cache
def _supports_device(device: torch.device) -> bool:
  # The kernel compiles and runs on SM100 (GB200), but its Q differs from
  # packed Q/K in the low bits there, so keep it to the validated SM121.
  return torch.cuda.get_device_capability(device) == WARPDRIVE_CAPABILITY


@cache
def _compiled_qk(arch: str) -> _CompiledQK:
  from ideogram4._warpdrive_qk_kernel import compile_qk

  return compile_qk(arch)


def _launch_qk(
  qkv: Tensor, w_q: Tensor, w_k: Tensor, cos: Tensor, sin: Tensor
) -> tuple[Tensor, Tensor]:
  compiled = _compiled_qk(gpu_arch(qkv.device))
  # Native Q and K have separate storage and token-major strides.
  q = torch.empty(
    (1, qkv.size(1), _HEADS, _HEAD_DIM), device=qkv.device, dtype=qkv.dtype
  )
  k = torch.empty_like(q)
  compiled(qkv[0], w_q, w_k, cos[0], sin[0], q[0], k[0])
  return q.transpose(1, 2), k.transpose(1, 2)


def _try_launch_qk(
  qkv: Tensor,
  w_q: Tensor,
  w_k: Tensor,
  cos: Tensor,
  sin: Tensor,
) -> tuple[Tensor, Tensor] | None:
  key = (qkv.device, qkv.size(1))
  checked = _launchable_shapes.get(key)
  if checked is not None:
    return _launch_qk(qkv, w_q, w_k, cos, sin) if checked else None
  if torch.cuda.is_current_stream_capturing():
    return None  # Do not initialize the kernel during capture.

  with _launch_lock:
    checked = _launchable_shapes.get(key)
    if checked is not None:
      return _launch_qk(qkv, w_q, w_k, cos, sin) if checked else None
    try:
      candidate = _launch_qk(qkv, w_q, w_k, cos, sin)
    except torch.OutOfMemoryError:
      raise
    except Exception:
      logger.warning(
        "WarpDrive Q/K unavailable for %s; using packed Q/K", key, exc_info=True
      )
      _launchable_shapes[key] = False
      return None

    _launchable_shapes[key] = True
    return candidate


def maybe_warpdrive_qk(
  attention: Ideogram4_6Attention, qkv: Tensor, cos: Tensor, sin: Tensor
) -> tuple[Tensor, Tensor] | None:
  """Try the fused launch after the model has selected the canonical packed rotary."""
  if (
    type(qkv) not in (Tensor, nn.Parameter)
    or not qkv.is_cuda
    or not torch.is_inference_mode_enabled()
    or torch.is_autocast_enabled("cuda")
    or is_in_torch_dispatch_mode()
    or torch._C._is_torch_function_mode_enabled()
    or torch._C._are_functorch_transforms_active()
    or not _uses_native_norms(attention)
  ):
    return None
  device = qkv.device
  w_q, w_k = attention.norm_q.weight, attention.norm_k.weight
  if (
    not all(_regular_bf16(t, device) for t in (qkv, w_q, w_k, cos, sin))
    or not _packed_layout(qkv, w_q, w_k, cos, sin)
    or _runtime_problem() is not None
    or not _supports_device(device)
  ):
    return None

  # The stable Inductor rotary implements negation as +0 minus x. Eager
  # negation has a different zero sign, including when a stance bypasses it.
  from torch._dynamo import config, eval_frame

  stance = eval_frame._stance
  if (
    attention.packed_qk_rotary is _apply_rotary_pos_emb
    or config.disable
    or stance.stance != "default"
    or stance.backend is not None
    or stance.skip_guard_eval_unsafe
  ):
    return None

  with torch.cuda.device(device):
    return _try_launch_qk(qkv, w_q, w_k, cos, sin)
