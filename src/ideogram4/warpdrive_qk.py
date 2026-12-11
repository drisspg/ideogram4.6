"""Select the strict packed Q/K kernel without importing its optional toolchain."""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Callable
from contextvars import ContextVar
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
_EPS = 1e-5
# Stable has no first-use comparison; retain its two verified lengths.
_STABLE_TOKENS = frozenset({1300, 6432})
_ALIGNMENT = 8  # one vector of four BF16 values
_CompiledQK = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], None]
_warmed_devices: set[torch.device] = set()
# All other dimensions, dtypes and strides are fixed by the eligibility guards.
_nightly_checked: dict[tuple[torch.device, int], bool] = {}
_nightly_check_lock = Lock()
_checking_packed = ContextVar("checking_packed", default=False)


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


def require_warpdrive_qk() -> None:
  """Validate the pinned runtime after the Spark device check."""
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
    and (_torch_build() == _FLEX_NIGHTLY or tokens in _STABLE_TOKENS)
    and qkv.stride() == (tokens * 3 * width, 3 * width, width, _HEAD_DIM, 1)
    and all(w.shape == (_HEAD_DIM,) and w.stride() == (1,) for w in (w_q, w_k))
    and all(
      t.shape == (1, tokens, _HEAD_DIM)
      and t.stride() == (tokens * _HEAD_DIM, _HEAD_DIM, 1)
      for t in (cos, sin)
    )
  )


@cache
def _is_sm121(device: torch.device) -> bool:
  return torch.cuda.get_device_capability(device) == (12, 1)


@cache
def _compiled_qk() -> _CompiledQK:
  from ideogram4._warpdrive_qk_kernel import compile_qk

  return compile_qk()


def _launch_qk(
  qkv: Tensor, w_q: Tensor, w_k: Tensor, cos: Tensor, sin: Tensor
) -> tuple[Tensor, Tensor]:
  compiled = _compiled_qk()
  # Native Q and K have separate storage and token-major strides.
  q = torch.empty(
    (1, qkv.size(1), _HEADS, _HEAD_DIM), device=qkv.device, dtype=qkv.dtype
  )
  k = torch.empty_like(q)
  compiled(qkv[0], w_q, w_k, cos[0], sin[0], q[0], k[0])
  _warmed_devices.add(qkv.device)
  return q.transpose(1, 2), k.transpose(1, 2)


def _nightly_qk(
  attention: Ideogram4_6Attention,
  qkv: Tensor,
  w_q: Tensor,
  w_k: Tensor,
  cos: Tensor,
  sin: Tensor,
) -> tuple[Tensor, Tensor] | None:
  key = (qkv.device, qkv.size(1))
  checked = _nightly_checked.get(key)
  if checked is not None:
    return _launch_qk(qkv, w_q, w_k, cos, sin) if checked else None
  if torch.cuda.is_current_stream_capturing():
    return None  # No compilation or host-side comparison inside capture.

  with _nightly_check_lock:
    checked = _nightly_checked.get(key)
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
      _nightly_checked[key] = False
      return None

    # Reenter the real packed route with only WarpDrive bypassed.
    token = _checking_packed.set(True)
    try:
      packed = attention._normalize_and_rotate(qkv, cos, sin)
    finally:
      _checking_packed.reset(token)
    checked = all(
      torch.equal(actual.view(torch.int16), expected.view(torch.int16))
      for actual, expected in zip(candidate, packed, strict=True)
    )
    _nightly_checked[key] = checked
    if not checked:
      logger.warning("WarpDrive Q/K bitwise mismatch for %s; using packed Q/K", key)
      return packed
    logger.info(
      "WarpDrive Q/K active on %s for %d tokens: first edit input matched packed Q/K bitwise",
      *key,
    )
    return candidate


def maybe_warpdrive_qk(
  attention: Ideogram4_6Attention, qkv: Tensor, cos: Tensor, sin: Tensor
) -> tuple[Tensor, Tensor] | None:
  """Try the fused launch after the model has selected the canonical packed rotary."""
  if (
    _checking_packed.get()
    or type(qkv) not in (Tensor, nn.Parameter)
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
    or not _is_sm121(device)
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
    if _torch_build() == _FLEX_NIGHTLY:
      return _nightly_qk(attention, qkv, w_q, w_k, cos, sin)
    if device not in _warmed_devices and torch.cuda.is_current_stream_capturing():
      return None  # compile and load the module on this device outside capture
    return _launch_qk(qkv, w_q, w_k, cos, sin)
