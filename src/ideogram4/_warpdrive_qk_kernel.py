"""SM90+ Q/K preprocessing with ATen's reduction and BF16 rounding order."""

from types import SimpleNamespace
from typing import TYPE_CHECKING

import cutlass  # type: ignore[import-not-found, import-untyped]
from attn_gym.warpdrive import Local, WarpSpecialized, role  # type: ignore[import-not-found, import-untyped]
from attn_gym.warpdrive.cache import make_fake_compact_tensor  # type: ignore[import-not-found, import-untyped]
from attn_gym.warpdrive.compat import COMPILE_OPTIONS  # type: ignore[import-not-found, import-untyped]
from cutlass import BFloat16, Float32, cute  # type: ignore[import-not-found, import-untyped]

from ideogram4.warpdrive_qk import _ALIGNMENT, _EPS, _HEAD_DIM, _HEADS

if TYPE_CHECKING:
  from ideogram4.warpdrive_qk import _CompiledQK

_NAME = "ideogram4_warpdrive_qk_strict"
_ROWS_PER_ROLE = 2


class WeightedQKRope(WarpSpecialized):
  """Each CTA normalizes and rotates two Q rows and two K rows, one per warp."""

  @cute.jit
  def apply_row(
    self,
    ctx,
    weight: cute.Tensor,
    out: cute.Tensor,
    which: cutlass.Constexpr,
    local: Local,
  ):
    block, _, _ = cute.arch.block_idx()
    row = block * _ROWS_PER_ROLE + local.warp
    token, head = row // _HEADS, row % _HEADS
    lane = local.lane
    x = ctx.qkv[token, which, head, None]
    y = out[token, head, None]
    cos = ctx.cos[token, None]
    sin = ctx.sin[token, None]

    # Lane i owns both vec4 fragments at 4i and 128 + 4i, the two
    # nonempty virtual ATen warps. Keep their FP32 FMA chains separate.
    lo = cute.local_tile(x, (4,), (lane,)).load().to(Float32)
    hi = cute.local_tile(x, (4,), (32 + lane,)).load().to(Float32)
    lo_sq = Float32(0)
    hi_sq = Float32(0)
    for i in cutlass.range_constexpr(4):
      lo_sq = cute.math.fma(lo[i], lo[i], lo_sq)  # type: ignore[attr-defined]
      hi_sq = cute.math.fma(hi[i], hi[i], hi_sq)  # type: ignore[attr-defined]
    for i in cutlass.range_constexpr(5):
      lo_sq = lo_sq + cute.arch.shuffle_sync_bfly(lo_sq, 16 >> i)
      hi_sq = hi_sq + cute.arch.shuffle_sync_bfly(hi_sq, 16 >> i)
    # Only the lane-0 result is used by ATen; the other virtual warps add +0.
    total = cute.arch.shuffle_sync(lo_sq + hi_sq, 0)
    rstd = cute.math.rsqrt(total * (1.0 / _HEAD_DIM) + _EPS, approx=True)  # type: ignore[attr-defined]

    w_lo = cute.local_tile(weight, (4,), (lane,)).load().to(Float32)
    w_hi = cute.local_tile(weight, (4,), (32 + lane,)).load().to(Float32)
    q_lo = ((lo * rstd) * w_lo).to(BFloat16).to(Float32)
    q_hi = ((hi * rstd) * w_hi).to(BFloat16).to(Float32)
    cos_lo = cute.local_tile(cos, (4,), (lane,)).load().to(Float32)
    cos_hi = cute.local_tile(cos, (4,), (32 + lane,)).load().to(Float32)
    sin_lo = cute.local_tile(sin, (4,), (lane,)).load().to(Float32)
    sin_hi = cute.local_tile(sin, (4,), (32 + lane,)).load().to(Float32)
    # Pinned Inductor lowers the rotated-half negation to +0 minus x, not a sign flip.
    rotated_hi = cute.zeros_like(q_hi) - q_hi
    # Rotary products round independently to BF16 before addition.
    y_lo = (q_lo * cos_lo).to(BFloat16).to(Float32) + (rotated_hi * sin_lo).to(
      BFloat16
    ).to(Float32)
    y_hi = (q_hi * cos_hi).to(BFloat16).to(Float32) + (q_lo * sin_hi).to(BFloat16).to(
      Float32
    )
    cute.local_tile(y, (4,), (lane,)).store(y_lo.to(BFloat16))
    cute.local_tile(y, (4,), (32 + lane,)).store(y_hi.to(BFloat16))

  @role(warps=range(_ROWS_PER_ROLE))
  @cute.jit
  def query(self, ctx, local: Local):
    self.apply_row(ctx, ctx.w_q, ctx.q, 0, local)

  @role(warps=range(_ROWS_PER_ROLE, 2 * _ROWS_PER_ROLE))
  @cute.jit
  def key(self, ctx, local: Local):
    self.apply_row(ctx, ctx.w_k, ctx.k, 1, local)

  @cute.kernel
  def kernel(
    self,
    qkv: cute.Tensor,
    w_q: cute.Tensor,
    w_k: cute.Tensor,
    cos: cute.Tensor,
    sin: cute.Tensor,
    q: cute.Tensor,
    k: cute.Tensor,
  ):
    self.begin_roles()
    ctx = SimpleNamespace(qkv=qkv, w_q=w_q, w_k=w_k, cos=cos, sin=sin, q=q, k=k)
    # Both roles read immutable inputs and write independent outputs.
    self.run_roles(ctx, entry_sync=False)

  @cute.jit
  def __call__(
    self,
    qkv: cute.Tensor,
    w_q: cute.Tensor,
    w_k: cute.Tensor,
    cos: cute.Tensor,
    sin: cute.Tensor,
    q: cute.Tensor,
    k: cute.Tensor,
    stream,
  ):
    self.kernel.set_name_prefix(_NAME)
    blocks = qkv.shape[0] * (_HEADS // _ROWS_PER_ROLE)  # type: ignore[index]
    self.kernel(qkv, w_q, w_k, cos, sin, q, k).launch(
      **self.launch_config(grid=(blocks, 1, 1)),
      stream=stream,
    )


def compile_qk(arch: str, *, no_jit_engine: bool = False) -> "_CompiledQK":
  """Compile the shared TVM-FFI signature for the current CUDA stream on `arch`."""
  tokens = cute.sym_int()
  qkv = (tokens, 3, _HEADS, _HEAD_DIM)
  weight = (_HEAD_DIM,)
  rotary = (tokens, _HEAD_DIM)
  out = (tokens, _HEADS, _HEAD_DIM)
  signature = tuple(
    make_fake_compact_tensor(BFloat16, shape, assumed_align=_ALIGNMENT)
    for shape in (qkv, weight, weight, rotary, rotary, out, out)
  )
  op = WeightedQKRope()
  op.__call__.set_name_prefix(_NAME)
  stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
  # ptxas may otherwise contract even PTX that materializes both BF16 products.
  compile_fn = cute.compile[
    (
      cute.EnableTVMFFI,
      cute.GPUArch(arch),
      cute.PtxasOptions("--fmad=false"),
      *COMPILE_OPTIONS,
    )
  ]
  return compile_fn(op, *signature, stream, no_jit_engine=no_jit_engine)
