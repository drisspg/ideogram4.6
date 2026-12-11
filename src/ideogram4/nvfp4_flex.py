"""Optional SM100+ NVFP4 FlexGEMM with the native path's BF16 rounding order."""

from collections.abc import Callable
from functools import cache
from importlib.util import find_spec

import torch
import torch.nn.functional as F

from ideogram4.checkpoint_fp8 import _has_flex_build
from ideogram4.cuda_support import BLOCK_SCALED_CAPABILITY, has_capability

NVFP4FlexGemm = Callable[
  [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
  torch.Tensor,
]


def supports_nvfp4_flex_shape(rows: int, k: int, n: int) -> bool:
  # Dynamo specializes zero and one even when the row dimension is dynamic.
  return rows > 1 and (k, n) in {
    (4608, 4608),
    (4608, 12288),
    (4608, 13824),
    (12288, 4608),
  }


@cache
def nvfp4_flex_backend(device: torch.device) -> NVFP4FlexGemm | None:
  """Return the fused projection for the verified nightly on SM100+, or None.

  The caller supplies row-major packed A and transposed packed B, their native
  swizzled E4M3 block scales, and two FP32 scalar tensors. The returned BF16
  tensor already includes both tensor scales. Call only on supported shapes.
  """
  if (
    device.type != "cuda"
    or not _has_flex_build()
    or find_spec("torch._higher_order_ops.inline_asm_elementwise") is None
    or not torch.cuda.is_available()
    or not has_capability(device, BLOCK_SCALED_CAPABILITY)
  ):
    return None

  from torch._higher_order_ops.flex_gemm import flex_gemm  # type: ignore[import-not-found]
  from torch._higher_order_ops.inline_asm_elementwise import inline_asm_elementwise  # type: ignore[import-not-found]

  def scaled(
    a: torch.Tensor,
    b: torch.Tensor,
    block_a: torch.Tensor,
    block_b: torch.Tensor,
    global_a: torch.Tensor,
    global_b: torch.Tensor,
  ) -> torch.Tensor:
    if not torch.compiler.is_compiling():
      raise RuntimeError(
        "NVFP4 FlexGEMM requires compilation to round and scale the accumulator"
      )

    def epilogue(acc: torch.Tensor) -> torch.Tensor:
      # Flex lowers ordinary BF16 casts to FP32 compute types. Make the native
      # GEMM's BF16 rounding explicit before the two sequential FP32 scales.
      rounded = inline_asm_elementwise(
        acc,
        asm_str="{ .reg .b16 tmp; cvt.rn.bf16.f32 tmp, $1; cvt.f32.bf16 $0, tmp; }",
        constraints="=f,f",
        dtype=torch.float32,
      )
      # Multiplying the two scales first can underflow and erase nonzero BF16 outputs.
      return ((rounded * global_a) * global_b).to(torch.bfloat16)

    return flex_gemm(
      F.scaled_mm,  # type: ignore[attr-defined]
      (a, b, block_a, block_b),
      epilogue,
      gemm_kwargs={
        "scale_recipe_a": F.ScalingType.BlockWise1x16,  # type: ignore[attr-defined]
        "scale_recipe_b": F.ScalingType.BlockWise1x16,  # type: ignore[attr-defined]
        "swizzle_a": F.SwizzleType.SWIZZLE_32_4_4,  # type: ignore[attr-defined]
        "swizzle_b": F.SwizzleType.SWIZZLE_32_4_4,  # type: ignore[attr-defined]
        "output_dtype": torch.float32,
      },
      kernel_options={"backend": "QUACK", "fast_math": False},
    )

  compiled = torch.compile(scaled, fullgraph=True, dynamic=False)

  def project(
    a: torch.Tensor,
    b: torch.Tensor,
    block_a: torch.Tensor,
    block_b: torch.Tensor,
    global_a: torch.Tensor,
    global_b: torch.Tensor,
  ) -> torch.Tensor:
    # Only M and its swizzled scale extent vary; K and N stay specialized.
    torch._dynamo.mark_dynamic(a, 0)
    torch._dynamo.mark_dynamic(block_a, 0)
    return compiled(a, b, block_a, block_b, global_a, global_b)

  return project
