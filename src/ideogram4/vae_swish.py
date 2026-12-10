"""Fuse eager BF16 swish on SM121 when Inductor lacks strict pointwise math."""

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["size"])
def _swish_kernel(X, Y, size, BLOCK: tl.constexpr):
  offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
  x = tl.load(X + offset, offset < size, other=0).to(tl.float32)
  # Match ATen's expf and round-to-nearest FP32 reciprocal of 1 + expf(-x).
  sigmoid = libdevice.rcp_rn(1.0 + libdevice.exp(-x))
  rounded = sigmoid.to(tl.bfloat16).to(tl.float32)
  product = libdevice.mul_rn(x, rounded)
  tl.store(Y + offset, product.to(tl.bfloat16), offset < size)


def fused_bf16_swish(x: Tensor) -> Tensor:
  """Run swish on a contiguous CUDA BF16 activation without autograd."""
  out = torch.empty_like(x)
  size = x.numel()
  if size:
    block = 256
    with torch.cuda.device(x.device):
      _swish_kernel[(triton.cdiv(size, block),)](
        x, out, size, block, enable_reflect_ftz=False
      )
  return out
