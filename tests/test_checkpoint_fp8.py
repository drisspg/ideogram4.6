import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ideogram4.checkpoint_fp8 import (
  enable_checkpoint_fp8_compute,
  pack_rows,
  pack_rows_eager,
)
from ideogram4.quantized_loading import Fp8Linear


def test_ordinary_weights_remain_native():
  layer = nn.Linear(64, 32, dtype=torch.bfloat16)
  model = nn.Sequential(layer)
  assert enable_checkpoint_fp8_compute(model) == 0
  assert model[0] is layer


@pytest.mark.parametrize(
  ("k", "n_scales", "error"),
  [
    (64, 1, "one FP32 scale per output row"),
    (63, 32, "divisible by 16"),
    (64, 32, "CUDA"),
  ],
)
def test_rejects_unsupported_checkpoint(k, n_scales, error):
  layer = Fp8Linear(k, 32, bias=False, compute_dtype=torch.bfloat16)
  layer.weight_scale = torch.ones(n_scales)
  model = nn.Sequential(layer)
  with pytest.raises(ValueError, match=error):
    enable_checkpoint_fp8_compute(model)
  assert model[0] is layer


@pytest.mark.parametrize(
  "device,k,strided,fused",
  [
    ("cpu", 128, False, False),
    ("cuda", 4608, False, True),
    ("cuda", 12288, False, True),
    ("cuda", 53248, False, False),
    ("cuda", 128, True, False),
  ],
)
def test_packed_rows_match_checkpoint_arithmetic(
  monkeypatch, device, k, strided, fused
):
  if device == "cuda" and (
    torch.version.cuda is None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (12, 1)
  ):
    pytest.skip("fused activation packing needs NVIDIA SM121")
  x = torch.randn(
    (19, k * (2 if strided else 1)), generator=torch.Generator().manual_seed(46)
  ).to(device, torch.bfloat16)
  if strided:
    x = x[:, ::2]
  x[0] = 0
  # Halfway between E4M3 codes; preserve round-to-nearest-even and signed zero.
  x[1] = 0
  x[1, :5] = x.new_tensor([448, 1.0625, 1.1875, -1.1875, -0.0])
  # An FP32 multiply by 1/448 and a correctly rounded division differ at 3.
  x[2].clamp_(-3, 3)
  x[2, 0] = -3
  x[3].fill_(torch.finfo(torch.bfloat16).tiny / 2)
  x[4].fill_(torch.finfo(torch.bfloat16).max)
  ref_q, ref_scale = pack_rows_eager(x)
  if device == "cuda":
    pytest.importorskip("triton")
    excluded = "checkpoint_fp8.pack_rows_eager" if fused else "rowwise_fp8.pack_rows"
    monkeypatch.setattr(
      f"ideogram4.{excluded}", lambda _: pytest.fail(f"unexpected {excluded}")
    )
  q, scale = pack_rows(x)
  assert q.shape == (32, k) and q.dtype == torch.float8_e4m3fn and q.is_contiguous()
  torch.testing.assert_close(
    q.view(torch.uint8), ref_q.view(torch.uint8), atol=0, rtol=0
  )
  torch.testing.assert_close(scale, ref_scale, atol=0, rtol=0)
  assert q[1, :5].view(torch.uint8).tolist() == [126, 56, 58, 186, 128]
  assert (scale[19:] == torch.finfo(torch.float32).tiny).all()
  assert not q[19:].view(torch.uint8).any()


def test_negative_view_uses_eager_pack(monkeypatch):
  storage = torch.tensor([[0.0, -1.0, 2.0, -4.0]], dtype=torch.bfloat16)
  rows = torch._neg_view(storage)
  assert rows.is_contiguous() and rows.is_neg()
  monkeypatch.setattr("ideogram4.checkpoint_fp8._supports_fused_pack", lambda _: True)
  monkeypatch.setitem(
    sys.modules,
    "ideogram4.rowwise_fp8",
    SimpleNamespace(pack_rows=lambda _: pytest.fail("unexpected fused pack")),
  )
  q, scale = pack_rows(rows)
  ref_q, ref_scale = pack_rows_eager(-storage)
  torch.testing.assert_close(q.view(torch.uint8), ref_q.view(torch.uint8))
  torch.testing.assert_close(scale, ref_scale, rtol=0, atol=0)


@torch.inference_mode()
def test_cuda_fp8_operands_and_dense_reference(monkeypatch):
  if (
    torch.version.cuda is None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() < (9, 0)
  ):
    pytest.skip("row-wise scaled_mm needs NVIDIA SM 9.0+")
  device = torch.device("cuda")
  k, n = 128, 64
  layer = Fp8Linear(k, n, bias=True, compute_dtype=torch.bfloat16).to(device)
  generator = torch.Generator().manual_seed(46)
  layer.weight.copy_(torch.randint(-8, 9, (n, k), generator=generator))
  layer.weight_scale.copy_(torch.linspace(0.013, 0.17, n))
  layer.bias.copy_(torch.linspace(-0.5, 0.5, n))
  model = nn.Sequential(layer)
  assert enable_checkpoint_fp8_compute(model) == 1

  # The row maxima are 7 * 2**i; E4M3 encodes every input exactly despite
  # the range across rows. Tensorwise quantization would lose the small rows.
  base = torch.randint(-7, 8, (2, 19, k), generator=generator).to(
    device, torch.bfloat16
  )
  base[..., 0] = 7
  base[:, 0] = 0
  x = base * (2.0 ** torch.arange(-9, 10, device=device))[None, :, None].bfloat16()
  dense_w = layer.weight.float().double() * layer.weight_scale.double()[:, None]
  reference_mm = x.double() @ dense_w.t()
  scaled_mm = torch._scaled_mm
  calls = []

  def record_mm(a, b, *, scale_a, scale_b, out_dtype, **kwargs):
    calls.append((a.dtype, b.dtype, out_dtype))
    assert b.data_ptr() == layer.weight.data_ptr()
    assert scale_b.data_ptr() == layer.weight_scale.data_ptr()
    assert scale_a.dtype == scale_b.dtype == torch.float32
    assert scale_a.shape == (a.size(0), 1) and scale_b.shape == (1, n)
    return scaled_mm(
      a, b, scale_a=scale_a, scale_b=scale_b, out_dtype=out_dtype, **kwargs
    )

  monkeypatch.setattr(torch, "_scaled_mm", record_mm)
  actual = model(x)
  assert calls == [(torch.float8_e4m3fn, torch.float8_e4m3fn, torch.bfloat16)]
  assert actual.dtype == torch.bfloat16 and actual.shape == (2, 19, n)
  expected = reference_mm.bfloat16() + layer.bias
  torch.testing.assert_close(actual, expected, rtol=0, atol=0)
  assert model(x[:, :0]).shape == (2, 0, n)
