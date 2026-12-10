import os

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from ideogram4.checkpoint_fp8 import enable_checkpoint_fp8_compute, pack_rows_eager
from ideogram4.norm_fp8_pack import maybe_pack_norm_fp8
from ideogram4.quantized_loading import Fp8Linear


@torch.inference_mode()
def test_pack_norm_fp8_falls_back_on_cpu():
  x = torch.zeros(2, 3, 4608, dtype=torch.bfloat16)
  weight = torch.ones(4608, dtype=torch.bfloat16)
  modulation = torch.ones(2, 1, 4608, dtype=torch.bfloat16)
  assert maybe_pack_norm_fp8(x, weight, modulation, 1e-5) is None


@pytest.mark.parametrize("fuse_rms_norm", [False, True], ids=["partial", "aten-replay"])
def test_pack_modulated_rows_compiles_offline_for_sm121(
  tmp_path, monkeypatch, fuse_rms_norm
):
  triton = pytest.importorskip("triton")
  from triton.backends.compiler import GPUTarget
  from triton.compiler import ASTSource

  from ideogram4.norm_fp8_pack import _pack_modulated_rows

  monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
  source = ASTSource(
    _pack_modulated_rows,
    signature={
      "X": "*bf16",
      "W": "*bf16",
      "MOD": "*bf16",
      "Q": "*fp8e4nv",
      "S": "*fp32",
      "M": "i32",
      "TOKENS": "i32",
      "BATCH_STRIDE": "i32",
      "TOKEN_STRIDE": "i32",
      "EPS": "fp32",
      "K": "constexpr",
      "BLOCK": "constexpr",
      "FUSED_RMS": "constexpr",
    },
    constexprs={"K": 4608, "BLOCK": 8192, "FUSED_RMS": fuse_rms_norm},
  )
  compiled = triton.compile(
    source, target=GPUTarget("cuda", 121, 32), options={"enable_fp_fusion": False}
  )
  assert compiled.asm["cubin"]
  ptx = compiled.asm["ptx"]
  assert "cvt.rn.satfinite.e4m3x2.f32" in ptx
  assert "mul.rn.bf16" in ptx or "cvt.rn.bf16" in ptx
  assert ("rsqrt.approx" in ptx) == fuse_rms_norm


@pytest.mark.skipif(
  os.environ.get("IDEOGRAM_TEST_NORM_FP8_GPU") != "1", reason="explicit SM121 test only"
)
@pytest.mark.parametrize(
  "fuse_rms_norm",
  [
    pytest.param(False, id="partial"),
    pytest.param(
      True,
      id="aten-replay",
      marks=pytest.mark.skipif(
        os.environ.get("IDEOGRAM_TEST_ATEN_NORM_FP8_GPU") != "1",
        reason="explicit stable ATen reduction replay test only",
      ),
    ),
  ],
)
@pytest.mark.parametrize(
  ("row_shape", "modulation_rows"),
  [((19,), (19,)), ((2, 9), (2, 1)), ((1, 6432), (1, 6432))],
  ids=["matrix", "samplewise-padded", "production-tokenwise"],
)
@torch.inference_mode()
def test_norm_fp8_matches_eager_pack_and_projection(
  row_shape, modulation_rows, fuse_rms_norm
):
  assert torch.version.cuda is not None and torch.cuda.is_available()
  device = torch.device("cuda")
  assert torch.cuda.get_device_capability(device) == (12, 1)
  k, n = 4608, 64
  generator = torch.Generator(device=device).manual_seed(61)
  x = torch.randn((*row_shape, k), device=device, generator=generator).bfloat16()
  x.view(-1, k)[0].zero_()
  weight = torch.randn(k, device=device, generator=generator).bfloat16()
  # The denoiser's factors are BF16 after adding 1, and may come from a chunk.
  modulation = (
    1.0
    + torch.randn(
      (*modulation_rows, 2 * k), device=device, generator=generator
    ).bfloat16()
  )[..., :k]
  eps = 1e-5
  eager = F.rms_norm(x, weight.shape, weight, eps) * modulation
  m = eager.numel() // k
  ref_q, ref_scale = pack_rows_eager(eager.view(-1, k))

  assert (
    maybe_pack_norm_fp8(
      x, weight, modulation, eps, tensorwise=True, fuse_rms_norm=fuse_rms_norm
    )
    is None
  )
  assert (
    maybe_pack_norm_fp8(x, weight.float(), modulation, eps, fuse_rms_norm=fuse_rms_norm)
    is None
  )
  actual = maybe_pack_norm_fp8(x, weight, modulation, eps, fuse_rms_norm=fuse_rms_norm)
  assert actual is not None
  q, scale = actual
  assert q.dtype == torch.float8_e4m3fn and q.stride() == (k, 1)
  assert scale.dtype == torch.float32 and scale.stride() == (1, 1)
  assert q.shape == (m + (-m % 16), k) and scale.shape == (q.size(0), 1)
  assert not q[0].view(torch.uint8).bitwise_and(0x7F).any()
  assert not q[m:].view(torch.uint8).any()
  assert (scale[m:] == torch.finfo(torch.float32).tiny).all()
  torch.testing.assert_close(
    q.view(torch.uint8), ref_q.view(torch.uint8), atol=0, rtol=0
  )
  torch.testing.assert_close(scale, ref_scale, atol=0, rtol=0)

  layer = Fp8Linear(k, n, bias=True, compute_dtype=torch.bfloat16).to(device)
  layer.weight.copy_(torch.randint(-8, 9, (n, k), device=device, generator=generator))
  layer.weight_scale.copy_(torch.linspace(0.013, 0.17, n, device=device))
  layer.bias.copy_(torch.linspace(-0.5, 0.5, n, device=device))
  model = nn.Sequential(layer)
  assert enable_checkpoint_fp8_compute(model) == 1
  projected = model[0].forward_packed(q, scale, x.shape[:-1])
  torch.testing.assert_close(projected, model(eager), atol=0, rtol=0)
