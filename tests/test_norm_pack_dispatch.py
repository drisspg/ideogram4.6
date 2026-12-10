import pytest
import torch
import torch.nn.functional as F
from torch import nn

from ideogram4 import checkpoint_fp8 as fp8, norm_fp8_pack
from ideogram4.modeling_ideogram4_6 import Ideogram4_6TransformerBlock


def checkpoint_linear(layer: nn.Linear) -> nn.Module:
  # Supply checkpoint buffers directly so the CPU test exercises the real dispatcher.
  converted = fp8._CheckpointFP8Linear.__new__(fp8._CheckpointFP8Linear)
  nn.Module.__init__(converted)
  converted.in_features = layer.in_features
  converted.out_features = layer.out_features
  converted.backend = "torch"
  weight = layer.weight.float()
  scale = weight.abs().amax(dim=1).div(448)
  converted.register_buffer("weight", (weight / scale[:, None]).to(torch.float8_e4m3fn))
  converted.register_buffer("weight_scale", scale)
  converted.register_buffer("bias", None)
  return converted


@pytest.mark.parametrize("fallback", [False, True], ids=["packed", "unsupported-input"])
@torch.inference_mode()
def test_norm_pack_feeds_qkv_and_shared_mlp_inputs(
  monkeypatch: pytest.MonkeyPatch, fallback: bool
) -> None:
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(42)
    block = Ideogram4_6TransformerBlock(16, 32, 2, 0.125, 8).bfloat16()
    block.attention_norm1.weight.uniform_(0.5, 1.5)
    block.ffn_norm1.weight.uniform_(0.5, 1.5)
    block.attention.qkv = checkpoint_linear(block.attention.qkv)
    block.feed_forward.w1 = checkpoint_linear(block.feed_forward.w1)
    block.feed_forward.w3 = checkpoint_linear(block.feed_forward.w3)
    x = torch.randn((2, 19, 16), dtype=torch.bfloat16)
    adaln = torch.randn((2, 1, 8), dtype=torch.bfloat16)
  cos = torch.ones((2, 19, 8), dtype=torch.bfloat16)
  sin = torch.zeros_like(cos)
  segments = torch.arange(19).expand(2, -1) // 7
  projection_rows = []
  raw_pack_calls = []
  norm_pack_calls = []
  eager_norm_calls = []
  pack_rows = fp8.pack_rows

  def scaled_mm(a, b, *, scale_a, scale_b, out_dtype, use_fast_accum):
    projection_rows.append((a, scale_a))
    return ((a.float() @ b.float()) * scale_a * scale_b).to(out_dtype)

  def raw_pack(rows):
    raw_pack_calls.append(rows)
    return pack_rows(rows)

  def norm_pack(x, weight, modulation, eps):
    norm_pack_calls.append(weight)
    if fallback:
      return None
    modulated = F.rms_norm(x, weight.shape, weight, eps) * modulation
    return fp8.pack_rows_eager(modulated.flatten(0, -2))

  monkeypatch.setattr(torch, "_scaled_mm", scaled_mm)
  monkeypatch.setattr(fp8, "pack_rows", raw_pack)
  monkeypatch.setattr(norm_fp8_pack, "maybe_pack_norm_fp8", norm_pack)
  for norm in (block.attention_norm1, block.ffn_norm1):
    norm.register_forward_hook(lambda norm, args, output: eager_norm_calls.append(norm))

  expected = block(x, segments, cos, sin, adaln)
  assert not norm_pack_calls
  assert len(raw_pack_calls) == 3
  assert eager_norm_calls == [block.attention_norm1, block.ffn_norm1]
  expected_projection_rows = projection_rows.copy()
  projection_rows.clear()
  raw_pack_calls.clear()
  eager_norm_calls.clear()

  assert fp8.enable_norm_pack(nn.Sequential(block)) == 2
  actual = block(x, segments, cos, sin, adaln)
  torch.testing.assert_close(actual, expected, rtol=0, atol=0)
  assert norm_pack_calls[0] is block.attention_norm1.weight
  assert norm_pack_calls[1] is block.ffn_norm1.weight
  assert len(norm_pack_calls) == 2
  assert len(projection_rows) == len(expected_projection_rows) == 3
  for (activation, scale), (expected_a, expected_s) in zip(
    projection_rows, expected_projection_rows, strict=True
  ):
    torch.testing.assert_close(
      activation.view(torch.uint8), expected_a.view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(scale, expected_s, rtol=0, atol=0)
  if fallback:
    assert len(raw_pack_calls) == 3
    assert eager_norm_calls == [block.attention_norm1, block.ffn_norm1]
  else:
    assert not raw_pack_calls and not eager_norm_calls
    assert projection_rows[1][0] is projection_rows[2][0]
    assert projection_rows[1][1] is projection_rows[2][1]


def test_norm_pack_requires_checkpoint_qkv_or_both_mlp_inputs() -> None:
  block = Ideogram4_6TransformerBlock(16, 32, 2, 1e-5, 8).bfloat16()
  assert fp8.enable_norm_pack(block) == 0
  block.feed_forward.w1 = checkpoint_linear(block.feed_forward.w1)
  assert fp8.enable_norm_pack(block) == 0
  block.attention.qkv = checkpoint_linear(block.attention.qkv)
  assert fp8.enable_norm_pack(block) == 1
  block.feed_forward.w3 = checkpoint_linear(block.feed_forward.w3)
  assert fp8.enable_norm_pack(block) == 2
  block.feed_forward.prepare_up_input = lambda x: x
  assert fp8.enable_norm_pack(block) == 1
