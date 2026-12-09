import torch

from ideogram4.modeling_ideogram4_6 import Ideogram4_6Attention


def test_packed_segments_match_independent_unmasked_attention():
  torch.manual_seed(9)
  attention = Ideogram4_6Attention(32, 4).eval()
  x = torch.randn(1, 9, 32)
  angles = torch.randn(1, 9, 8)
  cos, sin = angles.cos(), angles.sin()
  segments = torch.tensor([[1, 1, 1, 1, 1, 2, 2, 2, 2]])

  with torch.inference_mode():
    packed = attention(x, segments, cos, sin)
    independent = torch.cat(
      [attention(x[:, s], None, cos[:, s], sin[:, s]) for s in (slice(5), slice(5, 9))],
      dim=1,
    )
  torch.testing.assert_close(packed, independent)
