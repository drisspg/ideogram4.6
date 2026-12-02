"""Tests for choosing which layers load as bnb 4-bit. No GPU needed: swapping only builds modules."""

from __future__ import annotations

import bitsandbytes as bnb
import torch
import torch.nn as nn

from ideogram4.quantized_loading import swap_linears_to_bnb4bit


class _Block(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.adaln_modulation = nn.Linear(4, 8)
    self.ff = nn.Linear(4, 4, bias=False)


class _Model(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.layers = nn.ModuleList([_Block(), _Block()])
    self.final = nn.Linear(4, 2)


def _quant_state_keys(*names: str) -> dict[str, torch.Tensor]:
  return {
    f"{n}.weight.quant_state.bitsandbytes__nf4": torch.zeros(1, dtype=torch.uint8)
    for n in names
  }


def _linear4bit_names(model: nn.Module) -> set[str]:
  return {name for name, m in model.named_modules() if isinstance(m, bnb.nn.Linear4bit)}


def test_swaps_every_linear_of_a_fully_quantized_checkpoint() -> None:
  model = _Model()
  names = [
    "layers.0.adaln_modulation",
    "layers.0.ff",
    "layers.1.adaln_modulation",
    "layers.1.ff",
    "final",
  ]
  swap_linears_to_bnb4bit(
    model, _quant_state_keys(*names), compute_dtype=torch.bfloat16
  )
  assert _linear4bit_names(model) == set(names)


def test_keeps_layers_without_a_quant_state_as_plain_linear() -> None:
  model = _Model()
  quantized = ["layers.0.ff", "layers.1.ff", "final"]
  swap_linears_to_bnb4bit(
    model, _quant_state_keys(*quantized), compute_dtype=torch.bfloat16
  )
  assert _linear4bit_names(model) == set(quantized)
  for i in range(2):
    kept = model.layers[i].adaln_modulation
    assert type(kept) is nn.Linear
    assert (kept.in_features, kept.out_features) == (4, 8)


def test_quant_state_of_another_type_does_not_swap() -> None:
  model = _Model()
  state_dict = {
    "final.weight.quant_state.bitsandbytes__fp4": torch.zeros(1, dtype=torch.uint8)
  }
  swap_linears_to_bnb4bit(model, state_dict, compute_dtype=torch.bfloat16)
  assert _linear4bit_names(model) == set()
