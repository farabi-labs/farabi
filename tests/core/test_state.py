"""Tests for CoreState container and recursive tensor operations."""

from __future__ import annotations

import torch

from farabi.core.state import CoreState


def test_core_state_mixed_nodes_memory_detach_slice_reset() -> None:
    k = torch.randn(2, 4, 8, requires_grad=True)
    v = torch.randn(2, 4, 8, requires_grad=True)
    recurrent = torch.randn(2, 8, 8, requires_grad=True)
    shared_alias = recurrent  # identical tensor should be counted once
    shared_view = k.view(2, 32)  # view sharing k's data_ptr should be counted once
    positions = torch.tensor([[0, 1], [0, 1]], dtype=torch.long)
    mask = torch.ones(2, 2, dtype=torch.bool)
    halt = torch.tensor([[0.2], [0.9]], requires_grad=True)
    aux = torch.tensor(0.5, requires_grad=True)

    state = CoreState(
        states={
            "attn_0": (k, v),
            "rec_0": recurrent,
            "rec_0_alias": shared_alias,
            "attn_0_k_view": shared_view,
            "empty_node": None,
            "nested": {"inner": [torch.randn(2, 3, requires_grad=True), None]},
        },
        step=3,
        positions=positions,
        attention_mask=mask,
        halt_probs={"loop_0": halt},
        aux_losses={"moe_0": aux},
    )

    nested_tensor = state.states["nested"]["inner"][0]
    expected_bytes = (
        k.numel() * k.element_size()
        + v.numel() * v.element_size()
        + recurrent.numel() * recurrent.element_size()
        + nested_tensor.numel() * nested_tensor.element_size()
        + positions.numel() * positions.element_size()
        + mask.numel() * mask.element_size()
        + halt.numel() * halt.element_size()
        + aux.numel() * aux.element_size()
    )
    assert state.memory_bytes() == expected_bytes

    # node_state / set_node_state helpers
    assert state.node_state("empty_node") is None
    assert state.node_state("missing") is None
    state.set_node_state("extra", None)
    assert "extra" in state.states

    # detach() drops requires_grad recursively without mutating original
    detached = state.detach()
    assert detached.step == 3
    assert not detached.states["attn_0"][0].requires_grad
    assert not detached.states["attn_0"][1].requires_grad
    assert not detached.states["rec_0"].requires_grad
    assert not detached.states["nested"]["inner"][0].requires_grad
    assert not detached.halt_probs["loop_0"].requires_grad
    assert not detached.aux_losses["moe_0"].requires_grad
    assert state.states["attn_0"][0].requires_grad
    assert state.states["rec_0"].requires_grad

    # slice_batch() slices batch dim recursively without mutating original
    sliced = state.slice_batch(slice(0, 1))
    assert sliced.step == 3
    assert sliced.states["attn_0"][0].shape == (1, 4, 8)
    assert sliced.states["attn_0"][1].shape == (1, 4, 8)
    assert sliced.states["rec_0"].shape == (1, 8, 8)
    assert sliced.states["empty_node"] is None
    assert sliced.states["nested"]["inner"][0].shape == (1, 3)
    assert sliced.states["nested"]["inner"][1] is None
    assert sliced.positions is not None and sliced.positions.shape == (1, 2)
    assert sliced.attention_mask is not None and sliced.attention_mask.shape == (1, 2)
    assert sliced.halt_probs["loop_0"].shape == (1, 1)
    assert sliced.aux_losses["moe_0"].shape == ()
    # Original remains unchanged
    assert state.states["attn_0"][0].shape == (2, 4, 8)
    assert state.states["rec_0"].shape == (2, 8, 8)
    assert state.states["nested"]["inner"][0].shape == (2, 3)
    assert state.positions.shape == (2, 2)
    assert state.attention_mask.shape == (2, 2)
    assert state.halt_probs["loop_0"].shape == (2, 1)

    # slice_batch() also supports tensor indices
    idx = torch.tensor([1], dtype=torch.long)
    sliced_idx = state.slice_batch(idx)
    assert torch.allclose(sliced_idx.states["rec_0"], recurrent[1:2])

    # reset() clears carried state and metadata
    reset_state = state.reset()
    assert reset_state is state
    assert state.states == {}
    assert state.step == 0
    assert state.positions is None
    assert state.attention_mask is None
    assert state.halt_probs == {}
    assert state.aux_losses == {}
    assert state.memory_bytes() == 0
