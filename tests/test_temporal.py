import pytest
import torch
from types import SimpleNamespace

from flowsis.cli.train.train_temporal import _observation_corruption, temporal_objective
from flowsis.data.flow_cache import FrozenFlowCache
from flowsis.temporal import (
    TemporalRefinementBranch,
    warp_backward,
)
from flowsis.temporal_checkpoint import (
    load_temporal_checkpoint,
    save_temporal_checkpoint,
)


def test_zero_flow_is_identity() -> None:
    values = torch.arange(12, dtype=torch.float32).reshape(1, 1, 3, 4)
    flow = torch.zeros(1, 2, 3, 4)

    warped, validity = warp_backward(values, flow)

    torch.testing.assert_close(warped, values)
    assert validity.shape == (1, 1, 3, 4)
    assert validity.all()


def test_backward_flow_samples_source_coordinates_and_marks_bounds() -> None:
    values = torch.tensor([[[[0.0, 1.0, 2.0, 3.0]]]])
    flow = torch.zeros(1, 2, 1, 4)
    flow[:, 0] = 1.0

    warped, validity = warp_backward(values, flow)

    torch.testing.assert_close(warped, torch.tensor([[[[1.0, 2.0, 3.0, 0.0]]]]))
    torch.testing.assert_close(
        validity,
        torch.tensor([[[[1.0, 1.0, 1.0, 0.0]]]]),
    )


def test_temporal_branch_returns_full_resolution_diagnostics() -> None:
    branch = TemporalRefinementBranch(channels=(8, 16))
    current_frame = torch.rand(2, 3, 16, 20)
    previous_frame = torch.rand(2, 3, 16, 20)
    base_logits = torch.randn(2, 1, 16, 20, requires_grad=True)
    previous_logits = torch.randn(2, 1, 16, 20, requires_grad=True)
    flow = torch.zeros(2, 2, 16, 20, requires_grad=True)

    output = branch(
        current_frame,
        previous_frame,
        base_logits,
        previous_logits,
        flow,
    )

    for tensor in (
        output.final_logits,
        output.propagated_logits,
        output.propagation_gate,
        output.residual_gate,
        output.logit_residual,
        output.warp_validity,
        output.photometric_residual,
    ):
        assert tensor.shape == (2, 1, 16, 20)

    output.final_logits.mean().backward()
    assert base_logits.grad is not None
    assert previous_logits.grad is not None
    assert flow.grad is not None
    assert branch.gate_head.weight.grad is not None
    assert branch.residual_head.weight.grad is not None


def test_invalid_warp_falls_back_to_base_at_initialization() -> None:
    branch = TemporalRefinementBranch(channels=(8,))
    current_frame = torch.rand(1, 3, 8, 8)
    previous_frame = torch.rand(1, 3, 8, 8)
    base_logits = torch.randn(1, 1, 8, 8)
    previous_logits = torch.randn(1, 1, 8, 8)
    flow = torch.full((1, 2, 8, 8), 100.0)

    output = branch(
        current_frame,
        previous_frame,
        base_logits,
        previous_logits,
        flow,
    )

    assert not output.warp_validity.any()
    torch.testing.assert_close(output.final_logits, base_logits)


def test_current_frame_control_learns_and_round_trips(tmp_path) -> None:
    settings = dict(channels=(8,), feature_channels=2, context_channels=2)
    torch.manual_seed(42)
    recurrent = TemporalRefinementBranch(**settings)
    torch.manual_seed(42)
    current = TemporalRefinementBranch(**settings, current_frame_only=True)
    for name, value in recurrent.state_dict().items():
        torch.testing.assert_close(current.state_dict()[name], value)
    frame = torch.rand(2, 3, 8, 8)
    logits = torch.randn(2, 1, 8, 8)
    inputs = dict(
        current_features=torch.rand(2, 2, 8, 8),
        observation_valid=torch.tensor([True, False]),
        observation_score=torch.tensor([0.9, 0.0]),
    )
    output, visibility = current.refine_current(frame, logits, **inputs)
    torch.testing.assert_close(output[0], logits[0])
    torch.testing.assert_close(output[1], torch.full_like(logits[1], -4.0))
    (output.square().mean() + visibility.mean()).backward()
    assert current.residual_head.weight.grad.abs().sum() > 0
    assert current.hidden_candidate.weight.grad is None
    with torch.no_grad():
        current.residual_head.weight.add_(current.residual_head.weight.grad)
    reloaded = load_temporal_checkpoint(save_temporal_checkpoint(current, tmp_path))
    assert reloaded.current_frame_only
    torch.testing.assert_close(
        reloaded.refine_current(frame, logits, **inputs),
        current.refine_current(frame, logits, **inputs),
    )


def test_initial_refiner_is_exact_base_identity_with_features_and_hidden() -> None:
    branch = TemporalRefinementBranch(
        channels=(8, 16), feature_channels=6, context_channels=4, hidden_channels=5
    )
    base_logits = torch.randn(2, 1, 5, 7)
    output = branch(
        torch.rand(2, 3, 20, 28),
        torch.rand(2, 3, 20, 28),
        base_logits,
        torch.randn_like(base_logits),
        torch.randn(2, 2, 20, 28),
        current_features=torch.rand(2, 6, 5, 7),
        previous_features=torch.rand(2, 6, 5, 7),
        previous_hidden=torch.rand(2, 5, 5, 7),
    )

    torch.testing.assert_close(output.final_logits, base_logits, rtol=0, atol=0)
    assert output.hidden_state is not None
    assert output.hidden_state.shape == (2, 5, 5, 7)
    assert output.visibility_logits is not None
    assert output.visibility_logits.shape == (2, 1)


def test_temporal_branch_rejects_incompatible_shapes() -> None:
    branch = TemporalRefinementBranch(channels=(8,))

    with pytest.raises(ValueError, match="current_base_logits"):
        branch(
            torch.rand(1, 3, 8, 8),
            torch.rand(1, 3, 8, 8),
            torch.rand(1, 8, 8),
            torch.rand(1, 1, 8, 8),
            torch.zeros(1, 2, 8, 8),
        )


@pytest.mark.parametrize("gated", [False, True])
def test_temporal_checkpoint_round_trip(tmp_path, gated) -> None:
    branch = TemporalRefinementBranch(
        channels=(8,),
        feature_channels=6,
        context_channels=4,
        hidden_channels=5,
        use_history_gate=gated,
        runtime_observation_scores=gated,
    )
    path = save_temporal_checkpoint(branch, tmp_path)

    loaded = load_temporal_checkpoint(path)

    assert loaded.channels == (8,)
    assert loaded.feature_channels == 6
    assert (loaded.history_gate is not None) == gated
    assert loaded.runtime_observation_scores == gated
    for expected, actual in zip(
        branch.state_dict().values(), loaded.state_dict().values(), strict=True
    ):
        torch.testing.assert_close(actual, expected)


def test_scalar_gate_attenuates_history_and_learns_from_mask_loss() -> None:
    torch.manual_seed(3)
    baseline = TemporalRefinementBranch(channels=(8,))
    after_baseline = torch.rand(1)
    torch.manual_seed(3)
    branch = TemporalRefinementBranch(channels=(8,), use_history_gate=True)
    torch.testing.assert_close(torch.rand(1), after_baseline)
    for name, parameter in baseline.state_dict().items():
        torch.testing.assert_close(branch.state_dict()[name], parameter)
    frame = torch.zeros(2, 3, 8, 8)
    logits = torch.zeros(2, 1, 8, 8)
    flow = torch.zeros(2, 2, 8, 8)
    flow[1].fill_(100)
    with torch.no_grad():
        branch.propagation_strength.fill_(1.0)
    active = branch(frame, frame, logits, logits + 2, flow)
    branch.bypass_history_gate = True
    bypassed = branch(frame, frame, logits, logits + 2, flow)
    assert (active.final_logits[0] > 0).all()
    assert (active.final_logits[0] < bypassed.final_logits[0]).all()
    torch.testing.assert_close(active.final_logits[1], logits[1])
    active.final_logits.mean().backward()
    assert branch.history_gate is not None
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in branch.history_gate.parameters()
    )


def test_observation_corruption_preserves_seed_and_only_swaps_same_class() -> None:
    labels = torch.tensor([[[0, 0, 1]] * 5])
    observed = torch.ones_like(labels, dtype=torch.bool)
    boxes = torch.zeros((*labels.shape, 4))
    eligible = observed.clone()
    eligible[0, 2, 1] = False
    kept, swaps, donors = _observation_corruption(
        labels,
        boxes,
        observed,
        eligible,
        drop_probability=0.0,
        swap_probability=1.0,
        rng=torch.Generator().manual_seed(4),
    )
    assert kept.all() and not swaps[:, 0].any() and not swaps[:, 2].any()
    assert not swaps[..., 2].any()
    assert donors[0, 1, :2].tolist() == [1, 0]
    kept, swaps, _ = _observation_corruption(
        labels,
        boxes,
        observed,
        eligible,
        drop_probability=1.0,
        swap_probability=1.0,
        rng=torch.Generator().manual_seed(4),
    )
    assert kept[:, 0].all() and not (kept[:, 1:] & eligible[:, 1:]).any()
    assert kept[0, 2, 1] and not swaps.any() and observed.all()


@pytest.mark.parametrize("cache_flow", [False, True])
@pytest.mark.parametrize("length", [2, 3])
@pytest.mark.parametrize("corrupt", [False, True])
def test_recurrent_objective_backpropagates_through_time(
    tmp_path, cache_flow, length, corrupt
) -> None:
    # Include the shortest temporal transition.
    batch_size, tracks, queries = 1, 1, 2
    branch = TemporalRefinementBranch(
        channels=(8,),
        feature_channels=3,
        context_channels=4,
        hidden_channels=5,
        use_history_gate=corrupt,
        runtime_observation_scores=corrupt,
    )
    base_output = SimpleNamespace(
        mask_logits=torch.randn(batch_size, length, queries, 4, 4),
        pixel_features=torch.randn(batch_size, length, 3, 4, 4),
        class_weights=torch.softmax(
            torch.randn(batch_size, length, queries, 2), dim=-1
        ),
        detector=SimpleNamespace(
            query_logits=torch.tensor([[[[8.0, -8.0], [-8.0, 8.0]]] * length]),
            query_boxes=torch.tensor(
                [[[[0.5, 0.5, 0.5, 0.5], [0.1, 0.1, 0.1, 0.1]]] * length]
            ),
        ),
    )
    batch = {
        "labels": torch.zeros(batch_size, length, tracks, dtype=torch.long),
        "boxes": torch.tensor([[[[0.25, 0.25, 0.75, 0.75]]] * length]),
        "base_valid": torch.ones(batch_size, length, tracks, dtype=torch.bool),
        "mask_valid": torch.ones(batch_size, length, tracks, dtype=torch.bool),
        "visible": torch.ones(batch_size, length, tracks, dtype=torch.bool),
        "masks": torch.ones(batch_size, length, tracks, 16, 16),
        "annotation_confidence": torch.ones(batch_size, length, tracks),
        "preferred_track": torch.zeros(batch_size, length, tracks, dtype=torch.bool),
        "ignore": torch.zeros(batch_size, length, 16, 16, dtype=torch.bool),
        "frame_delta": torch.ones(batch_size, length, dtype=torch.long),
    }

    class ZeroFlow(torch.nn.Module):
        def forward(self, current, previous):
            return current.new_zeros((current.shape[0], 2, *current.shape[-2:]))

    flow = ZeroFlow().requires_grad_(False).eval()
    estimator = FrozenFlowCache(tmp_path, flow) if cache_flow else flow
    result = temporal_objective(
        branch,
        estimator,
        torch.rand(batch_size, length, 3, 16, 16),
        base_output,
        batch,
        visibility_weight=0.1,
        preferred_track_weight=1.0,
        use_annotation_confidence=True,
        drop_probability=float(corrupt),
        warp_probability=float(corrupt),
        corruption_rng=torch.Generator().manual_seed(7),
    )
    result["loss"].backward()

    assert torch.isfinite(result["loss"])
    assert branch.residual_head.weight.grad is not None
    assert result["dropped_observations"].item() == (length - 1 if corrupt else 0)
    assert result["corrupted_warps"].item() == (length - 1 if corrupt else 0)
    # A two-frame clip has one refinement step: its new hidden state is never
    # consumed. Recurrent-state parameters need at least a second transition.
    assert (branch.hidden_candidate.weight.grad is not None) == (length > 2)
