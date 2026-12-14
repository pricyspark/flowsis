"""Inference-policy behavior without GT inputs."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flowsis.selection import SelectionTracker, TrackerConfig
from flowsis.set_mask import SetMaskHead
from flowsis.temporal_model import FlowSISTemporal


class Base:
    device = torch.device("cpu")
    mask_threshold = detection_threshold = 0.5
    max_detections = None
    head = SimpleNamespace(mask_dim=1, center_to_corners=SetMaskHead.center_to_corners)
    detector = SimpleNamespace(
        preprocess=lambda *a, **kw: {"pixel_values": torch.zeros(1, 3, 8, 8)}
    )
    confidence = 4.0

    def eval(self):
        return self

    def __call__(self, *args, **kwargs):
        return SimpleNamespace(
            mask_logits=torch.full((1, 1, 8, 8), -1.0),
            pixel_features=torch.zeros(1, 1, 8, 8),
            class_weights=torch.ones(1, 1, 1),
            detector=SimpleNamespace(
                query_logits=torch.tensor([[[self.confidence]]]),
                query_boxes=torch.tensor([[[0.5, 0.5, 0.5, 0.5]]]),
                query_embeddings=torch.ones(1, 1, 2),
            ),
        )


class Refiner(torch.nn.Module):
    feature_channels = hidden_channels = 1

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, current, previous, logits, *args, previous_hidden, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            final_logits=logits + 2, hidden_state=previous_hidden + 1
        )


class Flow(torch.nn.Module):
    def forward(self, a, b):
        return torch.zeros(1, 2, *a.shape[-2:])


def test_default_retains_confirmation_delay_and_original_refinement():
    refiner = Refiner()
    model = FlowSISTemporal(Base(), Flow(), refiner)
    first = model.infer_frame(np.zeros((8, 8, 3), dtype=np.uint8))
    assert first.selected is None and first.selected_mask is None
    assert refiner.calls == 1
    second = model.infer_frame(np.zeros((8, 8, 3), dtype=np.uint8))
    assert second.selected is not None and second.selected_mask.all()


def test_replay_uses_the_reference_queries_and_fallback(monkeypatch):
    original = FlowSISTemporal(Base(), Flow(), Refiner(), base_fallback=True)
    replay = FlowSISTemporal(Base(), Flow(), Refiner(), base_fallback=True)

    def unexpected(*args, **kwargs):
        pytest.fail("Replay must use the reference association and selection.")

    monkeypatch.setattr(replay.tracker, "update", unexpected)
    monkeypatch.setattr(replay.selector, "select", unexpected)
    frame = torch.zeros(1, 3, 8, 8)
    output = original.base(frame)
    reference = original.infer_observations(output, frame, None, output_size=(8, 8))
    paired = replay.infer_observations(
        output, frame, None, output_size=(8, 8), reference=reference
    )
    assert paired.tracks is reference.tracks
    assert paired.selected == reference.selected
    assert (
        paired.base_fallback_reason == reference.base_fallback_reason == "no_selection"
    )
    torch.testing.assert_close(paired.selected_mask, reference.selected_mask)


@pytest.mark.parametrize("fallback_mask", ["base", "refined"])
def test_fallback_returns_requested_mask_without_promoting_tentative_track(
    fallback_mask,
):
    model = FlowSISTemporal(
        Base(),
        Flow(),
        Refiner(),
        base_fallback=True,
        fallback_mask=fallback_mask,
        tracker=SelectionTracker(TrackerConfig(min_hits=3)),
    )
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    for _ in range(2):
        result = model.infer_frame(frame)
        assert result.used_base_fallback
        assert result.fallback_mask_source == fallback_mask
        assert bool(result.selected_mask.all()) == (fallback_mask == "refined")
        assert not result.tracks[0].is_confirmed
        assert model.selector.selected_track_id is None
        assert (model.states[result.selected.track_id].logits == 1).all()
    third = model.infer_frame(frame)
    assert not third.used_base_fallback and third.selected_mask.all()


def test_valid_history_policy_seeds_state_and_resets_on_new_sequence():
    refiner = Refiner()
    model = FlowSISTemporal(
        Base(), Flow(), refiner, base_fallback=True, skip_initial_refinement=True
    )
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    first = model.infer_frame(frame)
    assert refiner.calls == 0
    state = model.states[first.selected.track_id]
    assert (state.logits == -1).all() and (state.hidden == 0).all()
    model.infer_frame(frame)
    assert refiner.calls == 1
    model.reset()
    again = model.infer_frame(frame)
    assert refiner.calls == 1 and again.used_base_fallback
    assert not again.selected_mask.any()


def test_empty_detections_do_not_fabricate_fallback():
    base = Base()
    base.confidence = -4
    model = FlowSISTemporal(
        base, Flow(), Refiner(), base_fallback=True, skip_initial_refinement=True
    )
    result = model.infer_frame(np.zeros((8, 8, 3), dtype=np.uint8))
    assert result.selected is None and not result.used_base_fallback


@pytest.mark.parametrize("fallback_mask", ["base", "refined"])
def test_stale_fallback_returns_current_mask_without_rewriting_history(
    monkeypatch, fallback_mask
):
    model = FlowSISTemporal(
        Base(), Flow(), Refiner(), stale_base_fallback=True, fallback_mask=fallback_mask
    )
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    model.infer_frame(frame)
    confirmed = model.infer_frame(frame)
    track = confirmed.tracks[0]
    stale = replace(track, misses=1, last_detection_index=None)
    fresh = replace(track, track_id=91, is_confirmed=False)
    monkeypatch.setattr(model.tracker, "update", lambda *a, **kw: (stale, fresh))
    monkeypatch.setattr(model.selector, "select", lambda tracks: confirmed.selected)

    result = model.infer_frame(frame)

    assert result.base_fallback_reason == "stale_selection"
    assert result.selected.track_id == fresh.track_id
    assert result.fallback_mask_source == fallback_mask
    assert bool(result.selected_mask.all()) == (fallback_mask == "refined")
    assert (model.states[fresh.track_id].logits == 1).all()
    assert model.states[stale.track_id].observation_age == 1
