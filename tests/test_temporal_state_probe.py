"""Regression tests for paired recurrent-state interventions."""

import json
from types import SimpleNamespace

import pytest
import torch

from flowsis.cli.eval import temporal_state_probe as probe
from flowsis.data.temporal import ClipSpec


def test_window_requires_a_real_same_class_swap_donor():
    eligible = torch.ones(8, 2, dtype=torch.bool)
    labels = torch.tensor([[1, 2]] * 8)
    boxes = torch.zeros(8, 2, 4)
    settings = dict(warmup=2, gap=2, recovery=3)
    assert probe.choose_window(eligible, labels, boxes, "swap", **settings) is None
    labels[:, 1] = 1
    assert probe.choose_window(
        eligible, labels, boxes, "swap", **settings
    ) == probe.ProbeWindow(2, 0, (1, 1))
    eligible[2, 1] = False
    assert probe.choose_window(
        eligible, labels, boxes, "drop", **settings
    ) == probe.ProbeWindow(2, 0, ())


def test_probe_shares_observations_and_isolates_hidden_reset(monkeypatch, tmp_path):
    length = 6
    batch = {
        "frames": torch.zeros(1, length, 3, 8, 8),
        "masks": torch.ones(1, length, 1, 8, 8),
        "base_valid": torch.ones(1, length, 1, dtype=torch.bool),
        "mask_valid": torch.ones(1, length, 1, dtype=torch.bool),
        "visible": torch.ones(1, length, 1, dtype=torch.bool),
        "ignore": torch.zeros(1, length, 8, 8, dtype=torch.bool),
        "labels": torch.zeros(1, length, 1, dtype=torch.long),
        "boxes": torch.zeros(1, length, 1, 4),
    }
    monkeypatch.setattr(probe, "collate_temporal_clips", lambda _: batch)
    base_calls = []

    def base_sequence(*args, **kwargs):
        base_calls.append(1)
        return SimpleNamespace(pixel_features=torch.zeros(1, 1, 1, 8, 8))

    monkeypatch.setattr(probe, "_base_sequence", base_sequence)
    monkeypatch.setattr(
        probe,
        "select_training_observations",
        lambda *args, **kwargs: (
            torch.ones(1, 1, 1, 1, 8, 8),
            torch.ones(1, 1, 1),
            torch.ones(1, 1, 1, 1),
            torch.ones(1, 1, 1, dtype=torch.bool),
        ),
    )

    class Model:
        hidden_channels = 1
        runtime_observation_scores = True

        def __call__(self, frame, previous_frame, current, previous, flow, **kwargs):
            hidden = kwargs["previous_hidden"]
            if not kwargs["observation_valid"].item():
                return SimpleNamespace(final_logits=-current, hidden_state=hidden + 1)
            aligned = kwargs["aligned_history_logits"]
            logits = (previous if aligned is None else aligned) - 2 * hidden
            return SimpleNamespace(final_logits=logits, hidden_state=hidden)

    base = SimpleNamespace(device=torch.device("cpu"), mask_threshold=0.5)
    current = SimpleNamespace(
        refine_current=lambda frame, logits, *, observation_valid, **kwargs: (
            logits if observation_valid.item() else -logits,
            None,
        )
    )
    rows = probe.probe_clip(
        base,
        lambda frame, _: frame.new_zeros(1, 2, 8, 8),
        Model(),
        {"track_ids": ("tool",)},
        ClipSpec("video", 0, length, 1),
        corruption="drop",
        warmup=2,
        gap=1,
        recovery=3,
        current=current,
    )
    assert len(base_calls) == length
    drop, first_recovery, *_ = rows
    assert (
        drop["carry"]
        == drop["reset_logits"]
        == drop["reset_logits_and_hidden"]
        < drop["clean"]
    )
    assert (
        first_recovery["carry"]
        == first_recovery["reset_logits"]
        < first_recovery["clean"]
    )
    assert first_recovery["reset_logits_and_hidden"] == first_recovery["clean"] == 1.0
    assert drop["current_clean"] == 1.0
    assert drop["current_corrupted"] == pytest.approx(1 / 65)
    assert first_recovery["current_clean"] == first_recovery["current_corrupted"] == 1.0
    chunk_rows = probe.probe_clip(
        base,
        lambda frame, _: frame.new_zeros(1, 2, 8, 8),
        Model(),
        {"track_ids": ("tool",)},
        ClipSpec("video", 0, length + 10, 1),
        corruption="drop",
        warmup=2,
        gap=1,
        recovery=3,
        current=current,
        position_offset=10,
    )
    assert chunk_rows == [
        {**row, "frame_index": row["frame_index"] + 10} for row in rows
    ]
    probe.write_probe(tmp_path, rows, config={}, clips=1)
    report = json.loads((tmp_path / "probe_summary.json").read_text())
    assert report["events"] == 1
    assert report["corruption_by_offset"]["0"]["current_corrupted"] == pytest.approx(
        1 / 65
    )
    assert report["recovery_by_offset"]["0"][
        "carry_minus_current_corrupted"
    ] == pytest.approx(-64 / 65)
