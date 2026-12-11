"""Association benchmark regressions."""

import json
from dataclasses import replace

import pytest
import torch

from flowsis.cli.eval.temporal_candidate_audit import CandidateAudit
from flowsis.selection import SelectionResult, Track
from flowsis.set_mask import InstancePrediction
from flowsis.temporal_model import TemporalFramePrediction


def test_association_benchmark_tracks_swaps_recovery_and_empty_persistence(tmp_path):
    left = torch.tensor([[True, False], [True, False]])
    right = ~left
    track_a = Track(
        track_id=10,
        box=(0, 0, 1, 2),
        score=0.9,
        label=0,
        age=3,
        hits=3,
        misses=0,
        stationary_frames=0,
        is_confirmed=True,
        last_detection_index=1,
        score_ema=0.9,
        history=(),
    )
    track_b = replace(track_a, track_id=20, last_detection_index=2)
    audit = CandidateAudit(0.5, association=True)

    def frame(
        index, targets, masks, *, occluded=(), reviewed_empty=False, selection=None
    ):
        track_masks = {track.track_id: mask for track, mask in masks}
        logits = {
            track_id: mask.float() * 20 - 10 for track_id, mask in track_masks.items()
        }
        temporal = TemporalFramePrediction(
            logits,
            track_masks,
            selection,
            tuple(track for track, _ in masks),
            candidate_logits_by_track=logits,
        )
        current = InstancePrediction(
            torch.empty(0, dtype=torch.long),
            torch.empty(0),
            torch.empty(0, dtype=torch.long),
            torch.empty(0, 4),
            torch.empty(0, 2, 2),
        )
        audit.add_frame(
            current,
            temporal,
            (
                torch.stack([mask for _, mask in targets])
                if targets
                else torch.empty(0, 2, 2)
            ),
            torch.zeros(len(targets), dtype=torch.long),
            tuple(name for name, _ in targets),
            torch.zeros(2, 2, dtype=torch.bool),
            video="clip",
            clip_start=0,
            frame=index,
            overlap="nonoverlapping",
            annotated_empty=reviewed_empty,
            mask_threshold=0.5,
            occluded_ids=occluded,
        )

    tools = [("a", left), ("b", right)]
    frame(0, tools, [(track_a, left), (track_b, right)])
    frame(1, tools, [(track_b, left), (track_a, right)])  # Same-class swap.
    frame(2, tools[1:], [(track_a, right)], occluded=("a",))
    frame(3, tools, [(track_a, right)])  # A is visible again, still unmatched.
    frame(4, tools, [(track_b, left), (track_a, right)])
    stale = replace(track_b, misses=1, last_detection_index=None)
    tentative = replace(track_a, is_confirmed=False)
    selected = SelectionResult(2, stale.box, 0.9, 0, 0.9, 3, 2, {}, track_id=20)
    frame(
        5,
        [],
        [(stale, left), (tentative, right)],
        reviewed_empty=True,
        selection=selected,
    )
    frame(6, tools[:1], [(replace(track_a, track_id=99), left)])
    frame(7, [], [])
    frame(8, tools[:1], [(replace(track_a, track_id=100), left)])

    audit.write(tmp_path)
    summary = json.loads((tmp_path / "association_summary.json").read_text())
    result = summary["overall"]
    assert result["multi_target_frames"] == 4
    assert result["identity_switches"] == 2
    assert result["fragmentations"] == 1
    assert (
        result["reappearances_after_established_track"]
        == result["matched_reappearances"]
        == 1
    )
    assert result["mean_recovery_delay_visible_frames"] == 1
    assert result["target_recall"] == pytest.approx(10 / 11)
    assert result["reviewed_empty_frames"] == 1
    assert (
        result["empty_with_confirmed_history_mask"]
        == result["empty_with_returned_mask"]
        == 1
    )
    assert audit.association.frames[5]["confirmed_masks"] == 1
    assert audit.association.targets[-1]["identity_switch"] is False


def test_association_excludes_wrong_class_and_breaks_at_clip_reset():
    from flowsis.cli.eval.temporal_association import AssociationBenchmark

    benchmark = AssociationBenchmark(0.5)
    track = Track(1, (0, 0, 1, 1), 0.9, 0, 2, 2, 0, 0, True, 0, 0.9, ())
    for index, clip_start, track_id, label in (
        (0, 0, 1, 0),
        (1, 1, 2, 0),
        (2, 1, 2, 1),
    ):
        benchmark.add_frame(
            video="v",
            clip_start=clip_start,
            frame=index,
            target_ids=("a",),
            labels=torch.tensor([0]),
            occluded_ids=(),
            tracks=[replace(track, track_id=track_id, label=label)],
            dice=torch.tensor([[1.0]]),
            annotated_empty=False,
            returned_mask=True,
        )
    assert [row["matched_track_id"] for row in benchmark.targets] == [1, 2, None]
    assert not any(row["identity_switch"] for row in benchmark.targets)
