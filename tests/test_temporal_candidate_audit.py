"""Candidate assignment regressions."""

import json
from types import SimpleNamespace

import torch

from flowsis.cli.eval.temporal_candidate_audit import (
    Candidate,
    CandidateAudit,
    assign_candidates,
)
from flowsis.set_mask import InstancePrediction
from flowsis.temporal_model import TemporalFramePrediction


def test_raw_and_refined_alternatives_share_one_candidate_slot():
    shape = torch.zeros(2, 2)
    candidates = [Candidate(("query", 7), 1, shape), Candidate(("query", 7), 1, shape)]
    matches = assign_candidates(torch.eye(2), candidates, torch.tensor([1, 1]), 0.5)
    assert sorted(matches) == [0.0, 1.0]
    matches = assign_candidates(torch.eye(2), candidates, torch.tensor([2, 2]), 0.5)
    assert matches == [0.0, 0.0]


def test_audit_scores_multiple_targets_and_reviewed_empty_frames(tmp_path):
    targets = torch.tensor(
        [[[True, False], [True, False]], [[False, True], [False, True]]]
    )
    current_logits, history_logits = targets.float() * 20 - 10
    current = InstancePrediction(
        torch.tensor([4]),
        torch.tensor([0.9]),
        torch.tensor([0]),
        torch.zeros(1, 4),
        current_logits[None],
    )
    stale = SimpleNamespace(track_id=9, label=0, misses=2, last_detection_index=None)
    selected = SimpleNamespace(track_id=9, label=0)
    temporal = TemporalFramePrediction(
        {9: history_logits},
        {9: targets[1]},
        selected,
        (stale,),
        candidate_logits_by_track={9: history_logits},
        warped_logits_by_track={9: history_logits},
    )
    audit = CandidateAudit(0.5)
    metadata = dict(
        video="video", clip_start=0, overlap="overlapping", mask_threshold=0.5
    )
    ignore = torch.zeros(2, 2, dtype=torch.bool)
    audit.add_frame(
        current,
        temporal,
        targets,
        torch.zeros(2, dtype=torch.long),
        ("first", "second"),
        ignore,
        frame=0,
        annotated_empty=False,
        **metadata,
    )
    audit.add_frame(
        current,
        temporal,
        targets[:0],
        torch.empty(0, dtype=torch.long),
        (),
        ignore,
        frame=1,
        annotated_empty=True,
        **metadata,
    )
    audit.write(tmp_path)
    result = json.loads((tmp_path / "candidate_summary.json").read_text())
    overall = result["overall"]
    assert overall["availability"] == {"current_only": 1, "history_only": 1}
    assert overall["good_candidate_missed_by_runtime"] == 1
    assert overall["mean_dice"]["available_dice"] == 1.0
    assert result["by_target_count"]["multiple"]["targets"] == 2
    assert result["empty_frames_with_returned_mask"] == 1
    assert len((tmp_path / "candidate_pairs.csv").read_text().splitlines()) == 7
