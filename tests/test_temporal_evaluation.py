"""Temporal comparison contracts."""

from types import SimpleNamespace

import pytest
import torch

from flowsis.cli.eval import evaluate_temporal as evaluation
from flowsis.data.temporal import ClipSpec
from flowsis.temporal import TemporalRefinementBranch


def clip_sample():
    masks = torch.zeros(3, 1, 8, 8)
    masks[:, :, 2:6, 2:6] = 1
    return {
        "frames": torch.zeros(3, 3, 8, 8),
        "masks": masks,
        "boxes": torch.tensor([[[0.25, 0.25, 0.75, 0.75]]] * 3),
        "labels": torch.zeros(3, 1, dtype=torch.long),
        "mask_valid": torch.ones(3, 1, dtype=torch.bool),
        "visible": torch.ones(3, 1, dtype=torch.bool),
        "ignore": torch.zeros(3, 8, 8, dtype=torch.bool),
        "track_ids": ("tool",),
    }


def overlap_sample():
    sample = clip_sample()
    sample["boxes"] = torch.tensor(
        [
            [[0, 0, 0.75, 0.75], [0.25, 0.25, 1, 1]],
            [[0, 0, 0.25, 0.25], [0.75, 0.75, 1, 1]],
            [[0, 0, 0.5, 0.5], [0, 0, 0, 0]],
        ]
    )
    sample["masks"] = torch.zeros(3, 2, 8, 8)
    for position in range(3):
        for track in range(2):
            x0, y0, x1, y1 = (sample["boxes"][position, track] * 8).int().tolist()
            sample["masks"][position, track, y0:y1, x0:x1] = 1
    sample["labels"] = torch.zeros(3, 2, dtype=torch.long)
    sample["mask_valid"] = torch.tensor([[True, True], [True, True], [True, False]])
    sample["visible"] = sample["mask_valid"].clone()
    sample["track_ids"] = ("first", "second")
    return sample


def slice_sample(sample, start, end):
    return {
        key: value[start:end] if isinstance(value, torch.Tensor) else value
        for key, value in sample.items()
    }


def test_evaluation_chunks_never_cross_intervals_or_repeat_frames():
    dataset = SimpleNamespace(
        frame_indices={"v": list(range(20))},
        sequence_ids={"v": {i: "a" if i < 8 else "b" for i in range(20)}},
    )
    specs = evaluation.evaluation_clips(dataset, length=16, clips_per_video=6)
    assert [(spec.start, spec.length) for spec in specs] == [(0, 8), (8, 12)]
    frames = [frame for spec in specs for frame in spec.frame_indices]
    assert len(frames) == len(set(frames)) == 20


def test_mask_scores_ignore_pixels_and_count_missing_prediction_as_zero():
    target = torch.zeros(8, 8)
    target[2:6, 2:6] = 1
    logits = torch.where(target.bool(), 5.0, -5.0)
    logits[0] = 5
    ignore = torch.zeros(8, 8, dtype=torch.bool)
    ignore[0] = True
    assert evaluation.mask_metrics(logits, target, ignore, 0.5) == (1.0, 1.0)
    assert evaluation.mask_metrics(None, target, ignore, 0.5) == (0.0, 0.0)


@pytest.mark.parametrize("sample_factory", [clip_sample, overlap_sample])
def test_oracle_identity_branch_has_zero_paired_delta_at_every_position(
    monkeypatch, sample_factory
):
    sample = sample_factory()
    tracks = len(sample["track_ids"])

    def collate(samples):
        batch = {
            key: value[None]
            for key, value in samples[0].items()
            if isinstance(value, torch.Tensor)
        }
        batch["base_valid"] = batch["mask_valid"]
        return batch

    monkeypatch.setattr(evaluation, "collate_temporal_clips", collate)
    logits = torch.where(sample["masks"][0].bool(), 5.0, -5.0)
    output = SimpleNamespace(pixel_features=torch.zeros(1, 1, 2, 8, 8))
    monkeypatch.setattr(evaluation, "_base_sequence", lambda *a, **kw: output)
    monkeypatch.setattr(
        evaluation,
        "select_training_observations",
        lambda *args: (
            logits.reshape(1, 1, tracks, 1, 8, 8),
            torch.ones(1, 1, tracks),
            torch.ones(1, 1, tracks, 1),
            torch.ones(1, 1, tracks, dtype=torch.bool),
        ),
    )
    branch = TemporalRefinementBranch(
        channels=(8,), feature_channels=2, context_channels=2, hidden_channels=2
    ).eval()
    base = SimpleNamespace(device=torch.device("cpu"), mask_threshold=0.5)
    flow = lambda a, b: torch.zeros(a.shape[0], 2, *a.shape[-2:])
    rows = evaluation.oracle_clip(base, flow, branch, sample, ClipSpec("v", 0, 3, 1))
    assert {row["position"] for row in rows} == {0, 1, 2}
    assert len(rows) == int(sample["mask_valid"].sum())
    assert all(row["delta_dice"] == 0 for row in rows)
    expected = evaluation.clip_overlap_strata(sample, 0.0)
    assert all(row["overlap_stratum"] == expected[row["position"]] for row in rows)

    # Nonzero recurrent correction and distinct RGB frames exercise flow and
    # persistent state across a decode boundary, including observed-only scoring.
    sample["frames"][:] = torch.arange(3)[:, None, None, None] / 3
    with torch.no_grad():
        branch.propagation_strength.fill_(0.5)
        branch.residual_strength.fill_(0.5)
    flow_pairs = []

    def flow(current, previous):
        flow_pairs.append((float(current.mean()), float(previous.mean())))
        return torch.zeros(current.shape[0], 2, *current.shape[-2:])

    spec = ClipSpec("v", 0, 3, 1)
    full = evaluation.oracle_clip(base, flow, branch, sample, spec, observed_only=True)
    expected_pairs = list(flow_pairs)
    flow_pairs.clear()
    history = evaluation.OracleHistory()
    chunked = []
    for offset, end in ((0, 1), (1, 3)):
        chunked.extend(
            evaluation.oracle_clip(
                base,
                flow,
                branch,
                slice_sample(sample, offset, end),
                spec,
                observed_only=True,
                position_offset=offset,
                history=history,
            )
        )
    assert chunked == full
    assert flow_pairs == expected_pairs


def test_runtime_warmup_miss_and_reset_are_reported_separately():
    sample = clip_sample()
    logits = torch.where(sample["masks"][0, 0].bool(), 5.0, -5.0)
    instances = SimpleNamespace(
        scores=torch.tensor([0.9]), labels=torch.tensor([0]), mask_logits=logits[None]
    )

    class Runtime:
        device = torch.device("cpu")
        base = SimpleNamespace(
            mask_threshold=0.5,
            infer_frame=lambda frame: SimpleNamespace(instances=instances),
        )

        def reset(self):
            self.position = 0

        def infer_frame(self, frame):
            selected = (
                None if self.position == 0 else SimpleNamespace(label=0, track_id=7)
            )
            self.position += 1
            return SimpleNamespace(selected=selected, logits_by_track={7: logits})

    model = Runtime()
    for start in (0, 10):
        spec = ClipSpec("v", start, 3, 1)
        rows = evaluation.runtime_clip(model, sample, spec)
        assert [row["delta_dice"] for row in rows] == [-1, 0, 0]
        chunked = evaluation.runtime_clip(model, slice_sample(sample, 0, 1), spec)
        chunked += evaluation.runtime_clip(
            model, slice_sample(sample, 1, 3), spec, position_offset=1
        )
        assert chunked == rows
    sample["labels"].fill_(1)
    rows = evaluation.runtime_clip(model, sample, ClipSpec("v", 0, 3, 1))
    assert all(row["base_dice"] == row["temporal_dice"] == 0 for row in rows)


def test_summary_retains_pairing_position_support_and_equal_video_mean():
    spec = ClipSpec("long", 0, 2, 1)
    rows = [
        evaluation.frame_record("oracle", spec, 0, "t", (0.5, 0.4), (0.6, 0.5))
        for _ in range(9)
    ]
    rows += [
        evaluation.frame_record(
            "oracle", ClipSpec("short", 0, 2, 1), 1, "t", (0.5, 0.4), (0.4, 0.3)
        )
    ]
    result = evaluation.summarize_frames(rows)["oracle"]
    assert result["overall"]["delta_dice"] == pytest.approx(0.08)
    assert result["equal_video_delta_dice"] == pytest.approx(0)
    assert result["by_position"]["1"]["count"] == 1
    assert result["subsequent_frames"]["delta_dice"] == pytest.approx(-0.1)


def test_cli_writes_position_plot_csv_and_summary(tmp_path, monkeypatch):
    sample = overlap_sample()

    class Dataset:
        frame_indices = {"v": [0, 1, 2]}
        sequence_ids = {"v": {0: "a", 1: "a", 2: "a"}}

        def iter_chunks(self, spec, chunk_size):
            for offset in range(0, spec.length, chunk_size):
                yield offset, slice_sample(sample, offset, offset + chunk_size)

    monkeypatch.setattr(
        evaluation, "load_base", lambda *a, **kw: SimpleNamespace(label_names=("tool",))
    )
    monkeypatch.setattr(evaluation, "load_local_dataset", lambda _: {"validation": []})
    monkeypatch.setattr(evaluation, "temporal_dataset_view", lambda x: x)
    monkeypatch.setattr(evaluation, "_label_names", lambda _: ("tool",))
    monkeypatch.setattr(evaluation, "TemporalClipDataset", lambda *a, **kw: Dataset())
    monkeypatch.setattr(
        evaluation, "load_flow_estimator", lambda *a: torch.nn.Identity()
    )
    monkeypatch.setattr(
        evaluation, "load_temporal_checkpoint", lambda *a, **kw: SimpleNamespace()
    )
    monkeypatch.setattr(evaluation, "FlowSISTemporal", lambda *a: None)
    monkeypatch.setattr(
        evaluation,
        "oracle_clip",
        lambda base, flow, temporal, sample, spec, **kw: [
            evaluation.frame_record(
                "oracle_matched",
                spec,
                kw["position_offset"] + i,
                "t",
                (0.5, 0.4),
                (0.5 + 0.05 * (kw["position_offset"] + i), 0.4),
                overlap_stratum=evaluation.clip_overlap_strata(
                    sample, kw["overlap_iou_threshold"]
                )[i],
            )
            for i in range(len(sample["frames"]))
        ],
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate",
            "--dataset-path",
            "unused",
            "--base-model",
            "unused",
            "--temporal-model",
            "unused",
            "--output-dir",
            str(tmp_path),
            "--device",
            "cpu",
            "--mode",
            "oracle",
            "--decode-chunk-size",
            "2",
        ],
    )
    evaluation.main()
    assert (tmp_path / "frame_position.png").stat().st_size > 1000
    assert len((tmp_path / "frames.csv").read_text().splitlines()) == 4
    import json

    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["metrics"]["oracle_matched"]["by_position"]["2"][
        "delta_dice"
    ] == pytest.approx(0.1)
    assert summary["overlap_coverage"]["overlapping"] == {
        "input_frames": 1,
        "scored_frames": {"oracle_matched": 1},
    }
    assert summary["overlap_coverage"]["nonoverlapping"]["input_frames"] == 2
    groups = summary["metrics"]["oracle_matched"]["overlap_strata"]
    assert groups["overlapping"]["overall"]["delta_dice"] == 0
    assert groups["nonoverlapping"]["overall"]["delta_dice"] == pytest.approx(0.075)
    assert groups["empty"] is None
    assert "overlap_stratum" in (tmp_path / "frames.csv").read_text().splitlines()[0]


def test_temporal_overlap_groups_use_visible_boxes_even_without_masks():
    sample = overlap_sample()
    sample["mask_valid"][0, 1] = False  # Box-only companion still intersects.
    assert evaluation.clip_overlap_strata(sample, 0.0) == [
        "overlapping",
        "nonoverlapping",
        "nonoverlapping",
    ]
    assert evaluation.clip_overlap_strata(sample, 0.5) == ["nonoverlapping"] * 3
    sample["visible"][0, 1] = False
    sample["visible"][2] = False
    assert evaluation.clip_overlap_strata(sample, 0.0) == [
        "nonoverlapping",
        "nonoverlapping",
        "empty",
    ]


def test_overlap_summary_keeps_paired_deltas_positions_and_video_weighting():
    rows = [
        evaluation.frame_record(
            "oracle",
            ClipSpec("long", 0, 3, 1),
            position,
            track,
            (0.5, 0.4),
            (0.7, 0.5),
            overlap_stratum="overlapping",
        )
        for position in (0, 1)
        for track in ("a", "b")
    ]
    rows.append(
        evaluation.frame_record(
            "oracle",
            ClipSpec("short", 0, 3, 1),
            2,
            "a",
            (0.5, 0.4),
            (0.3, 0.3),
            overlap_stratum="overlapping",
        )
    )
    rows.append(
        evaluation.frame_record(
            "oracle",
            ClipSpec("short", 0, 3, 1),
            1,
            "a",
            (0.5, 0.4),
            (0.5, 0.4),
            overlap_stratum="nonoverlapping",
        )
    )
    groups = evaluation.summarize_frames(rows)["oracle"]["overlap_strata"]
    overlap = groups["overlapping"]
    assert overlap["overall"]["count"] == 5
    assert overlap["overall"]["frames"] == 3
    assert overlap["overall"]["delta_dice"] == pytest.approx(0.12)
    assert overlap["equal_video_delta_dice"] == pytest.approx(0)
    assert overlap["subsequent_frames"]["delta_dice"] == pytest.approx(0.2 / 3)
    assert overlap["by_position"]["2"]["count"] == 1
    assert groups["nonoverlapping"]["overall"]["delta_dice"] == 0
    assert groups["empty"] is None


def test_runtime_diagnostics_expose_excluded_overlapping_frames():
    sample = overlap_sample()
    prediction = SimpleNamespace(scores=torch.empty(0))
    model = SimpleNamespace(
        reset=lambda: None,
        device=torch.device("cpu"),
        base=SimpleNamespace(
            infer_frame=lambda frame: SimpleNamespace(instances=prediction),
            mask_threshold=0.5,
        ),
        infer_frame=lambda frame: SimpleNamespace(selected=None, tracks=()),
    )
    diagnostics = []
    rows = evaluation.runtime_clip(
        model, sample, ClipSpec("v", 0, 3, 1), diagnostics=diagnostics
    )
    assert [row["overlap_stratum"] for row in diagnostics] == [
        "overlapping",
        "nonoverlapping",
        "nonoverlapping",
    ]
    assert [row["visible_targets"] for row in diagnostics] == [2, 2, 1]
    assert len(rows) == 1
    assert rows[0]["position"] == 2
    assert rows[0]["overlap_stratum"] == "nonoverlapping"
    chunk_diagnostics = []
    spec = ClipSpec("v", 0, 3, 1)
    chunk_rows = []
    for offset, end in ((0, 2), (2, 3)):
        chunk_rows.extend(
            evaluation.runtime_clip(
                model,
                slice_sample(sample, offset, end),
                spec,
                diagnostics=chunk_diagnostics,
                position_offset=offset,
            )
        )
    assert chunk_rows == rows
    assert chunk_diagnostics == diagnostics
    model.base.device = model.device
    full_base = evaluation.stateless_clip(model.base, sample, spec)
    chunk_base = evaluation.stateless_clip(model.base, slice_sample(sample, 0, 2), spec)
    chunk_base += evaluation.stateless_clip(
        model.base, slice_sample(sample, 2, 3), spec, position_offset=2
    )
    assert chunk_base == full_base
    # With a box-only companion there is one scorable target in the overlap frame.
    sample["mask_valid"][0, 1] = False
    rows = evaluation.runtime_clip(model, sample, ClipSpec("v", 0, 3, 1))
    assert rows[0]["overlap_stratum"] == "overlapping"
    assert rows[0]["base_dice"] == rows[0]["temporal_dice"] == 0


@pytest.mark.parametrize("threshold", ["-0.1", "1.1", "nan"])
def test_temporal_cli_rejects_invalid_overlap_threshold(
    monkeypatch, tmp_path, threshold
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate",
            "--dataset-path",
            "unused",
            "--base-model",
            "unused",
            "--mode",
            "base",
            "--output-dir",
            str(tmp_path),
            "--overlap-iou-threshold",
            threshold,
        ],
    )
    with pytest.raises(SystemExit, match="2"):
        evaluation.main()


@pytest.mark.parametrize("length", [2, 4, 8, 16, 32, 64, 0])
def test_exhaustive_length_sweep_preserves_identical_frames_including_tails(length):
    dataset = SimpleNamespace(
        frame_indices={"v": [*range(13), *range(20, 24)]},
        sequence_ids={
            "v": {i: "a" if i < 13 else "b" for i in [*range(13), *range(20, 24)]}
        },
    )
    clips = evaluation.evaluation_clips(
        dataset, length, clips_per_video=1, all_frames=True
    )
    frames = [i for spec in clips for i in spec.frame_indices]
    assert frames == [*range(13), *range(20, 24)]
    assert all(spec.frame_indices[-1] < 13 or spec.start >= 20 for spec in clips)
    if length == 4:
        assert any(spec.length == 1 for spec in clips)
