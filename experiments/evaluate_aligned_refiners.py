"""Score saved heads and refiners on the native annotation pixel grid."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Callable
from functools import partial
from pathlib import Path
from statistics import mean
from typing import TypedDict

import torch
from datasets import Dataset, DatasetDict

from flowsis.base_checkpoint import load_base
from flowsis.cli.eval.evaluate_base import _box_iou
from flowsis.cli.eval.evaluate_temporal import evaluation_clips, mask_metrics
from flowsis.cli.train.train_temporal import _label_names
from flowsis.data.loaders import load_local_dataset, temporal_dataset_view
from flowsis.data.temporal import ClipSpec, TemporalClipDataset
from flowsis.pretrained.flow import load_flow_estimator
from flowsis.temporal_checkpoint import load_temporal_checkpoint
from flowsis.temporal_model import FlowSISTemporal

MATCHED = Path("outputs/benchmarks/matched-flowsis-data-f5ff0cb24f2a/training-data")
BASE = Path(
    "outputs/overnight/matched-flowsis-20261212-143833-cIyd5u/training/base/overlap25/best"
)
OVERNIGHT = Path("outputs/experiments/head-and-history-overnight")
ARMS = ("base", "continued", "current", "recurrent")
OBSERVATION_GAPS = ("detector_miss", "selection_miss", "occluded")


class FrameResult(TypedDict):
    video_id: str
    frame_index: int
    clip_start: int
    target_id: str | None
    event: str
    selected_query: int | None
    selected_track_id: int | None
    dice: dict[str, float] | None
    foreground: dict[str, bool]
    gap_offset: int | None
    recovery_after: str | None
    recovery_offset: int | None
    empty_offset: int | None


def split_overlap(train: Dataset, evaluation: Dataset) -> dict[str, list[str]]:
    overlap = {}
    for field in (
        "video_id",
        "capture_session_id",
        "sample_id",
        "video_path",
        "image_id",
    ):
        if field in train.column_names and field in evaluation.column_names:
            overlap[field] = sorted(
                {str(value) for value in train[field] if value}
                & {str(value) for value in evaluation[field] if value}
            )
    return overlap


def annotate_recovery(rows: list[FrameResult]) -> None:
    """Link only reviewed, consecutive frames within a single interval."""
    track = gap = recovered_from = None
    gap_offset = recovery_offset = empty_offset = 0
    last_label_was_present = False
    for row in rows:
        event, target = row["event"], row["target_id"]
        if event == "observed":
            if target != track:
                gap = recovered_from = None
            if gap:
                recovered_from, gap = gap, None
                recovery_offset = 0
            gap_offset = 0
            if recovered_from and recovery_offset < 5:
                recovery_offset += 1
                row["recovery_after"] = recovered_from
                row["recovery_offset"] = recovery_offset
            track = target
            empty_offset = 0
        elif event in OBSERVATION_GAPS and target == track and track is not None:
            gap = "occluded" if event == "occluded" else gap or event
            gap_offset += 1
            row["gap_offset"] = gap_offset
            recovered_from = None
            empty_offset = 0
        elif event == "reviewed_empty" and (last_label_was_present or empty_offset):
            empty_offset += 1
            row["empty_offset"] = empty_offset
            track = gap = recovered_from = None
        else:
            track = gap = recovered_from = None
            gap_offset = recovery_offset = empty_offset = 0
        last_label_was_present = event in (*OBSERVATION_GAPS, "observed")


def summarize(rows: list[FrameResult]) -> dict[str, object]:
    scored = [score for row in rows if (score := row["dice"]) is not None]
    return {
        "frames": len(rows),
        "scored_frames": len(scored),
        "dice": (
            {arm: mean(score[arm] for score in scored) for arm in ARMS}
            if scored
            else None
        ),
        "recurrent_minus_current_dice": (
            mean(score["recurrent"] - score["current"] for score in scored)
            if scored
            else None
        ),
        "foreground_frames": {
            arm: sum(row["foreground"][arm] for row in rows) for arm in ARMS
        },
    }


def group_scores(
    rows: list[FrameResult], get_value: Callable[[FrameResult], str | int | None]
) -> dict[str, dict[str, object]]:
    groups = defaultdict(list)
    for row in rows:
        value = get_value(row)
        if value is not None:
            groups[str(value)].append(row)
    return {key: summarize(group) for key, group in sorted(groups.items())}


@torch.inference_mode()
def run(args: argparse.Namespace) -> dict[str, object]:
    data = load_local_dataset(args.dataset_path)
    training_data = load_local_dataset(args.training_dataset)
    if not isinstance(data, DatasetDict) or args.split not in data:
        raise ValueError(f"Evaluation export must contain split {args.split!r}.")
    if not isinstance(training_data, DatasetDict) or "train" not in training_data:
        raise ValueError("Training manifest must contain a train split.")
    split = temporal_dataset_view(data[args.split])
    overlap = split_overlap(training_data["train"], split)
    if args.require_independent and (
        "video_id" not in overlap or any(overlap.values())
    ):
        counts = {key: len(values) for key, values in overlap.items() if values}
        raise ValueError(
            f"Cannot verify independent recordings against the training manifest: {counts}"
        )

    base = load_base(args.base_model, device=args.device, use_amp=False)
    continued = load_base(args.continued_base, use_amp=False)
    if (
        base.label_names != _label_names(split)
        or continued.label_names != base.label_names
    ):
        raise ValueError(
            "Both bases and the evaluation dataset must share the class order."
        )
    detector_weights = continued.detector.state_dict()
    shared_weights = base.detector.state_dict()
    if detector_weights.keys() != shared_weights.keys() or any(
        not torch.equal(weight, shared_weights[name].cpu())
        for name, weight in detector_weights.items()
    ):
        raise ValueError(
            "The two bases must have identical detector weights for query replay."
        )
    continued_head = continued.head.to(base.device)
    del detector_weights, shared_weights, continued

    flow = (
        load_flow_estimator("raft_small", args.flow_checkpoint).to(base.device).eval()
    )
    current = load_temporal_checkpoint(args.current_model, device=base.device)
    recurrent = load_temporal_checkpoint(args.recurrent_model, device=base.device)
    if not current.current_frame_only or recurrent.current_frame_only:
        raise ValueError(
            "Expected a current-frame checkpoint and a recurrent checkpoint."
        )
    runtime = partial(
        FlowSISTemporal,
        base,
        flow,
        base_fallback=True,
        stale_base_fallback=True,
        fallback_mask="refined",
    )
    current_runtime = runtime(current)
    recurrent_runtime = runtime(recurrent)
    dataset = TemporalClipDataset(
        split, image_size=base.detector.image_size, training=False, native_masks=True
    )
    specs = evaluation_clips(dataset, 0, 1, all_frames=True)
    selected_videos = sorted(dataset.frame_indices)[: args.max_videos]
    rows: list[FrameResult] = []
    counts: Counter[str] = Counter()
    for spec in specs:
        if spec.video_id not in selected_videos:
            continue
        length = spec.length
        if args.max_frames_per_video is not None:
            length = min(length, args.max_frames_per_video - counts[spec.video_id])
        if length <= 0:
            continue
        current_runtime.reset()
        recurrent_runtime.reset()
        interval: list[FrameResult] = []
        for offset in range(0, length, 4):
            chunk = ClipSpec(
                spec.video_id, spec.start + offset, min(4, length - offset), 1
            )
            sample = dataset[chunk]
            for pos, frame_index in enumerate(chunk.frame_indices):
                rgb = sample["frames"][pos : pos + 1].mul(255).round().to(torch.uint8)
                inputs = base.detector.preprocess(rgb, device_preprocess=True)
                pixels = inputs["pixel_values"].to(base.device)
                pixel_mask = inputs.get("pixel_mask")
                if pixel_mask is not None:
                    pixel_mask = pixel_mask.to(base.device)
                output = base(pixels, pixel_mask=pixel_mask)
                continued_output = continued_head(output.detector)
                frame = rgb.to(device=base.device, dtype=torch.float32) / 255
                previous = recurrent_runtime.previous_frame
                backward = flow(frame, previous) if previous is not None else None
                height, width = output.mask_logits.shape[-2:]
                ref = recurrent_runtime.infer_observations(
                    output, frame, backward, output_size=(height, width)
                )
                candidate = current_runtime.infer_observations(
                    output, frame, backward, output_size=(height, width), reference=ref
                )
                selected = ref.selected
                track = next(
                    (
                        track
                        for track in ref.tracks
                        if selected and track.track_id == selected.track_id
                    ),
                    None,
                )
                query = (
                    track.last_detection_index if track and track.misses == 0 else None
                )
                masks = {
                    "base": output.mask_logits[0, query] if query is not None else None,
                    "continued": (
                        continued_output.mask_logits[0, query]
                        if query is not None
                        else None
                    ),
                    "current": (
                        candidate.logits_by_track.get(track.track_id) if track else None
                    ),
                    "recurrent": (
                        ref.logits_by_track.get(track.track_id) if track else None
                    ),
                }
                reviewed = dataset.rows[(spec.video_id, frame_index)]
                visible = sample["visible"][pos].nonzero().flatten().tolist()
                present = (sample["labels"][pos] >= 0).nonzero().flatten().tolist()
                target_id = None
                dice = None
                if not reviewed["objects"] and reviewed.get("base_eligible", False):
                    event = "reviewed_empty"
                elif len(present) == 1 and not visible:
                    event, target_id = "occluded", sample["track_ids"][present[0]]
                elif len(visible) != 1:
                    event = "multiple_visible" if visible else "unscored"
                else:
                    index = visible[0]
                    target_id = sample["track_ids"][index]
                    target = sample["masks"][pos, index].to(base.device)
                    ignore = sample["ignore"][pos].to(base.device)
                    if (
                        not sample["mask_valid"][pos, index]
                        or not (target & ~ignore).any()
                    ):
                        event = "unscored"
                    else:
                        label = int(sample["labels"][pos, index])
                        boxes = base.head.center_to_corners(
                            output.detector.query_boxes[0]
                        ).clamp(0, 1)
                        target_box = sample["boxes"][pos, index : index + 1].to(
                            base.device
                        )
                        scores, labels = (
                            output.detector.query_logits[0].sigmoid().max(dim=-1)
                        )
                        accepted = recurrent_runtime.accepted_queries(scores)
                        localized = torch.zeros_like(labels, dtype=torch.bool)
                        localized[accepted] = labels[accepted] == label
                        localized &= _box_iou(boxes, target_box)[:, 0] >= 0.5
                        if (
                            query is not None
                            and localized[query]
                            and selected
                            and selected.label == label
                        ):
                            event = "observed"
                        else:
                            event = (
                                "selection_miss" if localized.any() else "detector_miss"
                            )
                        dice = {
                            arm: mask_metrics(
                                (
                                    logits
                                    if selected and selected.label == label
                                    else None
                                ),
                                target,
                                ignore,
                                base.mask_threshold,
                            )[0]
                            for arm, logits in masks.items()
                        }
                interval.append(
                    {
                        "video_id": spec.video_id,
                        "frame_index": frame_index,
                        "clip_start": spec.start,
                        "target_id": target_id,
                        "event": event,
                        "selected_query": query,
                        "selected_track_id": track.track_id if track else None,
                        "dice": dice,
                        "foreground": {
                            arm: logits is not None
                            and bool((logits.sigmoid() >= base.mask_threshold).any())
                            for arm, logits in masks.items()
                        },
                        "gap_offset": None,
                        "recovery_after": None,
                        "recovery_offset": None,
                        "empty_offset": None,
                    }
                )
        annotate_recovery(interval)
        rows.extend(interval)
        counts[spec.video_id] += length
        print(f"Scored {spec.video_id} start={spec.start} frames={length}", flush=True)
    if not rows:
        raise ValueError("No eligible video frames.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "frames.csv").open("w", newline="") as handle:
        fields = [
            key
            for key in FrameResult.__annotations__
            if key not in ("dice", "foreground")
        ]
        writer = csv.DictWriter(
            handle,
            fieldnames=fields
            + [f"{metric}_{arm}" for metric in ("dice", "foreground") for arm in ARMS],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **{key: value for key, value in row.items() if key in fields},
                    **{f"dice_{arm}": (row["dice"] or {}).get(arm) for arm in ARMS},
                    **{f"foreground_{arm}": row["foreground"][arm] for arm in ARMS},
                }
            )
    report = {
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "dataset_fingerprint": split._fingerprint,
        "target_grid": "native_center_crop",
        "thresholds": {
            "detection_score": base.detection_threshold,
            "mask_probability": base.mask_threshold,
            "localized_box_iou": 0.5,
        },
        "training_overlap": overlap,
        "overall": summarize(rows),
        "by_event": group_scores(rows, lambda row: row["event"]),
        "by_recording": {
            video: {
                "overall": summarize(group),
                "by_event": group_scores(group, lambda row: row["event"]),
            }
            for video in counts
            if (group := [row for row in rows if row["video_id"] == video])
        },
        "recovery_by_cause": group_scores(rows, lambda row: row["recovery_after"]),
        "recovery_by_offset": group_scores(rows, lambda row: row["recovery_offset"]),
        "gap_by_offset": group_scores(rows, lambda row: row["gap_offset"]),
        "gap_events": sum(row["gap_offset"] == 1 for row in rows),
        "recovery_events": sum(row["recovery_offset"] == 1 for row in rows),
        "reviewed_empty_transitions": sum(row["empty_offset"] == 1 for row in rows),
        "empty_after_visible": summarize(
            [row for row in rows if row["empty_offset"] is not None]
        ),
    }
    (args.output_dir / "comparison.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, default=MATCHED)
    parser.add_argument("--training-dataset", type=Path, default=MATCHED)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--require-independent", action="store_true")
    parser.add_argument("--seed", type=int, choices=(42, 43), default=43)
    parser.add_argument("--base-model", type=Path, default=BASE)
    parser.add_argument("--continued-base", type=Path)
    parser.add_argument("--current-model", type=Path)
    parser.add_argument("--recurrent-model", type=Path)
    parser.add_argument("--flow-checkpoint", default="things")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-videos", type=int)
    parser.add_argument("--max-frames-per-video", type=int)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("--output-dir must be new.")
    if any(
        limit is not None and limit < 1
        for limit in (args.max_videos, args.max_frames_per_video)
    ):
        parser.error("Evaluation limits must be positive.")
    history = (
        Path("outputs/experiments/current-frame-refiner-seed42")
        if args.seed == 42
        else OVERNIGHT / "current-frame-refiner-seed43"
    )
    args.current_model = args.current_model or history / "current/temporal-best.pt"
    args.recurrent_model = (
        args.recurrent_model or history / "recurrent/temporal-best.pt"
    )
    args.continued_base = (
        args.continued_base
        or OVERNIGHT / f"base-head-capacity-seed{args.seed}/continued/best"
    )
    result = run(args)
    print(json.dumps(result["overall"], indent=2))
    print(f"Full comparison: {args.output_dir / 'comparison.json'}")


if __name__ == "__main__":
    main()
