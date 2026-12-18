"""Paired sequential temporal evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
import torch
import torch.nn.functional as F

from flowsis.base import FlowSISBase
from flowsis.base_checkpoint import load_base
from flowsis.cli.eval.profile_base import synchronize
from flowsis.cli.eval.temporal_candidate_audit import CandidateAudit
from flowsis.cli.train.train_temporal import (
    _base_sequence,
    _label_names,
    select_training_observations,
)
from flowsis.data.loaders import load_local_dataset, temporal_dataset_view
from flowsis.data.temporal import ClipSpec, TemporalClipDataset, collate_temporal_clips
from flowsis.matching import box_overlap_stratum
from flowsis.pretrained.flow import PTLFlowEstimator, load_flow_estimator
from flowsis.temporal import TemporalRefinementBranch, resize_flow
from flowsis.temporal_checkpoint import load_temporal_checkpoint
from flowsis.temporal_model import FlowSISTemporal


class FrameMetric(TypedDict):
    mode: str
    video_id: str
    clip_start: int
    position: int
    frame_index: int
    track_id: str
    overlap_stratum: str
    base_dice: float
    temporal_dice: float
    delta_dice: float
    base_iou: float
    temporal_iou: float
    delta_iou: float


class ClipSample(TypedDict):
    frames: torch.Tensor
    masks: torch.Tensor
    boxes: torch.Tensor
    labels: torch.Tensor
    mask_valid: torch.Tensor
    visible: torch.Tensor
    ignore: torch.Tensor
    track_ids: tuple[str, ...]


@dataclass
class OracleHistory:
    frame: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    hidden: torch.Tensor | None = None
    classes: torch.Tensor | None = None
    features: torch.Tensor | None = None
    age: torch.Tensor | None = None


class GroupSummary(TypedDict):
    overall: dict[str, float]
    subsequent_frames: dict[str, float] | None
    per_video: dict[str, dict[str, float]]
    by_position: dict[str, dict[str, float]]
    equal_video_delta_dice: float


class ModeSummary(GroupSummary):
    overlap_strata: dict[str, GroupSummary | None]


OVERLAP_STRATA = ("overlapping", "nonoverlapping", "empty", "unknown")


def clip_overlap_strata(sample: ClipSample, threshold: float) -> list[str]:
    """Include visible box-only companions even when their masks cannot be scored."""
    boxes = sample["boxes"]
    valid = sample["visible"] & (boxes[..., 2:] > boxes[..., :2]).all(dim=-1)
    return [
        box_overlap_stratum(frame_boxes[frame_valid], threshold)
        for frame_boxes, frame_valid in zip(boxes, valid, strict=True)
    ]


def evaluation_clips(
    dataset: TemporalClipDataset,
    length: int,
    clips_per_video: int,
    *,
    all_frames: bool = False,
) -> list[ClipSpec]:
    """Evenly select disjoint chunks without crossing export interval boundaries."""
    result = []
    for video, indices in sorted(dataset.frame_indices.items()):
        runs: list[list[int]] = []
        for index in sorted(indices):
            if (
                not runs
                or index != runs[-1][-1] + 1
                or dataset.sequence_ids[video][index]
                != dataset.sequence_ids[video][runs[-1][-1]]
            ):
                runs.append([])
            runs[-1].append(index)
        candidates = [
            ClipSpec(video, run[offset], min(length or len(run), len(run) - offset), 1)
            for run in runs
            for offset in range(0, len(run), length or len(run))
            if all_frames or len(run) - offset >= 2
        ]
        if all_frames:
            result.extend(candidates)
            continue
        count = min(clips_per_video, len(candidates))
        positions = np.linspace(0, len(candidates) - 1, count, dtype=int)
        result.extend(candidates[int(index)] for index in positions)
    return result


def mask_metrics(
    logits: torch.Tensor | None,
    target: torch.Tensor,
    ignore: torch.Tensor,
    threshold: float,
) -> tuple[float, float]:
    if logits is None:
        return 0.0, 0.0  # Missing/wrong-class runtime selections count as misses.
    values = F.interpolate(
        logits.reshape(1, 1, *logits.shape[-2:]).float(),
        size=target.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    if not torch.isfinite(values).all():
        raise FloatingPointError("Nonfinite mask logits in temporal evaluation.")
    valid = ~ignore.bool()
    prediction = (values.sigmoid() >= threshold) & valid
    truth = target.bool() & valid
    intersection = float((prediction & truth).sum())
    total = float(prediction.sum() + truth.sum())
    union = float((prediction | truth).sum())
    return (2 * intersection + 1) / (total + 1), (intersection + 1) / (union + 1)


def frame_record(
    mode: str,
    spec: ClipSpec,
    position: int,
    track: str,
    base: tuple[float, float],
    temporal: tuple[float, float],
    *,
    overlap_stratum: str = "unknown",
) -> FrameMetric:
    return {
        "mode": mode,
        "video_id": spec.video_id,
        "clip_start": spec.start,
        "position": position,
        "frame_index": spec.frame_indices[position],
        "track_id": track,
        "overlap_stratum": overlap_stratum,
        "base_dice": base[0],
        "temporal_dice": temporal[0],
        "delta_dice": temporal[0] - base[0],
        "base_iou": base[1],
        "temporal_iou": temporal[1],
        "delta_iou": temporal[1] - base[1],
    }


@torch.inference_mode()
def oracle_clip(
    base: FlowSISBase,
    flow: PTLFlowEstimator,
    temporal: TemporalRefinementBranch,
    sample: ClipSample,
    spec: ClipSpec,
    *,
    overlap_iou_threshold: float = 0.0,
    observed_only: bool = False,
    position_offset: int = 0,
    history: OracleHistory | None = None,
) -> list[FrameMetric]:
    """GT query/track matching isolates refinement from runtime association."""
    batch = collate_temporal_clips([sample])
    strata = clip_overlap_strata(sample, overlap_iou_threshold)
    track_count = batch["labels"].shape[-1]
    if track_count == 0:
        return []
    history = history if history is not None else OracleHistory()
    previous_frame = history.frame
    previous_logits, previous_hidden = history.logits, history.hidden
    previous_classes, previous_features = history.classes, history.features
    observation_age = (
        history.age
        if history.age is not None
        else torch.zeros(track_count, device=base.device)
    )
    rows = []
    for local_position in range(len(sample["frames"])):
        position = position_offset + local_position
        frame = batch["frames"][:, local_position].to(base.device)
        timestamp = slice(local_position, local_position + 1)
        output = _base_sequence(base, frame[:, None], train_head=False)
        logits, scores, classes, observed = select_training_observations(
            output,
            batch["labels"][:, timestamp].to(base.device),
            batch["boxes"][:, timestamp].to(base.device),
            batch["base_valid"][:, timestamp].to(base.device),
            **({"runtime_scores": True} if temporal.runtime_observation_scores else {}),
        )
        logits, scores = logits[0, 0], scores[0, 0]
        classes, observed = classes[0, 0], observed[0, 0]
        features = output.pixel_features[:, 0].expand(track_count, -1, -1, -1)
        if position == 0:
            refined = torch.where(
                observed[:, None, None, None], logits, temporal.missing_base_logit
            )
            previous_hidden = logits.new_zeros(
                (track_count, temporal.hidden_channels, *logits.shape[-2:])
            )
            previous_classes = classes
        elif temporal.current_frame_only:
            refined, _ = temporal.refine_current(
                frame.expand(track_count, -1, -1, -1),
                logits,
                current_features=features,
                observation_valid=observed,
                observation_score=scores,
            )
        else:
            assert previous_classes is not None and previous_logits is not None
            assert previous_hidden is not None and previous_features is not None
            assert previous_frame is not None
            agreement = 1 - 0.5 * (classes - previous_classes).abs().sum(-1)
            backward = flow(frame, previous_frame)
            observation_age = observation_age + spec.stride
            result = temporal(
                frame.expand(track_count, -1, -1, -1),
                previous_frame.expand(track_count, -1, -1, -1),
                logits,
                previous_logits,
                resize_flow(backward, logits.shape[-2:]).expand(
                    track_count, -1, -1, -1
                ),
                current_features=features,
                previous_features=previous_features,
                previous_hidden=previous_hidden,
                observation_valid=observed,
                observation_score=scores,
                class_agreement=torch.where(observed, agreement, 0.0),
                frame_delta=logits.new_full((track_count,), spec.stride),
                history_age=observation_age,
            )
            refined, previous_hidden = result.final_logits, result.hidden_state
            previous_classes = torch.where(observed[:, None], classes, previous_classes)
        observation_age = torch.where(observed, 0.0, observation_age)
        for track in range(track_count):
            target = batch["masks"][0, local_position, track].to(base.device)
            ignore = batch["ignore"][0, local_position].to(base.device)
            if (
                not batch["mask_valid"][0, local_position, track]
                or not (target.bool() & ~ignore.bool()).any()
                or (observed_only and (position == 0 or not observed[track]))
            ):
                continue
            rows.append(
                frame_record(
                    "oracle_matched",
                    spec,
                    position,
                    sample["track_ids"][track],
                    mask_metrics(
                        logits[track] if observed[track] else None,
                        target,
                        ignore,
                        base.mask_threshold,
                    ),
                    mask_metrics(refined[track], target, ignore, base.mask_threshold),
                    overlap_stratum=strata[local_position],
                )
            )
        previous_frame, previous_logits, previous_features = frame, refined, features
    history.frame, history.logits, history.hidden = (
        previous_frame,
        previous_logits,
        previous_hidden,
    )
    history.classes, history.features, history.age = (
        previous_classes,
        previous_features,
        observation_age,
    )
    return rows


@torch.inference_mode()
def runtime_clip(
    model: FlowSISTemporal,
    sample: ClipSample,
    spec: ClipSpec,
    *,
    diagnostics: list[dict[str, object]] | None = None,
    background_valid: list[bool] | None = None,
    image_paths: Sequence[str] | None = None,
    overlap_iou_threshold: float = 0.0,
    candidate_audit: CandidateAudit | None = None,
    timings: dict[str, list[float]] | None = None,
    position_offset: int = 0,
) -> list[FrameMetric]:
    """Compare stateless top-score base selection with actual temporal selection."""
    if position_offset == 0:
        model.reset()
    strata = clip_overlap_strata(sample, overlap_iou_threshold)
    rows = []
    for local_position, rgb in enumerate(sample["frames"]):
        position = position_offset + local_position
        bgr = (rgb.permute(1, 2, 0).numpy()[..., ::-1] * 255).round().astype(np.uint8)
        bgr = np.ascontiguousarray(bgr)
        if timings is not None:
            synchronize(model.device)
            started = time.perf_counter()
        prediction = model.base.infer_frame(bgr).instances
        if timings is not None:
            synchronize(model.device)
            now = time.perf_counter()
            timings["base"].append(1000 * (now - started))
            started = now
        refined = (
            model.infer_frame(bgr, capture_candidates=True)
            if candidate_audit is not None
            else model.infer_frame(bgr)
        )  # Ground truth is used only after inference.
        if timings is not None:
            synchronize(model.device)
            timings["tracked"].append(1000 * (time.perf_counter() - started))
        valid = sample["mask_valid"][local_position] & sample["visible"][local_position]
        targets = torch.nonzero(valid, as_tuple=False).flatten()
        annotated_empty = bool(background_valid and background_valid[local_position])
        if candidate_audit is not None:
            occluded = (
                (
                    ~sample["visible"][local_position]
                    & (sample["labels"][local_position] >= 0)
                )
                .nonzero()
                .flatten()
            )
            candidate_audit.add_frame(
                prediction,
                refined,
                sample["masks"][local_position, targets],
                sample["labels"][local_position, targets],
                tuple(sample["track_ids"][int(track)] for track in targets),
                sample["ignore"][local_position],
                video=spec.video_id,
                clip_start=spec.start,
                frame=spec.frame_indices[position],
                overlap=strata[local_position],
                annotated_empty=annotated_empty,
                mask_threshold=model.base.mask_threshold,
                occluded_ids=tuple(
                    sample["track_ids"][int(track)] for track in occluded
                ),
            )
        if diagnostics is not None:
            selected = refined.selected
            selected_track = next(
                (
                    t
                    for t in getattr(refined, "tracks", ())
                    if selected is not None and t.track_id == selected.track_id
                ),
                None,
            )
            chosen = (
                int(prediction.scores.argmax()) if prediction.scores.numel() else None
            )
            query_indices = getattr(prediction, "query_indices", None)
            diagnostics.append(
                {
                    "video_id": spec.video_id,
                    "clip_start": spec.start,
                    "frame_index": spec.frame_indices[position],
                    "position": position,
                    "overlap_stratum": strata[local_position],
                    "visible_targets": targets.numel(),
                    "annotated_empty": annotated_empty,
                    "target_label": (
                        int(sample["labels"][local_position, int(targets[0])])
                        if targets.numel() == 1
                        else None
                    ),
                    "base_label": (
                        int(prediction.labels[chosen]) if chosen is not None else None
                    ),
                    "base_score": (
                        float(prediction.scores[chosen]) if chosen is not None else None
                    ),
                    "selected_label": selected.label if selected else None,
                    "selected_query": selected.index if selected else None,
                    "selected_track_id": selected.track_id if selected else None,
                    "selected_score": selected.score if selected else None,
                    "used_base_fallback": getattr(refined, "used_base_fallback", False),
                    "base_fallback_reason": getattr(
                        refined, "base_fallback_reason", None
                    ),
                    "fallback_mask_source": getattr(
                        refined, "fallback_mask_source", None
                    ),
                    "selected_track_misses": (
                        selected_track.misses if selected_track is not None else None
                    ),
                    "history_reliability": (
                        getattr(refined, "history_reliability_by_track", {}).get(
                            selected.track_id
                        )
                        if selected is not None
                        and not getattr(refined, "used_base_fallback", False)
                        else None
                    ),
                    "image_path": (
                        image_paths[local_position] if image_paths is not None else ""
                    ),
                    "base_query": (
                        int(query_indices[chosen])
                        if chosen is not None and query_indices is not None
                        else None
                    ),
                    "tracks": json.dumps(
                        [
                            {
                                "id": track.track_id,
                                "label": track.label,
                                "query": track.last_detection_index,
                                "hits": track.hits,
                                "misses": track.misses,
                                "confirmed": track.is_confirmed,
                                "score": track.score,
                                "box": track.box,
                            }
                            for track in getattr(refined, "tracks", ())
                        ]
                    ),
                }
            )
        if targets.numel() != 1:
            continue  # A unique visible target is required for this policy comparison.
        track = int(targets[0])
        target = sample["masks"][local_position, track].to(model.device)
        ignore = sample["ignore"][local_position].to(model.device)
        if not (target.bool() & ~ignore.bool()).any():
            continue
        label = int(sample["labels"][local_position, track])
        base_logits = None
        if prediction.scores.numel():
            chosen = int(prediction.scores.argmax())
            if int(prediction.labels[chosen]) == label:
                base_logits = prediction.mask_logits[chosen]
        temporal_logits = None
        if (
            refined.selected is not None
            and refined.selected.label == label
            and refined.selected.track_id is not None
        ):
            temporal_logits = refined.logits_by_track.get(refined.selected.track_id)
        rows.append(
            frame_record(
                "runtime_single_target",
                spec,
                position,
                sample["track_ids"][track],
                mask_metrics(base_logits, target, ignore, model.base.mask_threshold),
                mask_metrics(
                    temporal_logits, target, ignore, model.base.mask_threshold
                ),
                overlap_stratum=strata[local_position],
            )
        )
    return rows


@torch.inference_mode()
def stateless_clip(
    base: FlowSISBase,
    sample: ClipSample,
    spec: ClipSpec,
    *,
    overlap_iou_threshold: float = 0.0,
    position_offset: int = 0,
) -> list[FrameMetric]:
    rows = []
    strata = clip_overlap_strata(sample, overlap_iou_threshold)
    for local_position, rgb in enumerate(sample["frames"]):
        position = position_offset + local_position
        bgr = np.ascontiguousarray(
            (rgb.permute(1, 2, 0).numpy()[..., ::-1] * 255).round().astype(np.uint8)
        )
        prediction = base.infer_frame(bgr).instances
        targets = torch.nonzero(
            sample["mask_valid"][local_position] & sample["visible"][local_position],
            as_tuple=False,
        ).flatten()
        if targets.numel() != 1:
            continue
        track = int(targets[0])
        target = sample["masks"][local_position, track].to(base.device)
        ignore = sample["ignore"][local_position].to(base.device)
        if not (target.bool() & ~ignore.bool()).any():
            continue
        logits = None
        if prediction.scores.numel():
            query = int(prediction.scores.argmax())
            if int(prediction.labels[query]) == int(
                sample["labels"][local_position, track]
            ):
                logits = prediction.mask_logits[query]
        metrics = mask_metrics(logits, target, ignore, base.mask_threshold)
        rows.append(
            frame_record(
                "runtime_single_target",
                spec,
                position,
                sample["track_ids"][track],
                metrics,
                metrics,
                overlap_stratum=strata[local_position],
            )
        )
    return rows


def summarize_frames(rows: list[FrameMetric]) -> dict[str, ModeSummary]:
    def mean_metrics(group: list[FrameMetric]) -> dict[str, float]:
        values = [cast(Mapping[str, object], row) for row in group]
        return {
            "count": len(group),
            "frames": len({(row["video_id"], row["frame_index"]) for row in group}),
            "videos": len({row["video_id"] for row in group}),
            "delta_dice_std": statistics.pstdev(row["delta_dice"] for row in group),
            **{
                key: sum(float(cast(float, row[key])) for row in values) / len(group)
                for key in (
                    "base_dice",
                    "temporal_dice",
                    "delta_dice",
                    "base_iou",
                    "temporal_iou",
                    "delta_iou",
                )
            },
            "improved_fraction": sum(row["delta_dice"] > 1e-6 for row in group)
            / len(group),
            "worsened_fraction": sum(row["delta_dice"] < -1e-6 for row in group)
            / len(group),
        }

    def summarize_group(selected: list[FrameMetric]) -> GroupSummary:
        videos: dict[str, list[FrameMetric]] = defaultdict(list)
        positions: dict[int, list[FrameMetric]] = defaultdict(list)
        for row in selected:
            videos[row["video_id"]].append(row)
            positions[row["position"]].append(row)
        return {
            "overall": mean_metrics(selected),
            "subsequent_frames": (
                mean_metrics([r for r in selected if r["position"] > 0])
                if any(r["position"] > 0 for r in selected)
                else None
            ),
            "per_video": {key: mean_metrics(group) for key, group in videos.items()},
            "by_position": {
                str(key): mean_metrics(group)
                for key, group in sorted(positions.items())
            },
            "equal_video_delta_dice": sum(
                float(mean_metrics(group)["delta_dice"]) for group in videos.values()
            )
            / len(videos),
        }

    result: dict[str, ModeSummary] = {}
    for mode in sorted({row["mode"] for row in rows}):
        selected = [row for row in rows if row["mode"] == mode]
        groups = {
            stratum: [row for row in selected if row["overlap_stratum"] == stratum]
            for stratum in OVERLAP_STRATA
        }
        result[mode] = {
            **summarize_group(selected),
            "overlap_strata": {
                stratum: summarize_group(group) if group else None
                for stratum, group in groups.items()
            },
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--temporal-model")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--clip-length", type=int, default=16)
    parser.add_argument(
        "--decode-chunk-size",
        type=int,
        default=16,
        help="Maximum frames decoded together during sequential evaluation; does not change state reset boundaries.",
    )
    parser.add_argument("--clips-per-video", type=int, default=6)
    parser.add_argument(
        "--mode", choices=("both", "oracle", "runtime", "base"), default="both"
    )
    parser.add_argument("--flow-model", default="raft_small")
    parser.add_argument("--flow-checkpoint", default="things")
    parser.add_argument(
        "--all-frames",
        action="store_true",
        help="Evaluate every interval frame, including singleton tails; clip-length 0 means full intervals.",
    )
    parser.add_argument("--base-fallback", action="store_true")
    parser.add_argument("--stale-base-fallback", action="store_true")
    parser.add_argument(
        "--fallback-mask",
        choices=("base", "refined"),
        default="base",
        help="Return the raw or already refined mask of the same current fallback query.",
    )
    parser.add_argument("--bypass-history-gate", action="store_true")
    parser.add_argument(
        "--candidate-audit",
        action="store_true",
        help="Score accepted current and temporal masks against all visible annotated targets.",
    )
    parser.add_argument("--candidate-min-dice", type=float, default=0.5)
    parser.add_argument(
        "--association-benchmark",
        action="store_true",
        help="Audit confirmed tracks against annotated IDs and score switches, recovery and empty frames.",
    )
    parser.add_argument(
        "--state-reset-probe",
        choices=("drop", "swap"),
        help="Run a paired oracle-track recovery probe instead of normal evaluation.",
    )
    parser.add_argument("--probe-warmup", type=int, default=3)
    parser.add_argument("--probe-gap", type=int, default=2)
    parser.add_argument("--probe-window-gap", type=int)
    parser.add_argument("--probe-current-frame-model", type=Path)
    parser.add_argument("--probe-recovery", type=int, default=5)
    parser.add_argument("--skip-initial-refinement", action="store_true")
    parser.add_argument("--identity-refinement", action="store_true")
    parser.add_argument(
        "--oracle-observed-only",
        action="store_true",
        help="Score only GT-matched observations after the interval start in oracle mode.",
    )
    parser.add_argument("--measure-latency", action="store_true")
    parser.add_argument("--max-videos", type=int)
    parser.add_argument("--max-frames-per-video", type=int)
    parser.add_argument(
        "--overlap-iou-threshold",
        type=float,
        default=0.0,
        help="Group frames as overlapping when any visible ground-truth box pair "
        "has IoU strictly above this value (default: any positive intersection).",
    )
    args = parser.parse_args()
    if args.fallback_mask == "refined" and (
        not (args.base_fallback or args.stale_base_fallback)
        or args.mode not in ("runtime", "both")
        or args.state_reset_probe
    ):
        parser.error(
            "--fallback-mask refined requires runtime evaluation with fallback enabled."
        )
    if (args.candidate_audit or args.association_benchmark) and (
        args.state_reset_probe or args.mode not in ("runtime", "both")
    ):
        parser.error(
            "Candidate and association audits require normal runtime or both mode."
        )
    if not 0.0 < args.candidate_min_dice <= 1.0:
        parser.error("--candidate-min-dice must be in (0, 1].")
    if args.state_reset_probe:
        if args.mode == "base" or not args.temporal_model:
            parser.error("The state-reset probe requires a temporal checkpoint.")
        if args.probe_warmup < 2 or min(args.probe_gap, args.probe_recovery) < 1:
            parser.error(
                "The probe needs at least two warm-up frames and positive gap and recovery lengths."
            )
        window_gap = (
            args.probe_gap if args.probe_window_gap is None else args.probe_window_gap
        )
        if window_gap < args.probe_gap:
            parser.error("--probe-window-gap must be at least --probe-gap.")
        if (
            args.clip_length
            and args.clip_length < args.probe_warmup + window_gap + args.probe_recovery
        ):
            parser.error(
                "--clip-length must fit the probe warm-up, gap, and recovery windows."
            )
    elif args.probe_window_gap is not None or args.probe_current_frame_model:
        parser.error("Probe reference and window options require --state-reset-probe.")
    if not 0.0 <= args.overlap_iou_threshold <= 1.0:
        parser.error("--overlap-iou-threshold must be between 0 and 1.")
    if args.mode != "base" and not args.temporal_model:
        parser.error("--temporal-model is required except in base mode.")
    if any(
        value is not None and value < 1
        for value in (args.max_videos, args.max_frames_per_video)
    ):
        parser.error("Subset limits must be positive.")
    if (
        args.clip_length < 2 and not (args.all_frames and args.clip_length == 0)
    ) or args.clips_per_video < 1:
        parser.error("Clip length must be >=2 and clips per video positive.")
    if args.decode_chunk_size < 1:
        parser.error("Decode chunk size must be positive.")
    base = load_base(
        args.base_model, device=args.device, use_amp=False, detector_amp=False
    )
    data = load_local_dataset(args.dataset_path)
    split = temporal_dataset_view(data[args.split])

    if args.max_videos or args.max_frames_per_video:
        videos = sorted(set(split["video_id"]))[: args.max_videos]
        counts: dict[str, int] = defaultdict(int)
        indices = []
        for index in sorted(
            range(len(split)),
            key=lambda i: (split[i]["video_id"], split[i]["frame_index"]),
        ):
            row = split[index]
            video = row["video_id"]
            if video in videos and (
                args.max_frames_per_video is None
                or counts[video] < args.max_frames_per_video
            ):
                indices.append(index)
                counts[video] += 1
        split = split.select(indices)
    if _label_names(split) != base.label_names:
        raise ValueError("Dataset vocabulary does not match the base checkpoint.")
    dataset = TemporalClipDataset(split, image_size=args.image_size, training=False)
    specs = evaluation_clips(
        dataset, args.clip_length, args.clips_per_video, all_frames=args.all_frames
    )
    if not specs:
        raise ValueError("No eligible evaluation intervals.")
    flow = temporal = runtime = None
    if args.mode != "base":
        flow = (
            load_flow_estimator(args.flow_model, args.flow_checkpoint)
            .to(args.device)
            .eval()
        )
        temporal = load_temporal_checkpoint(args.temporal_model, device=args.device)
        if args.state_reset_probe and getattr(temporal, "current_frame_only", False):
            parser.error("The state-reset probe requires a recurrent checkpoint.")
        if args.bypass_history_gate:
            if temporal.history_gate is None:
                parser.error(
                    "--bypass-history-gate requires a checkpoint trained with --history-gate."
                )
            temporal.bypass_history_gate = True
        if args.identity_refinement:
            with torch.no_grad():
                temporal.propagation_strength.zero_()
                temporal.residual_strength.zero_()
        options = {}
        if (
            args.base_fallback
            or args.skip_initial_refinement
            or args.stale_base_fallback
        ):
            options = {
                "base_fallback": args.base_fallback,
                "stale_base_fallback": args.stale_base_fallback,
                "fallback_mask": args.fallback_mask,
                "skip_initial_refinement": args.skip_initial_refinement,
            }
        if not args.state_reset_probe:
            if args.identity_refinement and not (
                args.candidate_audit
                or args.association_benchmark
                or args.skip_initial_refinement
            ):
                options["identity_refinement"] = True
            runtime = FlowSISTemporal(base, flow, temporal, **options)
    if args.state_reset_probe:
        from flowsis.cli.eval.temporal_state_probe import probe_clip, write_probe

        assert flow is not None and temporal is not None
        current = None
        if args.probe_current_frame_model:
            current = load_temporal_checkpoint(
                args.probe_current_frame_model, device=args.device
            )
            if (
                not current.current_frame_only
                or current.feature_channels != temporal.feature_channels
                or current.runtime_observation_scores
                != temporal.runtime_observation_scores
            ):
                parser.error(
                    "Use a current-frame checkpoint with matching features and score inputs."
                )
        probe_rows = []
        window_length = (
            args.probe_warmup
            + (args.probe_window_gap or args.probe_gap)
            + args.probe_recovery
        )
        probe_chunk_size = max(args.decode_chunk_size, 2 * window_length - 1)
        for spec in specs:
            # Overlap by a complete window minus one frame so the first eligible
            # probe is the same even when it spans a decode boundary.
            for offset, chunk in dataset.iter_chunks(
                spec, probe_chunk_size, overlap=window_length - 1
            ):
                result = probe_clip(
                    base,
                    flow,
                    temporal,
                    cast(ClipSample, chunk),
                    spec,
                    corruption=args.state_reset_probe,
                    warmup=args.probe_warmup,
                    gap=args.probe_gap,
                    recovery=args.probe_recovery,
                    window_gap=args.probe_window_gap,
                    current=current,
                    position_offset=offset,
                )
                if result:
                    probe_rows.extend(result)
                    break
        write_probe(
            args.output_dir,
            probe_rows,
            config={
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            clips=len(specs),
        )
        print(
            f"Probed {sum(row['phase'] == 'recovery' and row['offset'] == 0 for row in probe_rows)} events across {len(specs)} clips."
        )
        return
    diagnostics: list[dict[str, object]] = []
    timings: dict[str, list[float]] | None = (
        {"base": [], "tracked": []} if args.measure_latency else None
    )
    rows: list[FrameMetric] = []
    candidate_audit = (
        CandidateAudit(args.candidate_min_dice, association=args.association_benchmark)
        if args.candidate_audit or args.association_benchmark
        else None
    )
    input_overlap_counts = dict.fromkeys(OVERLAP_STRATA, 0)
    for spec in specs:
        history = OracleHistory()
        oracle_rows: list[FrameMetric] = []
        other_rows: list[FrameMetric] = []
        for offset, chunk in dataset.iter_chunks(spec, args.decode_chunk_size):
            sample = cast(ClipSample, chunk)
            for stratum in clip_overlap_strata(sample, args.overlap_iou_threshold):
                input_overlap_counts[stratum] += 1
            if args.mode in ("both", "oracle"):
                assert flow is not None and temporal is not None
                oracle_rows.extend(
                    oracle_clip(
                        base,
                        flow,
                        temporal,
                        sample,
                        spec,
                        overlap_iou_threshold=args.overlap_iou_threshold,
                        observed_only=args.oracle_observed_only,
                        position_offset=offset,
                        history=history,
                    )
                )
            if args.mode in ("both", "runtime"):
                assert runtime is not None
                indices = spec.frame_indices[offset : offset + len(sample["frames"])]
                empty = [
                    not dataset.rows[(spec.video_id, index)].get("objects")
                    and dataset.rows[(spec.video_id, index)].get("base_eligible", False)
                    for index in indices
                ]
                other_rows.extend(
                    runtime_clip(
                        runtime,
                        sample,
                        spec,
                        diagnostics=diagnostics,
                        background_valid=empty,
                        image_paths=[
                            str(
                                dataset.rows[(spec.video_id, index)].get(
                                    "image_path", ""
                                )
                            )
                            for index in indices
                        ],
                        overlap_iou_threshold=args.overlap_iou_threshold,
                        candidate_audit=candidate_audit,
                        timings=timings,
                        position_offset=offset,
                    )
                )
            if args.mode == "base":
                other_rows.extend(
                    stateless_clip(
                        base,
                        sample,
                        spec,
                        overlap_iou_threshold=args.overlap_iou_threshold,
                        position_offset=offset,
                    )
                )
        rows.extend(oracle_rows)
        rows.extend(other_rows)
        print(
            f"Evaluated {spec.video_id} start={spec.start} length={spec.length}",
            flush=True,
        )
    if candidate_audit is not None:
        candidate_audit.write(args.output_dir)
    if not rows and candidate_audit is None:
        raise ValueError(
            "No visible mask-valid evaluation targets for the requested mode."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_by_mode = summarize_frames(rows)
    if diagnostics:
        with (args.output_dir / "runtime_diagnostics.csv").open(
            "w", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(diagnostics[0]))
            writer.writeheader()
            writer.writerows(diagnostics)
    summary = {
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "label_names": list(base.label_names),
        "clips": len(specs),
        "input_frames": sum(spec.length for spec in specs),
        "overlap_coverage": {
            stratum: {
                "input_frames": input_overlap_counts[stratum],
                "scored_frames": {
                    mode: (
                        metrics["overlap_strata"][stratum]["overall"]["frames"]
                        if metrics["overlap_strata"][stratum] is not None
                        else 0
                    )
                    for mode, metrics in metrics_by_mode.items()
                },
            }
            for stratum in OVERLAP_STRATA
        },
        "runtime_coverage": {
            "frames": len(diagnostics),
            "annotated_empty_frames": sum(
                bool(row["annotated_empty"]) for row in diagnostics
            ),
            "selected_on_annotated_empty": sum(
                bool(row["annotated_empty"]) and row["selected_label"] is not None
                for row in diagnostics
            ),
        },
        "metrics": metrics_by_mode,
        **(
            {
                "inference_median_ms": {
                    name: statistics.median(values[10:] or values)
                    for name, values in timings.items()
                    if values
                }
            }
            if timings is not None
            else {}
        ),
        "notes": [
            "Paired comparisons on identical frames; state resets at each disjoint clip/interval boundary.",
            "Oracle mode uses GT matching and seeds frame 0 from base logits without refinement.",
            "Runtime compares top-score stateless base to the actual temporal selector, including confirmation warm-up misses.",
            "Runtime scores only frames with one visible mask-valid target; missing/wrong-class selections score zero.",
            "Later positions can have fewer videos; use counts, paired deltas and per-video results, not raw frame-0 comparisons.",
            "Frames within a recording are correlated; no frame-level significance claims are made.",
            "Overlap uses visible, positive-area ground-truth boxes, including box-only companions; box intersection is an occlusion proxy.",
            "Overlap strata preserve paired comparisons and frame positions without resetting state when overlap changes; unsupported groups are null.",
        ],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not rows:
        return  # An audit can cover only multi-tool or reviewed empty frames.
    if rows:
        with (args.output_dir / "frames.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    for mode, metrics in metrics_by_mode.items():
        positions = metrics["by_position"]
        x = [int(key) for key in positions]
        for label, style in (("base_dice", "--"), ("temporal_dice", "-")):
            axes[0].plot(
                x,
                [v[label] for v in positions.values()],
                style,
                label=f"{mode}: {label}",
            )
        axes[1].plot(x, [v["delta_dice"] for v in positions.values()], label=mode)
        axes[2].step(
            x, [v["count"] for v in positions.values()], where="mid", label=mode
        )
    axes[2].set(
        ylabel="Scored targets/snippets", xlabel="Frame position since state reset"
    )
    axes[0].set(ylabel="Mean Dice", xlabel="Frame position since state reset")
    axes[1].set(
        ylabel="Paired temporal − base Dice", xlabel="Frame position since state reset"
    )
    axes[1].axhline(0, color="grey", linewidth=1)
    for axis in axes:
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(args.output_dir / "frame_position.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
