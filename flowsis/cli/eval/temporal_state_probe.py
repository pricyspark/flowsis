"""Paired interventions on recurrent mask state."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Literal, TypedDict

import torch

from flowsis.base import FlowSISBase
from flowsis.cli.train.train_temporal import (
    _base_sequence,
    select_training_observations,
)
from flowsis.data.temporal import ClipSpec, collate_temporal_clips
from flowsis.pretrained.flow import PTLFlowEstimator
from flowsis.temporal import TemporalRefinementBranch

if TYPE_CHECKING:
    from flowsis.cli.eval.evaluate_temporal import ClipSample

Corruption = Literal["drop", "swap"]
ARMS = ("clean", "carry", "reset_logits", "reset_logits_and_hidden")


@dataclass(frozen=True)
class ProbeWindow:
    start: int
    track: int
    donors: tuple[int, ...]


@dataclass
class TrackState:
    logits: torch.Tensor
    hidden: torch.Tensor
    classes: torch.Tensor
    age: int = 0


class ProbeRow(TypedDict):
    video_id: str
    clip_start: int
    frame_index: int
    track_id: str
    phase: str
    offset: int
    base_dice: float
    clean: float
    carry: float
    reset_logits: float
    reset_logits_and_hidden: float
    current_clean: float | None
    current_corrupted: float | None


def choose_window(
    eligible: torch.Tensor,
    labels: torch.Tensor,
    boxes: torch.Tensor,
    corruption: Corruption,
    *,
    warmup: int,
    gap: int,
    recovery: int,
) -> ProbeWindow | None:
    """Choose the first fully scored window with a donor at every swap frame."""
    for start in range(warmup, len(eligible) - gap - recovery + 1):
        valid_tracks = eligible[start - warmup : start + gap + recovery].all(dim=0)
        for track in valid_tracks.nonzero().flatten().tolist():
            if corruption == "drop":
                return ProbeWindow(start, track, ())
            donors = []
            for position in range(start, start + gap):
                valid = eligible[position] & (
                    labels[position] == labels[position, track]
                )
                valid[track] = False
                candidates = valid.nonzero().flatten()
                if not candidates.numel():
                    break
                centers = (boxes[position, :, :2] + boxes[position, :, 2:]) * 0.5
                closest = (
                    (centers[candidates] - centers[track]).square().sum(-1).argmin()
                )
                donors.append(int(candidates[closest]))
            if len(donors) == gap:
                return ProbeWindow(start, track, tuple(donors))
    return None


@torch.inference_mode()
def probe_clip(
    base: FlowSISBase,
    flow: PTLFlowEstimator,
    temporal: TemporalRefinementBranch,
    sample: ClipSample,
    spec: ClipSpec,
    *,
    corruption: Corruption,
    warmup: int,
    gap: int,
    recovery: int,
    window_gap: int | None = None,
    current: TemporalRefinementBranch | None = None,
    position_offset: int = 0,
) -> list[ProbeRow]:
    from flowsis.cli.eval.evaluate_temporal import mask_metrics

    batch = collate_temporal_clips([sample])
    masks = batch["masks"][0].bool()
    eligible = (
        batch["base_valid"][0]
        & batch["mask_valid"][0]
        & batch["visible"][0]
        & (masks & ~batch["ignore"][0, :, None]).any(dim=(-2, -1))
    )
    labels, boxes = batch["labels"], batch["boxes"]
    window = choose_window(
        eligible,
        labels[0],
        boxes[0],
        corruption,
        warmup=warmup,
        gap=gap if window_gap is None else window_gap,
        recovery=recovery,
    )
    if window is None:
        return []
    track = window.track
    start = window.start
    recovery_start = start + gap
    first_frame = start - warmup
    states: dict[str, TrackState] = {}
    rows: list[ProbeRow] = []
    prior_frame = prior_features = None
    for position in range(first_frame, recovery_start + recovery):
        frame = batch["frames"][:, position].to(base.device)
        timestamp = slice(position, position + 1)
        output = _base_sequence(base, frame[:, None], train_head=False)
        logits, scores, classes, _ = select_training_observations(
            output,
            labels[:, timestamp].to(base.device),
            boxes[:, timestamp].to(base.device),
            batch["base_valid"][:, timestamp].to(base.device),
            runtime_scores=temporal.runtime_observation_scores,
        )
        features = output.pixel_features[:, 0]
        logits, scores, classes = logits[0, 0], scores[0, 0], classes[0, 0]
        current_logits = logits[track : track + 1]
        current_classes = classes[track : track + 1]
        if position == first_frame:
            hidden = current_logits.new_zeros(
                (1, temporal.hidden_channels, *current_logits.shape[-2:])
            )
            states["clean"] = TrackState(current_logits, hidden, current_classes)
            prior_frame, prior_features = frame, features
            continue
        assert prior_frame is not None and prior_features is not None
        backward = flow(frame, prior_frame)
        if position == start:
            states["carry"] = states["clean"]
        if position == recovery_start:
            states.update({arm: states["carry"] for arm in ARMS[2:]})
        in_gap = start <= position < recovery_start
        for arm, state in states.items():
            # Before recovery all corrupted arms consume identical state and input.
            corrupt = in_gap and arm != "clean"
            observed = not (corrupt and corruption == "drop")
            query_track = (
                window.donors[position - start] if corrupt and observed else track
            )
            observation = logits[query_track : query_track + 1]
            class_weights = classes[query_track : query_track + 1]
            agreement = 1 - 0.5 * (class_weights - state.classes).abs().sum(dim=-1)
            age = state.age + spec.stride
            reset = position == recovery_start and arm.startswith("reset_")
            hidden = state.hidden
            if reset and arm == "reset_logits_and_hidden":
                hidden = torch.zeros_like(hidden)
            result = temporal(
                frame,
                prior_frame,
                observation,
                state.logits,
                backward,
                current_features=features,
                previous_features=prior_features,
                previous_hidden=hidden,
                observation_valid=observation.new_tensor([observed]),
                observation_score=(
                    scores[query_track : query_track + 1]
                    if observed
                    else scores.new_zeros(1)
                ),
                class_agreement=agreement if observed else torch.zeros_like(agreement),
                frame_delta=observation.new_tensor([spec.stride]),
                history_age=observation.new_tensor([age]),
                aligned_history_logits=current_logits if reset else None,
            )
            assert result.hidden_state is not None
            states[arm] = TrackState(
                result.final_logits,
                result.hidden_state,
                class_weights if observed else state.classes,
                0 if observed else age,
            )
        prior_frame, prior_features = frame, features
        if position < start:
            continue
        target = masks[position, track].to(base.device)
        ignore = batch["ignore"][0, position].to(base.device)

        def dice(value: torch.Tensor) -> float:
            return mask_metrics(value, target, ignore, base.mask_threshold)[0]

        current_clean = current_corrupted = None
        if current is not None:
            clean_logits, _ = current.refine_current(
                frame,
                current_logits,
                current_features=features,
                observation_valid=current_logits.new_ones(1),
                observation_score=scores[track : track + 1],
            )
            current_clean = current_corrupted = dice(clean_logits)
            if in_gap:
                observed = corruption == "swap"
                query_track = window.donors[position - start] if observed else track
                corrupted_logits, _ = current.refine_current(
                    frame,
                    logits[query_track : query_track + 1],
                    current_features=features,
                    observation_valid=current_logits.new_tensor([observed]),
                    observation_score=(
                        scores[query_track : query_track + 1]
                        if observed
                        else scores.new_zeros(1)
                    ),
                )
                current_corrupted = dice(corrupted_logits)

        rows.append(
            {
                "video_id": spec.video_id,
                "clip_start": spec.start,
                "frame_index": spec.frame_indices[position_offset + position],
                "track_id": sample["track_ids"][track],
                "phase": "corruption" if in_gap else "recovery",
                "offset": position - (start if in_gap else recovery_start),
                "base_dice": dice(current_logits),
                "clean": dice(states["clean"].logits),
                "carry": dice(states["carry"].logits),
                "reset_logits": dice(
                    states.get("reset_logits", states["carry"]).logits
                ),
                "reset_logits_and_hidden": dice(
                    states.get("reset_logits_and_hidden", states["carry"]).logits
                ),
                "current_clean": current_clean,
                "current_corrupted": current_corrupted,
            }
        )
    return rows


def write_probe(
    directory: Path,
    rows: list[ProbeRow],
    *,
    config: dict[str, object],
    clips: int,
) -> None:
    recovery = [row for row in rows if row["phase"] == "recovery"]
    corruption = [row for row in rows if row["phase"] == "corruption"]
    by_video: dict[str, list[ProbeRow]] = defaultdict(list)
    by_offset: dict[int, list[ProbeRow]] = defaultdict(list)
    corruption_by_video: dict[str, list[ProbeRow]] = defaultdict(list)
    corruption_by_offset: dict[int, list[ProbeRow]] = defaultdict(list)
    for row in recovery:
        by_video[row["video_id"]].append(row)
        by_offset[row["offset"]].append(row)
    for row in corruption:
        corruption_by_video[row["video_id"]].append(row)
        corruption_by_offset[row["offset"]].append(row)

    def summarize(group: list[ProbeRow]) -> dict[str, int | float] | None:
        if not group:
            return None
        summary: dict[str, int | float] = {
            "frames": len(group),
            "base_dice": mean(row["base_dice"] for row in group),
            "clean": mean(row["clean"] for row in group),
            "carry": mean(row["carry"] for row in group),
            "reset_logits": mean(row["reset_logits"] for row in group),
            "reset_logits_and_hidden": mean(
                row["reset_logits_and_hidden"] for row in group
            ),
            "carry_minus_clean": mean(row["carry"] - row["clean"] for row in group),
            "reset_logits_minus_carry": mean(
                row["reset_logits"] - row["carry"] for row in group
            ),
            "reset_logits_and_hidden_minus_carry": mean(
                row["reset_logits_and_hidden"] - row["carry"] for row in group
            ),
        }
        current_scores = []
        for row in group:
            clean, corrupted = row["current_clean"], row["current_corrupted"]
            if clean is not None and corrupted is not None:
                current_scores.append((row["carry"], clean, corrupted))
        if current_scores:
            summary["current_clean"] = mean(clean for _, clean, _ in current_scores)
            summary["current_corrupted"] = mean(score for _, _, score in current_scores)
            summary["carry_minus_current_corrupted"] = mean(
                carry - score for carry, _, score in current_scores
            )
        return summary

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "probe_frames.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ProbeRow.__annotations__))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "config": config,
        "input_clips": clips,
        "events": sum(row["offset"] == 0 for row in recovery),
        "videos": len(by_video),
        "corruption": summarize(corruption),
        "corruption_by_offset": {
            key: summarize(group) for key, group in sorted(corruption_by_offset.items())
        },
        "corruption_by_video": {
            key: summarize(group) for key, group in sorted(corruption_by_video.items())
        },
        "recovery": summarize(recovery),
        "recovery_by_offset": {
            key: summarize(group) for key, group in sorted(by_offset.items())
        },
        "recovery_by_video": {
            key: summarize(group) for key, group in sorted(by_video.items())
        },
    }
    (directory / "probe_summary.json").write_text(json.dumps(report, indent=2) + "\n")
