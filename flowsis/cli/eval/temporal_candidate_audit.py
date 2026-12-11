"""Audit current and temporal mask candidates with paired ground truth."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import cast

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from flowsis.cli.eval.temporal_association import AssociationBenchmark
from flowsis.set_mask import InstancePrediction
from flowsis.temporal_model import TemporalFramePrediction

SOURCES = ("current", "observed_track", "history_only", "warped_history", "available")
POOL_FIELDS = tuple(f"{source}_dice" for source in SOURCES)
TARGET_FIELDS = (
    "video_id",
    "clip_start",
    "frame_index",
    "target_id",
    "target_label",
    "overlap_stratum",
    "availability",
    "base_selected_dice",
    "runtime_selected_dice",
    "scorable_targets",
    "current_geometry_dice",
    *POOL_FIELDS,
)
FRAME_FIELDS = (
    "video_id",
    "clip_start",
    "frame_index",
    "overlap_stratum",
    "scorable_targets",
    "annotated_empty",
    "current_candidates",
    "observed_tracks",
    "history_only_tracks",
    "warped_tracks",
    "selected_track",
    "returned_mask",
    "used_base_fallback",
    "fallback_mask_source",
)
PAIR_FIELDS = (
    "video_id",
    "clip_start",
    "frame_index",
    "overlap_stratum",
    "target_id",
    "target_label",
    "source",
    "query_id",
    "track_id",
    "candidate_label",
    "dice",
)


@dataclass(frozen=True)
class Candidate:
    key: tuple[str, int]
    label: int
    logits: torch.Tensor
    track_id: int | None = None


def pairwise_dice(
    candidates: list[Candidate],
    masks: torch.Tensor,
    valid: torch.Tensor,
    mask_threshold: float,
) -> torch.Tensor:
    if not candidates:
        return masks.new_empty((0, len(masks)), dtype=torch.float32)
    # Current and refined logits are already aligned to the input image.
    # Raw warped history is still at refiner resolution.
    logits = torch.stack(
        [
            (
                candidate.logits
                if candidate.logits.shape == valid.shape
                else F.interpolate(
                    candidate.logits[None, None].float(),
                    size=valid.shape,
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
            )
            for candidate in candidates
        ]
    )
    prediction = ((logits.sigmoid() >= mask_threshold) & valid).flatten(1).float()
    targets = (masks & valid).flatten(1).float()
    # Count intersections in float32 without materializing every pixel pair.
    intersections = prediction @ targets.T
    total = prediction.sum(1, keepdim=True) + targets.sum(1)
    return 2 * intersections / total.clamp_min(1)


def assign_candidates(
    dice: torch.Tensor,
    candidates: list[Candidate],
    labels: torch.Tensor,
    threshold: float,
    *,
    class_aware: bool = True,
) -> list[float]:
    """Maximize good matches first, then total Dice, with one mask per source identity."""
    count = len(labels)
    if not candidates:
        return [0.0] * count
    if class_aware:
        candidate_labels = labels.new_tensor(
            [candidate.label for candidate in candidates]
        )
        dice = dice.masked_fill(candidate_labels[:, None] != labels, 0.0)
    identities: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, candidate in enumerate(candidates):
        identities[candidate.key].append(index)
    distinct_dice = torch.stack(
        [dice[alternatives].amax(dim=0) for alternatives in identities.values()]
    )
    # The bonus dominates any changes to total Dice while preserving useful
    # subthreshold scores for failure analysis.
    weights = distinct_dice + (distinct_dice >= threshold) * (count + 1)
    candidates_idx, targets_idx = linear_sum_assignment(
        weights.cpu().numpy(), maximize=True
    )
    matched = [0.0] * count
    for index, target in zip(candidates_idx, targets_idx, strict=True):
        matched[int(target)] = float(distinct_dice[index, target])
    return matched


class CandidateAudit:
    def __init__(self, threshold: float, *, association: bool = False) -> None:
        self.threshold = threshold
        self.targets: list[dict[str, object]] = []
        self.frames: list[dict[str, object]] = []
        self.pairs: list[dict[str, object]] = []
        self.association = AssociationBenchmark(threshold) if association else None

    def add_frame(
        self,
        current: InstancePrediction,
        temporal: TemporalFramePrediction,
        masks: torch.Tensor,
        labels: torch.Tensor,
        target_ids: tuple[str, ...],
        ignore: torch.Tensor,
        *,
        video: str,
        clip_start: int,
        frame: int,
        overlap: str,
        annotated_empty: bool,
        mask_threshold: float,
        occluded_ids: tuple[str, ...] = (),
    ) -> None:
        metadata = {
            "video_id": video,
            "clip_start": clip_start,
            "frame_index": frame,
            "overlap_stratum": overlap,
        }
        device = current.mask_logits.device
        masks, valid, labels = (
            masks.to(device).bool(),
            ~ignore.to(device).bool(),
            labels.to(device),
        )
        scorable = (masks & valid).any(dim=(-2, -1))
        masks, labels = masks[scorable], labels[scorable]
        target_ids = tuple(target_ids[i] for i in scorable.nonzero().flatten().tolist())
        query_ids = current.query_indices.tolist()
        raw = [
            Candidate(("query", query), label, logits)
            for query, label, logits in zip(
                query_ids, current.labels.tolist(), current.mask_logits, strict=True
            )
        ]
        observed, stale, warped = [], [], []
        for track in temporal.tracks:
            logits = temporal.candidate_logits_by_track.get(track.track_id)
            if logits is not None:
                fresh = track.misses == 0 and track.last_detection_index is not None
                if fresh:
                    assert track.last_detection_index is not None
                    observed.append(
                        Candidate(
                            ("query", track.last_detection_index),
                            track.label,
                            logits,
                            track.track_id,
                        )
                    )
                else:
                    stale.append(
                        Candidate(
                            ("track", track.track_id),
                            track.label,
                            logits,
                            track.track_id,
                        )
                    )
            if track.track_id in temporal.warped_logits_by_track:
                warped.append(
                    Candidate(
                        ("track", track.track_id),
                        track.label,
                        temporal.warped_logits_by_track[track.track_id],
                        track.track_id,
                    )
                )
        selected = temporal.selected
        selected_logits = (
            temporal.logits_by_track.get(selected.track_id)
            if selected and selected.track_id is not None
            else None
        )
        returned_mask = temporal.selected_mask
        has_returned_mask = returned_mask is not None and bool(
            (returned_mask & valid).any()
        )
        self.frames.append(
            {
                **metadata,
                "scorable_targets": len(masks),
                "annotated_empty": annotated_empty,
                "current_candidates": len(raw),
                "observed_tracks": len(observed),
                "history_only_tracks": len(stale),
                "warped_tracks": len(warped),
                "selected_track": selected.track_id if selected else None,
                "returned_mask": has_returned_mask,
                "used_base_fallback": temporal.used_base_fallback,
                "fallback_mask_source": temporal.fallback_mask_source,
            }
        )
        if not len(masks) and self.association is None:
            return

        candidates = raw + observed + stale + warped
        dice = pairwise_dice(candidates, masks, valid, mask_threshold).cpu()
        labels = labels.cpu()
        num_raw, num_observed, num_stale = len(raw), len(observed), len(stale)
        first_stale = num_raw + num_observed
        last_refined = first_stale + num_stale
        if self.association is not None:
            confirmed = {
                track.track_id: track for track in temporal.tracks if track.is_confirmed
            }
            track_candidates = [
                (index, confirmed[candidate.track_id], candidate.logits)
                for index, candidate in enumerate(
                    candidates[num_raw:last_refined], start=num_raw
                )
                if candidate.track_id is not None and candidate.track_id in confirmed
            ]
            if track_candidates:
                logits = torch.stack([logits for _, _, logits in track_candidates])
                nonempty = (
                    ((logits.sigmoid() >= mask_threshold) & valid)
                    .any(dim=(-2, -1))
                    .tolist()
                )
                eligible = [
                    item
                    for item, keep in zip(track_candidates, nonempty, strict=True)
                    if keep
                ]
            else:
                eligible = []
            self.association.add_frame(
                video=video,
                clip_start=clip_start,
                frame=frame,
                target_ids=target_ids,
                labels=labels,
                occluded_ids=occluded_ids,
                tracks=[track for _, track, _ in eligible],
                dice=dice[[index for index, _, _ in eligible]],
                annotated_empty=annotated_empty,
                returned_mask=has_returned_mask,
            )
        if not len(masks):
            return
        pools = (
            (raw, dice[:num_raw]),
            (observed, dice[num_raw:first_stale]),
            (stale, dice[first_stale:last_refined]),
            (warped, dice[last_refined:]),
            (candidates[:last_refined], dice[:last_refined]),
        )
        assigned = [
            assign_candidates(values, group, labels, self.threshold)
            for group, values in pools
        ]
        label_values = labels.tolist()
        for source, (group, values) in zip(SOURCES[:4], pools[:4], strict=True):
            for candidate, target_dice in zip(group, values.tolist(), strict=True):
                for target_id, label, score in zip(
                    target_ids, label_values, target_dice, strict=True
                ):
                    self.pairs.append(
                        {
                            **metadata,
                            "target_id": target_id,
                            "target_label": label,
                            "source": source,
                            "query_id": (
                                candidate.key[1]
                                if candidate.key[0] == "query"
                                else None
                            ),
                            "track_id": candidate.track_id,
                            "candidate_label": candidate.label,
                            "dice": score,
                        }
                    )
        geometric = assign_candidates(
            dice[:num_raw], raw, labels, self.threshold, class_aware=False
        )
        base = [0.0] * len(masks)
        if raw:
            chosen = int(current.scores.argmax())
            base = assign_candidates(
                dice[chosen : chosen + 1], [raw[chosen]], labels, self.threshold
            )
        runtime = [0.0] * len(masks)
        if selected_logits is not None and selected is not None:
            choice = [Candidate(("selected", 0), selected.label, selected_logits)]
            runtime = assign_candidates(
                pairwise_dice(choice, masks, valid, mask_threshold).cpu(),
                choice,
                labels,
                self.threshold,
            )
        for index, (target_id, label) in enumerate(
            zip(target_ids, label_values, strict=True)
        ):
            good_current = assigned[0][index] >= self.threshold
            good_history = assigned[2][index] >= self.threshold
            availability = (
                "both"
                if good_current and good_history
                else (
                    "current_only"
                    if good_current
                    else "history_only" if good_history else "neither"
                )
            )
            self.targets.append(
                {
                    **metadata,
                    "target_id": target_id,
                    "target_label": label,
                    "availability": availability,
                    "scorable_targets": len(masks),
                    "base_selected_dice": base[index],
                    "runtime_selected_dice": runtime[index],
                    "current_geometry_dice": geometric[index],
                    **{
                        field: values[index]
                        for field, values in zip(POOL_FIELDS, assigned, strict=True)
                    },
                }
            )

    def write(self, directory: Path) -> None:
        def summarize(group: list[dict[str, object]]) -> dict[str, object]:
            fields = (
                *POOL_FIELDS,
                "base_selected_dice",
                "runtime_selected_dice",
                "current_geometry_dice",
            )
            counts: Counter[str] = Counter()
            totals: Counter[str] = Counter()
            for row in group:
                counts[str(row["availability"])] += 1
                current = cast(float, row["current_dice"])
                geometry = cast(float, row["current_geometry_dice"])
                available = cast(float, row["available_dice"])
                selected = cast(float, row["runtime_selected_dice"])
                totals["good_candidate_missed_by_runtime"] += (
                    available >= self.threshold > selected
                )
                totals["geometry_available_but_class_match_missing"] += (
                    geometry >= self.threshold > current
                )
            return {
                "targets": len(group),
                "availability": dict(counts),
                "mean_dice": {
                    field: (
                        mean(cast(float, row[field]) for row in group)
                        if group
                        else None
                    )
                    for field in fields
                },
                "good_candidate_missed_by_runtime": totals[
                    "good_candidate_missed_by_runtime"
                ],
                "geometry_available_but_class_match_missing": totals[
                    "geometry_available_but_class_match_missing"
                ],
            }

        empty = [frame for frame in self.frames if frame["annotated_empty"]]
        output = {
            "good_candidate_dice_threshold": self.threshold,
            "frames": len(self.frames),
            "annotated_empty_frames": len(empty),
            "empty_frames_with_current_candidates": sum(
                bool(frame["current_candidates"]) for frame in empty
            ),
            "empty_frames_with_history_only_tracks": sum(
                bool(frame["history_only_tracks"]) for frame in empty
            ),
            "empty_frames_with_returned_mask": sum(
                bool(frame["returned_mask"]) for frame in empty
            ),
            "overall": summarize(self.targets),
            "by_availability": {
                status: summarize(
                    [row for row in self.targets if row["availability"] == status]
                )
                for status in ("both", "current_only", "history_only", "neither")
            },
            "by_target_count": {
                "single": summarize(
                    [row for row in self.targets if row["scorable_targets"] == 1]
                ),
                "multiple": summarize(
                    [
                        row
                        for row in self.targets
                        if cast(int, row["scorable_targets"]) > 1
                    ]
                ),
            },
            "by_overlap": {
                stratum: summarize(
                    [row for row in self.targets if row["overlap_stratum"] == stratum]
                )
                for stratum in sorted(
                    {str(row["overlap_stratum"]) for row in self.targets}
                )
            },
            "by_video": {
                video: summarize(
                    [row for row in self.targets if row["video_id"] == video]
                )
                for video in sorted({str(row["video_id"]) for row in self.targets})
            },
            "notes": [
                "Class-aware one-to-one ground-truth assignment is a diagnostic upper bound. Raw and refined masks from the same current query share one slot in the combined pool.",
                "The runtime returns one tool, so multi-target selection misses describe an output-policy limitation as well as possible ranking failures.",
                "History-only means a refined track without a current matched detector query. Warped history reports the unrefined carried mask separately.",
                "Empty statistics cover reviewed negatives only.",
            ],
        }
        directory.mkdir(parents=True, exist_ok=True)
        for name, fields, rows in (
            ("candidate_targets.csv", TARGET_FIELDS, self.targets),
            ("candidate_frames.csv", FRAME_FIELDS, self.frames),
            ("candidate_pairs.csv", PAIR_FIELDS, self.pairs),
        ):
            with (directory / name).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        (directory / "candidate_summary.json").write_text(
            json.dumps(output, indent=2) + "\n"
        )
        if self.association is not None:
            self.association.write(directory)
