"""Score confirmed track identities on reviewed clips."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import TypedDict

import torch
from scipy.optimize import linear_sum_assignment

from flowsis.selection import Track


class AssociationFrame(TypedDict):
    video_id: str
    clip_start: int
    frame_index: int
    targets: int
    matched: int
    confirmed_masks: int
    confirmed_history_masks: int
    annotated_empty: bool
    returned_mask: bool


class AssociationTarget(TypedDict):
    video_id: str
    clip_start: int
    frame_index: int
    target_id: str
    matched_track_id: int | None
    matched_query_id: int | None
    track_has_observation: bool | None
    dice: float
    identity_switch: bool
    fragmented: bool
    reappearance_start: bool
    reappeared: bool
    recovery_delay: int | None


@dataclass
class TargetHistory:
    track_id: int
    visible_misses: int = 0
    occluded: bool = False


class AssociationBenchmark:
    def __init__(self, threshold: float) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("Association Dice threshold must be in (0, 1].")
        self.threshold = threshold
        self.frames: list[AssociationFrame] = []
        self.targets: list[AssociationTarget] = []
        self._history: dict[str, TargetHistory] = {}

    def add_frame(
        self,
        *,
        video: str,
        clip_start: int,
        frame: int,
        target_ids: tuple[str, ...],
        labels: torch.Tensor,
        occluded_ids: tuple[str, ...],
        tracks: list[Track],
        dice: torch.Tensor,
        annotated_empty: bool,
        returned_mask: bool,
    ) -> None:
        """Consume scored, nonempty confirmed tracks and reviewed target statuses."""
        if self.frames:
            previous = self.frames[-1]
            contiguous = (
                previous["video_id"] == video
                and previous["clip_start"] == clip_start
                and previous["frame_index"] + 1 == frame
            )
            if not contiguous:
                self._history.clear()

        # Absent from both reviewed sets is an unknown transition. Explicit
        # occlusion preserves identity but does not count as a visible miss.
        known = set(target_ids) | set(occluded_ids)
        self._history = {
            target: history
            for target, history in self._history.items()
            if target in known
        }
        for target in occluded_ids:
            if (history := self._history.get(target)) is not None:
                history.occluded = True
                history.visible_misses = 0

        assigned: dict[int, tuple[Track, float]] = {}
        if tracks and target_ids:
            track_labels = labels.new_tensor([track.label for track in tracks])
            usable = (track_labels[:, None] == labels) & (dice >= self.threshold)
            # Favor the maximum match count and then maximize Dice. A retained
            # identity resolves exact-score ties between indistinguishable masks.
            scores = torch.where(usable, dice.double() + len(target_ids) + 1, 0.0)
            previous_ids = labels.new_tensor(
                [
                    self._history[target].track_id if target in self._history else -1
                    for target in target_ids
                ]
            )
            track_ids = labels.new_tensor([track.track_id for track in tracks])
            scores += (usable & (track_ids[:, None] == previous_ids)) * 1e-9
            track_indices, target_indices = linear_sum_assignment(
                scores.numpy(), maximize=True
            )
            for track_index, target_index in zip(
                track_indices, target_indices, strict=True
            ):
                if usable[track_index, target_index]:
                    assigned[int(target_index)] = (
                        tracks[track_index],
                        float(dice[track_index, target_index]),
                    )

        metadata = {"video_id": video, "clip_start": clip_start, "frame_index": frame}
        self.frames.append(
            {
                **metadata,
                "targets": len(target_ids),
                "matched": len(assigned),
                "confirmed_masks": len(tracks),
                "confirmed_history_masks": sum(track.misses > 0 for track in tracks),
                "annotated_empty": annotated_empty,
                "returned_mask": returned_mask,
            }
        )
        for target_index, target in enumerate(target_ids):
            history = self._history.get(target)
            reappearance_start = (
                history is not None and history.occluded and history.visible_misses == 0
            )
            match = assigned.get(target_index)
            track, score = match if match is not None else (None, 0.0)
            identity_switch = fragmented = reappeared = False
            recovery_delay = None
            if track is None:
                if history is not None:
                    history.visible_misses += 1
            else:
                if history is not None:
                    identity_switch = history.track_id != track.track_id
                    fragmented = history.visible_misses > 0
                    reappeared = history.occluded
                    if fragmented or reappeared:
                        recovery_delay = history.visible_misses
                self._history[target] = TargetHistory(track.track_id)
            self.targets.append(
                {
                    **metadata,
                    "target_id": target,
                    "matched_track_id": track.track_id if track is not None else None,
                    "matched_query_id": (
                        track.last_detection_index
                        if track is not None and not track.misses
                        else None
                    ),
                    "track_has_observation": (
                        track.misses == 0 if track is not None else None
                    ),
                    "dice": score,
                    "identity_switch": identity_switch,
                    "fragmented": fragmented,
                    "reappearance_start": reappearance_start,
                    "reappeared": reappeared,
                    "recovery_delay": recovery_delay,
                }
            )

    def write(self, directory: Path) -> None:
        def summarize(
            frames: list[AssociationFrame], targets: list[AssociationTarget]
        ) -> dict[str, object]:
            matched = sum(frame["matched"] for frame in frames)
            reviewed_empty = [frame for frame in frames if frame["annotated_empty"]]
            delays = [
                delay for row in targets if (delay := row["recovery_delay"]) is not None
            ]
            return {
                "frames": len(frames),
                "scorable_targets": len(targets),
                "multi_target_frames": sum(frame["targets"] > 1 for frame in frames),
                "matched_targets": matched,
                "target_recall": matched / len(targets) if targets else None,
                "mean_target_dice": (
                    mean(row["dice"] for row in targets) if targets else None
                ),
                "identity_switches": sum(row["identity_switch"] for row in targets),
                "fragmentations": sum(row["fragmented"] for row in targets),
                "reappearances_after_established_track": sum(
                    row["reappearance_start"] for row in targets
                ),
                "matched_reappearances": sum(row["reappeared"] for row in targets),
                "recovery_events": len(delays),
                "mean_recovery_delay_visible_frames": mean(delays) if delays else None,
                "reviewed_empty_frames": len(reviewed_empty),
                "empty_with_confirmed_mask": sum(
                    frame["confirmed_masks"] > 0 for frame in reviewed_empty
                ),
                "empty_with_confirmed_history_mask": sum(
                    frame["confirmed_history_masks"] > 0 for frame in reviewed_empty
                ),
                "empty_with_returned_mask": sum(
                    frame["returned_mask"] for frame in reviewed_empty
                ),
            }

        video_frames: dict[str, list[AssociationFrame]] = defaultdict(list)
        video_targets: dict[str, list[AssociationTarget]] = defaultdict(list)
        for frame in self.frames:
            video_frames[frame["video_id"]].append(frame)
        for target in self.targets:
            video_targets[target["video_id"]].append(target)

        report = {
            "match_dice_threshold": self.threshold,
            "overall": summarize(self.frames, self.targets),
            "by_video": {
                video: summarize(frames, video_targets[video])
                for video, frames in sorted(video_frames.items())
            },
            "notes": [
                "Matches use class-aware one-to-one assignment of visible, mask-valid targets to nonempty confirmed refined tracks before the single-output policy or fallback.",
                "An identity switch changes the last matched runtime ID within one contiguous clip. Fragmentation is a successful rematch after at least one visible miss. Explicit occlusion preserves identity and restarts the visible-miss count on reappearance.",
                "Recovery delay counts visible unmatched frames before a successful rematch or reappearance. Episodes without a rematch do not contribute to the mean. Clip boundaries and unknown target statuses break continuity.",
                "False persistence is scored on reviewed empty frames only. No reviewed empty frames means persistence is unmeasured.",
            ],
        }
        for name, fields, rows in (
            ("association_frames.csv", AssociationFrame.__annotations__, self.frames),
            (
                "association_targets.csv",
                AssociationTarget.__annotations__,
                self.targets,
            ),
        ):
            with (directory / name).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(fields))
                writer.writeheader()
                writer.writerows(rows)
        (directory / "association_summary.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
