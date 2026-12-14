"""Compare current-frame and recurrent refinement on paired targets."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import TypedDict

from experiments.history_gate_report import frame_key, rows

ARMS = ("identity", "current", "recurrent")


class PairedSummary(TypedDict):
    targets: int
    base_dice: float
    dice: dict[str, float]
    recurrent_minus_current_dice: float


def compare(directory: Path) -> dict[str, object]:
    scores = {}
    diagnostics = {}
    latency = {}
    for arm in ARMS:
        path = directory / f"eval-{arm}"
        scores[arm] = {
            (*frame_key(row), row["track_id"], row["mode"]): row
            for row in rows(path / "frames.csv")
        }
        diagnostics[arm] = {
            frame_key(row): row for row in rows(path / "runtime_diagnostics.csv")
        }
        latency[arm] = json.loads((path / "summary.json").read_text())[
            "inference_median_ms"
        ]

    recurrent = scores["recurrent"]
    runtime = [key for key in recurrent if key[-1] == "runtime_single_target"]
    oracle = [key for key in recurrent if key[-1] == "oracle_matched"]
    for arm in ("identity", "current"):
        expected = runtime if arm == "identity" else recurrent
        reference = diagnostics["recurrent"]
        candidate = diagnostics[arm]
        if scores[arm].keys() != set(expected) or any(
            row["base_dice"] != recurrent[key]["base_dice"]
            for key, row in scores[arm].items()
        ):
            raise ValueError(f"{arm} has a different target cohort or base scores.")
        selection_fields = (
            "selected_label",
            "selected_query",
            "selected_track_id",
            "selected_track_misses",
            "base_fallback_reason",
        )
        if candidate.keys() != reference.keys() or any(
            candidate[key][field] != ref[field]
            for key, ref in reference.items()
            for field in selection_fields
        ):
            raise ValueError(f"{arm} has different runtime selections.")

    def summarize(keys: list[tuple[str, ...]], *, tracked: bool) -> PairedSummary:
        arms = ARMS if tracked else ARMS[1:]
        dice = {
            arm: mean(float(scores[arm][key]["temporal_dice"]) for key in keys)
            for arm in arms
        }
        return {
            "targets": len(keys),
            "base_dice": mean(float(recurrent[key]["base_dice"]) for key in keys),
            "dice": dice,
            "recurrent_minus_current_dice": dice["recurrent"] - dice["current"],
        }

    videos = defaultdict(list)
    positions = defaultdict(list)
    recovery = defaultdict(list)
    interval = None
    previous_position = -1
    seen_observation = in_gap = False
    recovery_offset = 5
    for key in runtime:
        video, start, frame, _, _ = key
        row = recurrent[key]
        videos[video].append(key)
        position = int(row["position"])
        positions[position].append(key)
        if interval != (video, start) or position != previous_position + 1:
            interval = (video, start)
            seen_observation = in_gap = False
            recovery_offset = 5
        previous_position = position
        diagnostic = diagnostics["recurrent"][video, start, frame]
        observed = (
            bool(diagnostic["selected_query"])
            and diagnostic["selected_label"] == diagnostic["target_label"]
            and int(diagnostic["selected_track_misses"] or 0) == 0
        )
        if not observed:
            in_gap = seen_observation
            recovery_offset = 5
        else:
            seen_observation = True
            if in_gap:
                recovery_offset = 0
                in_gap = False
            if recovery_offset < 5:
                recovery[recovery_offset + 1].append(key)
                recovery_offset += 1

    by_recording = {
        key: summarize(group, tracked=True) for key, group in videos.items()
    }
    return {
        "runtime": summarize(runtime, tracked=True),
        "observed_query_oracle": summarize(oracle, tracked=False) if oracle else None,
        "by_recording": by_recording,
        "equal_recording_recurrent_minus_current_dice": mean(
            result["recurrent_minus_current_dice"] for result in by_recording.values()
        ),
        "by_interval_position": {
            key: summarize(group, tracked=True) for key, group in positions.items()
        },
        "by_recovery_offset": {
            key: summarize(group, tracked=True) for key, group in recovery.items()
        },
        "inference_median_ms": latency,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = compare(args.directory)
    output = args.directory / "comparison.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["runtime"], indent=2))
    print(f"Full paired comparison: {output}")


if __name__ == "__main__":
    main()
