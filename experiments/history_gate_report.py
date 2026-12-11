"""Summarize paired history gate evaluations."""

import argparse
import csv
import json
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from statistics import mean

MODES = ("baseline", "gated", "bypass", "identity", "fallback")


def frame_key(row: Mapping[str, str]) -> tuple[str, str, str]:
    return row["video_id"], row["clip_start"], row["frame_index"]


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def compare(directory: Path) -> dict[str, object]:
    evaluations = {mode: directory / f"eval-{mode}" for mode in MODES}
    baseline_diagnostics = {
        frame_key(row): row
        for row in rows(evaluations["baseline"] / "runtime_diagnostics.csv")
    }
    gated_diagnostics = {
        frame_key(row): row
        for row in rows(evaluations["gated"] / "runtime_diagnostics.csv")
    }
    scores = {
        mode: {
            frame_key(row): row
            for row in rows(path / "frames.csv")
            if row["mode"] == "runtime_single_target"
        }
        for mode, path in evaluations.items()
    }
    baseline = scores["baseline"]
    for mode, candidate in scores.items():
        if candidate.keys() != baseline.keys() or any(
            row["base_dice"] != baseline[key]["base_dice"]
            or row["track_id"] != baseline[key]["track_id"]
            for key, row in candidate.items()
        ):
            raise ValueError(f"{mode} differs from the baseline frame/target cohort.")
    groups = defaultdict(list)
    videos = defaultdict(list)
    for key in baseline:
        diagnostic = baseline_diagnostics[key]
        if not diagnostic["selected_label"]:
            group = "no_selection"
        elif int(diagnostic["selected_track_misses"] or 0) > 0:
            group = "stale"
        else:
            group = "observed"
        groups[group].append(key)
        videos[key[0]].append(key)

    def summarize(keys: list[tuple[str, str, str]]) -> dict[str, object]:
        weights = [
            float(value)
            for key in keys
            if (value := gated_diagnostics[key]["history_reliability"])
        ]
        return {
            "frames": len(keys),
            "base_dice": mean(float(baseline[key]["base_dice"]) for key in keys),
            "runtime_dice": {
                mode: mean(float(candidate[key]["temporal_dice"]) for key in keys)
                for mode, candidate in scores.items()
            },
            "gated_minus_baseline_dice": mean(
                float(scores["gated"][key]["temporal_dice"])
                - float(baseline[key]["temporal_dice"])
                for key in keys
            ),
            "mean_history_weight": mean(weights) if weights else None,
            "history_weight_frames": len(weights),
        }

    summary = {
        mode: json.loads((path / "summary.json").read_text())
        for mode, path in evaluations.items()
    }
    return {
        "runtime": summarize(list(baseline)),
        "by_baseline_selection_state": {
            group: summarize(keys) for group, keys in groups.items()
        },
        "per_video": {video: summarize(keys) for video, keys in videos.items()},
        "equal_video_gated_minus_baseline_dice": mean(
            mean(
                float(scores["gated"][key]["temporal_dice"])
                - float(baseline[key]["temporal_dice"])
                for key in keys
            )
            for keys in videos.values()
        ),
        "oracle": {
            mode: details["metrics"]["oracle_matched"]["overall"]
            for mode, details in summary.items()
            if "oracle_matched" in details["metrics"]
        },
        "runtime_coverage": {
            mode: details["runtime_coverage"] for mode, details in summary.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = json.dumps(compare(args.directory), indent=2) + "\n"
    (args.directory / "comparison.json").write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
