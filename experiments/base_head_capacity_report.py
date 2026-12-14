"""Summarize matched mask-head capacity evaluations."""

import argparse
import json
from pathlib import Path
from statistics import mean

ARMS = ("original", "continued", "residual", "wide", "current")


def compare(directory: Path) -> dict[str, object]:
    results = {arm: json.loads((directory / f"{arm}.json").read_text()) for arm in ARMS}
    baseline = results["continued"]
    if not baseline["targets"]:
        raise ValueError("The capacity comparison requires annotated target masks.")
    baseline_options = baseline["evaluation"]
    baseline_groups = baseline["by_capture"]
    comparison = {}
    by_capture = {}
    for arm, result in results.items():
        options = result["evaluation"]
        groups = result["by_capture"]
        if (
            any(
                options[key] != baseline_options[key]
                for key in (
                    "dataset_fingerprint",
                    "detection_threshold",
                    "mask_threshold",
                    "accepted_ap_only",
                    "batch_size",
                )
            )
            or groups.keys() != baseline_groups.keys()
            or any(
                row["targets"] != baseline_groups[group]["targets"]
                for group, row in groups.items()
            )
            or any(
                result[key] != baseline[key]
                for key in ("images", "targets", "box_ap50")
            )
        ):
            raise ValueError(
                f"{arm} has different evaluation settings, targets or boxes."
            )
        deltas = {
            group: {
                **row,
                "delta_from_continued": row["matched_dice"]
                - baseline_groups[group]["matched_dice"],
            }
            for group, row in groups.items()
        }
        known_deltas = [
            row["delta_from_continued"]
            for group, row in deltas.items()
            if group != "unknown"
        ]
        diagnostics = result["instance_diagnostics"]
        comparison[arm] = {
            "matched_dice": result["matched_dice"],
            "delta_from_continued": result["matched_dice"] - baseline["matched_dice"],
            "equal_capture_delta_from_continued": (
                mean(known_deltas) if known_deltas else None
            ),
            "mask_ap50_at_detection_cutoff": result["mask_ap50"],
            "single_tool_dice": result["object_count_strata"]
            .get("single", {})
            .get("matched_dice"),
            "multi_tool_dice": result["object_count_strata"]
            .get("multi", {})
            .get("matched_dice"),
            "visible_pixel_recall": diagnostics.get("all", {}).get(
                "visible_pixel_recall"
            ),
            "single_tool_visible_pixel_recall": diagnostics.get("single", {}).get(
                "visible_pixel_recall"
            ),
            "multi_tool_neighbor_spill": diagnostics.get("multi", {}).get(
                "neighbor_spill_fraction"
            ),
            "inference_median_ms": result["inference_median_ms_per_batch"],
            "base_head_parameters": options["head_parameters"],
        }
        by_capture[arm] = deltas
    return {
        "dataset_path": baseline_options["dataset_path"],
        "dataset_fingerprint": baseline_options["dataset_fingerprint"],
        "images": baseline["images"],
        "targets": baseline["targets"],
        "known_capture_groups": len(baseline_groups) - ("unknown" in baseline_groups),
        "targets_without_capture_group": baseline_groups.get("unknown", {}).get(
            "targets", 0
        ),
        "arms": comparison,
        "by_capture": by_capture,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = compare(args.directory)
    path = args.directory / "comparison.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["arms"], indent=2))
    print(f"Full comparison: {path}")


if __name__ == "__main__":
    main()
