"""Summarize matched mask-head capacity evaluations."""

import argparse
import json
from pathlib import Path
from statistics import mean

ARMS = ("original", "continued", "residual", "wide", "current")


def compare(directory: Path, arms: tuple[str, ...] = ARMS) -> dict[str, object]:
    results = {arm: json.loads((directory / f"{arm}.json").read_text()) for arm in arms}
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
        multi = diagnostics.get("multi", {})
        if "class_independent_matched_dice" in multi:
            comparison[arm].update(
                multi_tool_class_independent_dice=multi[
                    "class_independent_matched_dice"
                ],
                multi_tool_merged_images=multi["merged_images"],
                multi_tool_images=multi["images"],
                multi_tool_visible_pixel_recall=multi["visible_pixel_recall"],
                multi_tool_by_capture=result.get("multi_tool_by_capture", {}),
            )
        by_capture[arm] = deltas
    for control, candidate in (
        ("relative", "competitor"),
        ("relative-repulsion", "competitor-repulsion"),
    ):
        if control not in comparison or candidate not in comparison:
            continue
        own = comparison[control]
        peer = comparison[candidate]
        if own["base_head_parameters"] != peer["base_head_parameters"]:
            raise ValueError(f"{candidate} and {control} have different head capacity.")
        peer["delta_from_own_query_control"] = {
            name: peer[name] - own[name]
            for name in (
                "matched_dice",
                "mask_ap50_at_detection_cutoff",
                "multi_tool_dice",
                "multi_tool_class_independent_dice",
                "multi_tool_merged_images",
                "multi_tool_neighbor_spill",
                "multi_tool_visible_pixel_recall",
                "single_tool_dice",
                "inference_median_ms",
            )
            if peer.get(name) is not None and own.get(name) is not None
        }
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
    parser.add_argument("--arms", nargs="+", default=ARMS)
    args = parser.parse_args()
    report = compare(args.directory, tuple(args.arms))
    path = args.directory / "comparison.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["arms"], indent=2))
    print(f"Full comparison: {path}")


if __name__ == "__main__":
    main()
