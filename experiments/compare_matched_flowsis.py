"""Shared validation COCO evaluation and paired single-target video comparison."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from flowsis.benchmarks.adapters import load_adapter
from flowsis.benchmarks.data import BenchmarkDataset
from flowsis.benchmarks.runner import calibrate, evaluate, load_config, predict
from flowsis.cli.eval.evaluate_temporal import evaluation_clips, mask_metrics
from flowsis.data.loaders import load_local_dataset, temporal_dataset_view
from flowsis.data.temporal import TemporalClipDataset


def model_config(backend: str, checkpoint: Path) -> dict:
    options = {"imgsz": 640, "half": False} if backend == "yolo" else {}
    if backend == "flowsis":
        options = {"use_amp": False, "detector_amp": False}
    return {
        "backend": backend,
        "name": backend,
        "checkpoint": str(checkpoint.resolve()),
        "device": "cuda:0",
        "options": options,
    }


def score(root: Path, backend: str, checkpoint: Path, preflight: bool) -> None:
    dataset = BenchmarkDataset(root / "data/snapshot", verify=False)
    model = model_config(backend, checkpoint)
    if preflight:
        adapter = load_adapter(model, dataset.label_names, 0.5, 100, 0.5)
        adapter.predict([dataset.image(dataset.split("validation")["images"][0])])
        print(f"{backend} checkpoint/inference preflight passed", flush=True)
        return
    output = root / "comparison" / backend
    output.mkdir(parents=True)
    config_path = output / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "dataset": str(dataset.root),
                "run_dir": str(output / "coco"),
                "model": model,
                "evaluation": {"bootstrap_repetitions": 100, "seed": 42},
            },
            indent=2,
        )
    )
    config = load_config(config_path)
    predict(config, "validation")
    calibrate(config)
    evaluate(config, "validation")
    if backend == "flowsis":
        return

    # Same decoded/resized clip tensors, eligibility, class-aware top-score
    # selection, fixed .5 cutoff and Dice implementation as the runtime evaluator.
    adapter = load_adapter(model, dataset.label_names, 0.5, 100, 0.5)
    data = load_local_dataset(root / "data/training-data")
    clips = TemporalClipDataset(
        temporal_dataset_view(data["validation"]), image_size=640, training=False
    )
    rows = []
    for spec in evaluation_clips(clips, 0, 6, all_frames=True):
        for offset, sample in clips.iter_chunks(spec, 16):
            for position, rgb in enumerate(sample["frames"]):
                pixels = (rgb.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                prediction = adapter.predict([Image.fromarray(pixels)])[0]
                valid = sample["mask_valid"][position] & sample["visible"][position]
                targets = torch.nonzero(valid, as_tuple=False).flatten()
                if targets.numel() != 1:
                    continue
                target_index = int(targets[0])
                target = sample["masks"][position, target_index]
                ignore = sample["ignore"][position]
                if not (target.bool() & ~ignore.bool()).any():
                    continue
                logits = None
                if len(prediction.scores):
                    chosen = int(prediction.scores.argmax())
                    if int(prediction.labels[chosen]) == int(
                        sample["labels"][position, target_index]
                    ):
                        logits = (
                            torch.from_numpy(prediction.masks[chosen]).float() * 40 - 20
                        )
                dice, iou = mask_metrics(logits, target, ignore, 0.5)
                rows.append(
                    {
                        "video_id": spec.video_id,
                        "frame_index": spec.frame_indices[offset + position],
                        "dice": dice,
                        "iou": iou,
                    }
                )
        print(f"{backend} paired video frames: {len(rows)}", flush=True)
    with (output / "video.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["video_id", "frame_index", "dice", "iou"]
        )
        writer.writeheader()
        writer.writerows(rows)


def report(root: Path) -> None:
    comparison = root / "comparison"
    with (root / "temporal-validation/frames.csv").open(newline="") as stream:
        temporal = list(csv.DictReader(stream))
    keys = [(row["video_id"], int(row["frame_index"])) for row in temporal]
    if len(keys) != len(set(keys)) or not keys:
        raise ValueError(
            "Temporal evaluation must contain unique, nonempty scored frames."
        )
    results = {}
    for backend in ("flowsis", "yolo", "dfine-seg"):
        metrics = json.loads(
            (comparison / backend / "coco/metrics-validation.json").read_text()
        )
        results[backend] = {
            "coco_mask_ap": metrics["coco"]["mask"]["ap"],
            "coco_mask_ap50": metrics["coco"]["mask"]["ap50"],
            "full_validation_union_dice": metrics["operating"]["union_dice"],
        }
        if backend == "flowsis":
            results[backend]["video_selected_target_dice"] = float(
                np.mean([float(r["base_dice"]) for r in temporal])
            )
        else:
            with (comparison / backend / "video.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            values = {
                (r["video_id"], int(r["frame_index"])): float(r["dice"]) for r in rows
            }
            if len(rows) != len(values) or set(values) != set(keys):
                raise ValueError(f"{backend} evaluated different video frames.")
            results[backend]["video_selected_target_dice"] = float(
                np.mean([values[k] for k in keys])
            )
    refined = float(np.mean([float(r["temporal_dice"]) for r in temporal]))
    results["flowsis-temporal-refined-fallback"] = {
        "video_selected_target_dice": refined
    }
    (comparison / "summary.json").write_text(
        json.dumps(
            {
                "scored_video_frames": len(keys),
                "results": results,
                "scope": "validation development comparison; shared source recordings across section splits",
            },
            indent=2,
        )
        + "\n"
    )
    lines = [
        "# Matched validation comparison",
        "",
        f"Paired video cohort: {len(keys)} frames in {len({k[0] for k in keys})} recordings.",
        "",
        "| Model | COCO mask AP | AP50 | Full validation union Dice | Video selected-target Dice |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, values in results.items():
        cells = [
            f"{100 * values[k]:.2f}%" if k in values else "—"
            for k in (
                "coco_mask_ap",
                "coco_mask_ap50",
                "full_validation_union_dice",
                "video_selected_target_dice",
            )
        ]
        lines.append("| " + " | ".join([name, *cells]) + " |")
    lines.extend(
        [
            "",
            "COCO results use full original images and the shared benchmark evaluator. Union Dice uses each model's validation-calibrated threshold.",
            "Video Dice uses the same 640-pixel clip inputs, .5 confidence cutoff, top-score class-aware selection and missed-target penalty. Temporal inference additionally uses history; state resets at every split interval.",
            "The temporal selected-mask pipeline has no COCO AP result here. Base-model AP is reported separately. No test-set metrics are used.",
            "FlowSIS box export represents negative box extents as zero area; prediction counts, masks, labels and scores are retained.",
        ]
    )
    text = "\n".join(lines) + "\n"
    (root / "COMPARISON.md").write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--backend", choices=("flowsis", "yolo", "dfine-seg"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report(args.root.resolve())
    else:
        if args.backend is None or args.checkpoint is None:
            parser.error("--backend and --checkpoint are required for scoring")
        score(args.root.resolve(), args.backend, args.checkpoint, args.preflight)
