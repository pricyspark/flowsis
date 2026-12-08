"""Bounded overnight bitmap-backend preflight, prepared with Codex assistance.

Run under GNU timeout for a hard wall-clock cap. This is a diagnostic run, not
the final benchmark or a test-set evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path


def select_images(
    split: dict, samples: list[dict], count: int, stress: bool = False
) -> set[int]:
    """Cover represented classes and both sources before seeded random filling."""
    images = list(split["images"])
    random.Random(42).shuffle(images)
    labels = {image["id"]: set() for image in images}
    for annotation in split["annotations"]:
        labels[annotation["image_id"]].add(annotation["category_id"])
    videos = {sample["id"] for sample in samples if sample["video_id"]}
    selected: set[int] = set()
    for label in sorted(set().union(*labels.values())):
        if not any(label in labels[index] for index in selected):
            selected.add(
                next(image["id"] for image in images if label in labels[image["id"]])
            )
    for video in (False, True):
        candidates = [
            image["id"] for image in images if (image["id"] in videos) == video
        ]
        if candidates and not any(index in selected for index in candidates):
            selected.add(candidates[0])
    if len(selected) > count:
        raise ValueError("Subset is too small for class/source coverage.")
    if stress:
        instances = {image["id"]: 0 for image in images}
        for annotation in split["annotations"]:
            instances[annotation["image_id"]] += 1
        candidates = sorted(
            images, key=lambda image: image["height"] * image["width"], reverse=True
        )[:8]
        candidates += sorted(
            images, key=lambda image: instances[image["id"]], reverse=True
        )[:8]
        for image in candidates:
            if len(selected) < count:
                selected.add(image["id"])
    for image in images:
        if len(selected) >= count:
            break
        selected.add(image["id"])
    return selected


def prepare_subset(
    source: Path,
    output: Path,
    train_count: int = 16,
    validation_count: int = 32,
    stress: bool = False,
) -> None:
    """Reference immutable source pixels; retain original train/validation membership."""
    from flowsis.benchmarks.data import BenchmarkDataset
    from flowsis.benchmarks.storage import digest_file, digest_json, write_json

    dataset = BenchmarkDataset(source)
    output.mkdir()
    manifest = {**dataset.manifest, "dataset_version": "preflight-small-set-s42"}
    manifest.pop("dataset_id")
    manifest["parent_dataset_id"] = dataset.dataset_id
    manifest["purpose"] = (
        "Small-set learning diagnostic; original split membership preserved"
    )
    manifest["samples"], manifest["files"], manifest["splits"] = [], {}, {}
    for name, count in (("train", train_count), ("validation", validation_count)):
        split = dataset.split(name)
        samples = [
            sample for sample in dataset.manifest["samples"] if sample["split"] == name
        ]
        selected = select_images(split, samples, count, stress=stress)
        split["images"] = [
            image for image in split["images"] if image["id"] in selected
        ]
        split["annotations"] = [
            a for a in split["annotations"] if a["image_id"] in selected
        ]
        for record in split["images"]:
            filename = record["file_name"]
            target = output / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            # Training loaders only read snapshot images. No source file is modified.
            try:
                os.link(dataset.root / filename, target)
            except OSError:
                shutil.copyfile(dataset.root / filename, target)
            manifest["files"][filename] = dataset.manifest["files"][filename]
        filename = f"{name}.json"
        write_json(output / filename, split)
        manifest["files"][filename] = digest_file(output / filename)
        manifest["splits"][name] = filename
        manifest["samples"].extend(
            sample for sample in samples if sample["id"] in selected
        )
    manifest["dataset_id"] = digest_json(manifest)
    write_json(output / "manifest.json", manifest)


def download_weights(backend: str, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if backend == "yolo":
        from ultralytics import YOLO

        YOLO(str(output / "yolo26n-seg.pt"))
    else:
        from dfine_seg.model.utils import ensure_pretrained

        ensure_pretrained(output / "dfine_seg_n_coco.pt")


def score(
    config_path: Path, learning_check: bool, latest_training: bool = False
) -> None:
    from flowsis.benchmarks.runner import (
        calibrate,
        collect_predictions,
        evaluate,
        load_config,
        predict,
        profile,
    )
    from flowsis.benchmarks.adapters import load_adapter
    from flowsis.benchmarks.data import BenchmarkDataset
    from flowsis.benchmarks.metrics import coco_metrics
    from flowsis.benchmarks.storage import write_json

    config = load_config(config_path)
    result = json.loads(
        (Path(config["training"]["output_dir"]) / "result.json").read_text()
    )
    config["model"]["checkpoint"] = result["checkpoint"]
    write_json(config_path.with_name("eval.json"), config)
    predict(config, "validation")
    calibrate(config)
    metrics = evaluate(config, "validation")
    summary = {"validation_mask_ap": metrics["coco"]["mask"]["ap"]}
    if learning_check:
        dataset = BenchmarkDataset(Path(config["dataset"]))
        settings = config["evaluation"]
        adapter = load_adapter(
            config["model"],
            dataset.label_names,
            settings["score_cutoff"],
            settings["max_detections"],
            settings["mask_threshold"],
        )
        records = collect_predictions(adapter, dataset, "train", settings)
        summary["training_mask_ap"] = coco_metrics(dataset.split("train"), records)[
            "mask"
        ]["ap"]
        summary["note"] = (
            "Training AP is a learning diagnostic, not a generalization estimate. Checkpoint was selected on validation."
        )
    else:
        summary["profile"] = profile(config, "validation", warmup=2, iterations=10)
    write_json(config_path.with_name("summary.json"), summary)
    print(json.dumps(summary, indent=2), flush=True)
    if latest_training:
        score_latest(config_path)


def prediction_overlays(dataset, config: dict, split: str, output: Path) -> None:
    """Save original/ground-truth/prediction panels, with Codex assistance."""
    import numpy as np
    from PIL import Image, ImageDraw
    from flowsis.benchmarks.data import decode_mask
    from flowsis.benchmarks.runner import read_predictions

    _, predictions = read_predictions(config, dataset, split)
    threshold = json.loads((Path(config["run_dir"]) / "threshold.json").read_text())[
        "threshold"
    ]
    truth = dataset.split(split)
    colors = [
        (230, 55, 55),
        (55, 200, 100),
        (65, 120, 245),
        (235, 180, 45),
        (190, 65, 220),
        (45, 200, 210),
        (240, 120, 50),
        (145, 210, 60),
        (210, 100, 160),
        (120, 100, 230),
        (90, 170, 160),
    ]
    output.mkdir(parents=True, exist_ok=True)
    images = truth["images"]
    images = images if split == "train" else images[:4] + images[-4:]
    for record in images:
        original = dataset.image(record)
        original.thumbnail((480, 480))
        panels = [original.convert("RGB")]
        captions = ["Original"]
        for name, annotations in (
            ("Ground truth", truth["annotations"]),
            (f"Predictions (score >= {threshold:.3f})", predictions),
        ):
            panel = original.convert("RGBA")
            labels = []
            for annotation in annotations:
                if (
                    annotation["image_id"] != record["id"]
                    or annotation.get("score", 1) < threshold
                ):
                    continue
                label = annotation["category_id"]
                color = colors[label % len(colors)]
                mask = Image.fromarray(
                    decode_mask(annotation["segmentation"]).astype(np.uint8) * 110
                )
                mask = mask.resize(original.size, Image.Resampling.NEAREST)
                tint = Image.new("RGBA", original.size, (*color, 0))
                tint.putalpha(mask)
                panel = Image.alpha_composite(panel, tint)
                labels.append(dataset.label_names[label])
            panels.append(panel.convert("RGB"))
            captions.append(name + ": " + ", ".join(dict.fromkeys(labels)))
        width, height = original.size
        canvas = Image.new("RGB", (3 * width, height + 65), "white")
        draw = ImageDraw.Draw(canvas)
        for index, panel in enumerate(panels):
            canvas.paste(panel, (index * width, 0))
            caption = captions[index]
            draw.text((index * width + 5, height + 5), caption[:65], fill="black")
            draw.text((index * width + 5, height + 25), caption[65:130], fill="black")
        canvas.save(output / f"{record['id']:08d}.jpg", quality=90)


def score_latest(config_path: Path) -> None:
    """Evaluate the last YOLO checkpoint separately from validation selection."""
    import torch
    from flowsis.benchmarks.data import BenchmarkDataset
    from flowsis.benchmarks.runner import calibrate, evaluate, load_config, predict
    from flowsis.benchmarks.storage import write_json

    config = load_config(config_path)
    training = config.pop("training")
    checkpoint = Path(training["output_dir"]) / "latest.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Latest YOLO checkpoint missing: {checkpoint}")
    config["model"]["checkpoint"] = str(checkpoint)
    config["run_dir"] = str(config_path.parent / "latest-diagnostic")
    write_json(config_path.with_name("eval-latest.json"), config)
    predict(config, "validation")
    calibrate(config)
    validation = evaluate(config, "validation")
    predict(config, "train")
    training_metrics = evaluate(config, "train")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    summary = {
        "checkpoint": str(checkpoint),
        "epoch": saved["epoch"] + 1,
        "optimizer_updates": saved.get("updates"),
        "training_mask_ap": training_metrics["coco"]["mask"]["ap"],
        "validation_mask_ap": validation["coco"]["mask"]["ap"],
        "note": "Latest checkpoint diagnostic; training AP measures memorization, not generalization.",
    }
    del saved
    write_json(config_path.with_name("latest-summary.json"), summary)
    dataset = BenchmarkDataset(Path(config["dataset"]))
    for split in ("train", "validation"):
        prediction_overlays(
            dataset, config, split, config_path.parent / "overlays" / split
        )
    print(json.dumps(summary, indent=2), flush=True)


def write_yolo_learning_config(
    source: Path, directory: Path, weights: Path, learning_rate: float
) -> Path:
    """A fixed-rate memorization recipe with one optimizer step per image."""
    from flowsis.benchmarks.storage import write_json

    path = write_config(source, directory, "yolo", weights, small=True)
    config = json.loads(path.read_text())
    config["training"].update(
        epochs=300, max_minutes=90, learning_rate=learning_rate, weight_decay=0.0
    )
    config["training"]["native"].update(
        nbs=1,
        optimizer="AdamW",
        warmup_epochs=0.0,
        lrf=1.0,
        cos_lr=False,
    )
    write_json(path, config)
    return path


def write_config(
    source: Path, directory: Path, backend: str, weights: Path, small: bool
) -> Path:
    from flowsis.benchmarks.storage import write_json

    model_options = {"imgsz": 640, "half": False} if backend == "yolo" else {}
    native = {
        "imgsz": 640,
        "amp": False,
        "patience": 0,
        "fliplr": 0.0 if small else 0.5,
    }
    if backend == "dfine-seg":
        augs = {"left_right_flip": 0.5}
        if small:
            augs = {
                key: 0.0
                for key in (
                    "left_right_flip",
                    "up_down_flip",
                    "rotation_p",
                    "rotate_90",
                    "to_gray",
                    "blur",
                    "gamma",
                    "brightness",
                    "noise",
                    "coarse_dropout",
                )
            }
        native = {"train": {"img_size": [640, 640], "augs": augs}}
    config = {
        "dataset": str(source),
        "run_dir": str(directory / "validation"),
        "model": {
            "backend": backend,
            "name": f"{backend}-preflight",
            "checkpoint": str(weights),
            "device": "cuda:0",
            "options": model_options,
        },
        "evaluation": {"bootstrap_repetitions": 100, "batch_size": 1},
        "training": {
            "output_dir": str(directory / "training"),
            "seed": 42,
            "epochs": 60 if small else 6,
            "batch_size": 1,
            "num_workers": 0,
            "max_minutes": 20 if small else 60,
            "native": native,
        },
    }
    path = directory / "train.json"
    write_json(path, config)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-hours", type=float, default=5.8)
    parser.add_argument("--stage", choices=("weights", "score"))
    parser.add_argument("--backend", choices=("yolo", "dfine-seg"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--learning-check", action="store_true")
    parser.add_argument("--latest-training", action="store_true")
    parser.add_argument(
        "--yolo-learning-check",
        action="store_true",
        help="Repeat the corrected YOLO diagnostic on an existing small subset.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="Original COCO YOLO checkpoint for the corrected diagnostic.",
    )
    args = parser.parse_args()
    if args.stage == "weights":
        download_weights(args.backend, args.output)
        return
    if args.stage == "score":
        score(args.config, args.learning_check, args.latest_training)
        return
    if args.dataset is None or not 0 < args.max_hours <= 6:
        parser.error("Provide --dataset and 0 < --max-hours <= 6.")
    import importlib.util
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable; run in a GPU-enabled terminal/environment."
        )
    for package in (
        ("ultralytics",) if args.yolo_learning_check else ("ultralytics", "dfine_seg")
    ):
        if importlib.util.find_spec(package) is None:
            raise RuntimeError(
                f"Missing {package}; use the prepared benchmark environment."
            )
    source, output = args.dataset.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + args.max_hours * 3600
    stages = []
    os.environ.setdefault("YOLO_CONFIG_DIR", str(output / "yolo-settings"))
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib"))
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    os.environ["PYTHONUNBUFFERED"] = "1"

    def run(name: str, command: list[str], minutes: int) -> bool:
        remaining = deadline - time.monotonic()
        if remaining <= 30:
            stages.append({"name": name, "status": "budget_exhausted"})
            (output / "status.json").write_text(json.dumps(stages, indent=2) + "\n")
            return False
        print(f"Starting {name}; log: {output / (name + '.log')}", flush=True)
        started = time.monotonic()
        with (output / f"{name}.log").open("w") as log:
            try:
                completed = subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=min(minutes * 60, remaining - 30),
                    check=False,
                )
                status = (
                    "passed"
                    if completed.returncode == 0
                    else f"exit_{completed.returncode}"
                )
            except subprocess.TimeoutExpired:
                status = "timed_out"
        stages.append(
            {"name": name, "status": status, "seconds": time.monotonic() - started}
        )
        (output / "status.json").write_text(json.dumps(stages, indent=2) + "\n")
        print(f"{name}: {status}", flush=True)
        return status == "passed"

    python = sys.executable
    module = "experiments.benchmark_preflight"
    if not run(
        "regression-tests",
        [python, "-m", "pytest", "flowsis/benchmarks/tests", "-q"],
        20,
    ):
        raise SystemExit("Regression tests failed; inspect the log before training.")
    if args.yolo_learning_check:
        from flowsis.benchmarks.data import BenchmarkDataset

        if args.weights is None or not args.weights.is_file():
            parser.error(
                "--yolo-learning-check requires an existing --weights checkpoint."
            )
        subset = BenchmarkDataset(source)
        if len(subset.split("train")["images"]) > 32:
            parser.error("Use the previous run's small-dataset, not the full snapshot.")
        for learning_rate in (1e-4, 3e-4):
            name = f"yolo-lr{learning_rate:g}"
            config = write_yolo_learning_config(
                source, output / name, args.weights.resolve(), learning_rate
            )
            if run(
                name + "-train",
                [python, "-m", "flowsis.benchmarks", "train", "--config", str(config)],
                100,
            ):
                run(
                    name + "-score",
                    [
                        python,
                        "-m",
                        module,
                        "--stage",
                        "score",
                        "--config",
                        str(config),
                        "--output",
                        str(output),
                        "--learning-check",
                        "--latest-training",
                    ],
                    20,
                )
        print(
            f"Review {output / 'status.json'}, latest-summary.json and overlays/ in each run.",
            flush=True,
        )
        if any(stage["status"] != "passed" for stage in stages):
            raise SystemExit(1)
        return
    print(
        "Verifying the frozen snapshot and preparing the small diagnostic subset...",
        flush=True,
    )
    prepare_subset(source, output / "small-dataset")
    for backend in ("yolo", "dfine-seg"):
        weight_dir = output / "weights"
        if not run(
            f"{backend}-weights",
            [
                python,
                "-m",
                module,
                "--stage",
                "weights",
                "--backend",
                backend,
                "--output",
                str(weight_dir),
            ],
            15,
        ):
            continue
        checkpoint = weight_dir / (
            "yolo26n-seg.pt" if backend == "yolo" else "dfine_seg_n_coco.pt"
        )
        for small in (True, False):
            name = f"{backend}-{'small-set' if small else 'pilot'}"
            config = write_config(
                output / "small-dataset" if small else source,
                output / name,
                backend,
                checkpoint,
                small,
            )
            if not run(
                name + "-train",
                [python, "-m", "flowsis.benchmarks", "train", "--config", str(config)],
                25 if small else 75,
            ):
                continue
            command = [
                python,
                "-m",
                module,
                "--stage",
                "score",
                "--config",
                str(config),
                "--output",
                str(output),
            ]
            if small:
                command.append("--learning-check")
            run(name + "-score", command, 15 if small else 25)
    print(
        f"Finished. Review {output / 'status.json'} and each experiment's summary.json.",
        flush=True,
    )
    print(
        "Test was not evaluated. Small-set scores do not establish generalization.",
        flush=True,
    )
    if any(stage["status"] != "passed" for stage in stages):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
