"""Time a small validation-only benchmark pilot, with Codex assistance."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmarks/pilot"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Local official torchvision Mask R-CNN ResNet50 FPN v2 weights; otherwise download them.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-minutes", type=float, default=30)
    parser.add_argument(
        "--split-by",
        choices=("sample", "session", "section"),
        default="session",
        help="Validate existing splits; section allows shared recordings with disjoint sequences/frames. Does not reassign splits.",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.max_minutes <= 0:
        parser.error("Epochs and max-minutes must be positive.")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(
            "Use a fresh output directory; pilot artifacts are never overwritten."
        )

    from flowsis.benchmarks.data import prepare_dataset
    from flowsis.benchmarks.runner import (
        calibrate,
        evaluate,
        load_config,
        predict,
        profile,
    )
    from flowsis.benchmarks.storage import write_json
    from flowsis.benchmarks.training import train
    from datasets import DatasetDict, load_from_disk
    from flowsis.data.loaders import base_dataset_view

    source = load_from_disk(str(args.source))
    if not isinstance(source, DatasetDict) or any(
        name not in source or not len(base_dataset_view(source[name]))
        for name in ("train", "validation", "test")
    ):
        raise ValueError(
            "Pilot needs nonempty train, validation, and test splits. Rebuild the export before benchmarking."
        )
    output.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    started = time.monotonic()
    print("Preparing dataset and checking split separation...", flush=True)
    prepare_dataset(
        args.source.resolve(),
        output / "dataset",
        args.source.name,
        split_by=args.split_by,
    )
    timings["prepare_seconds"] = time.monotonic() - started

    import torch
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Select --device cpu explicitly for a CPU pilot."
        )
    checkpoint = args.checkpoint.resolve() if args.checkpoint else output / "initial.pt"
    if args.checkpoint is None:
        print("Downloading official torchvision pretrained weights...", flush=True)
        weights = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        torch.save(weights.get_state_dict(progress=True, check_hash=True), checkpoint)

    config = {
        "dataset": str(output / "dataset"),
        "run_dir": str(output / "validation"),
        "model": {
            "backend": "maskrcnn",
            "name": "maskrcnn-pilot",
            "checkpoint": str(checkpoint),
            "device": args.device,
            "options": {"min_size": 640, "max_size": 640},
        },
        "evaluation": {"bootstrap_repetitions": 100, "batch_size": 1},
        "training": {
            "output_dir": str(output / "training"),
            "seed": 42,
            "epochs": args.epochs,
            "batch_size": 1,
            "num_workers": 0,
            "max_minutes": args.max_minutes,
            "native": {"min_size": 640, "max_size": 640},
        },
    }
    write_json(output / "train.json", config)
    print(
        "Training; monitor training/native.log and training/epochs.jsonl.", flush=True
    )
    started = time.monotonic()
    result = train(load_config(output / "train.json"), resume=False)
    timings["train_and_epoch_validation_seconds"] = time.monotonic() - started
    config["model"]["checkpoint"] = result["checkpoint"]
    write_json(output / "eval.json", config)
    evaluation = load_config(output / "eval.json")
    print("Scoring the selected checkpoint on validation...", flush=True)
    started = time.monotonic()
    predict(evaluation, "validation")
    calibrate(evaluation)
    metrics = evaluate(evaluation, "validation")
    timings["validation_scoring_seconds"] = time.monotonic() - started
    speed = profile(evaluation, "validation", warmup=2, iterations=10)
    epochs = [
        json.loads(line)
        for line in (output / "training/epochs.jsonl").read_text().splitlines()
    ]
    report = {
        "timings": timings,
        "epochs": epochs,
        "rough_seconds_per_epoch_including_validation_and_setup": timings[
            "train_and_epoch_validation_seconds"
        ]
        / len(epochs),
        "validation_mask_ap": metrics["coco"]["mask"]["ap"],
        "inference_images_per_second": speed["images_per_second"],
        "peak_cuda_allocated_bytes": speed["peak_cuda_allocated_bytes"],
        "note": "Pilot only. Time cap covers training at boundaries, not preparation, downloads, or final evaluation. Epoch average includes model setup; measure longer runs before extrapolating.",
    }
    write_json(output / "pilot.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
