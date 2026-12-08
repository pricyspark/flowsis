from __future__ import annotations

import gzip
import json
import os
import time
from pathlib import Path

import numpy as np

from .contracts import Segmenter
from .data import BenchmarkDataset
from .metrics import (
    bootstrap_union,
    calibrate_threshold,
    coco_metrics,
    operating_metrics,
    prediction_records,
)
from .storage import digest_file, digest_json, environment, write_json

DEFAULT_EVALUATION = {
    "score_cutoff": 0.001,
    "mask_threshold": 0.5,
    "max_detections": 100,
    "batch_size": 1,
    "bootstrap_repetitions": 1000,
    "seed": 42,
}


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text())
    unknown = set(config) - {
        "dataset",
        "run_dir",
        "model",
        "evaluation",
        "splits",
        "training",
    }
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    for key in ("dataset", "run_dir"):
        value = Path(config[key]).expanduser()
        config[key] = str(
            (path.parent / value).resolve()
            if not value.is_absolute()
            else value.resolve()
        )
    model = config["model"]
    checkpoint = Path(model["checkpoint"]).expanduser()
    if (path.parent / checkpoint).exists():
        model["checkpoint"] = str((path.parent / checkpoint).resolve())
    unknown = set(model) - {
        "backend",
        "name",
        "checkpoint",
        "device",
        "options",
        "model_labels",
    }
    if unknown:
        raise ValueError(f"Unknown model keys: {sorted(unknown)}")
    evaluation = {**DEFAULT_EVALUATION, **config.get("evaluation", {})}
    if set(evaluation) != set(DEFAULT_EVALUATION):
        raise ValueError("Unknown evaluation setting.")
    if (
        not 0 <= evaluation["score_cutoff"] < 1
        or not 0 < evaluation["mask_threshold"] < 1
    ):
        raise ValueError("Invalid confidence or mask threshold.")
    for key, minimum in (
        ("max_detections", 10),
        ("batch_size", 1),
        ("bootstrap_repetitions", 0),
    ):
        if type(evaluation[key]) is not int or evaluation[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}.")
    config["evaluation"] = evaluation
    if "training" in config and "output_dir" in config["training"]:
        output = Path(config["training"]["output_dir"]).expanduser()
        config["training"]["output_dir"] = str(
            (path.parent / output).resolve()
            if not output.is_absolute()
            else output.resolve()
        )
    config["splits"] = {
        "train": "train",
        "validation": "validation",
        "test": "test",
        **config.get("splits", {}),
    }
    if (
        set(config["splits"]) != {"train", "validation", "test"}
        or len(set(config["splits"].values())) != 3
    ):
        raise ValueError("Train, validation and test roles must use distinct splits.")
    return config


def checkpoint_identity(model: dict) -> dict:
    source = Path(model["checkpoint"])
    if source.is_file():
        return {"sha256": digest_file(source)}
    if source.is_dir():
        files = {
            str(path.relative_to(source)): digest_file(path)
            for path in sorted(source.rglob("*"))
            if path.is_file()
        }
        if not files:
            raise ValueError(f"Empty checkpoint directory: {source}")
        return {"sha256": digest_json(files), "files": files}
    revision = model.get("options", {}).get("revision", "")
    if (
        model["backend"] not in ("mask2former", "rf-detr")
        or len(revision) != 40
        or any(character not in "0123456789abcdef" for character in revision)
    ):
        raise ValueError(
            "Use a local checkpoint or a Hugging Face checkpoint pinned to a full commit revision."
        )
    return {"hub_id": str(source), "revision": revision}


def run_identity(config: dict, dataset: BenchmarkDataset) -> dict:
    settings = {
        key: config["evaluation"][key]
        for key in ("score_cutoff", "mask_threshold", "max_detections")
    }
    identity = {
        "format_version": 1,
        "experiment": "external",
        "dataset_id": dataset.dataset_id,
        "model": config["model"],
        "checkpoint": checkpoint_identity(config["model"]),
        "evaluation": settings,
        "splits": config["splits"],
        "adapter_source_sha256": digest_file(Path(__file__).with_name("adapters.py")),
    }
    return {**identity, "run_id": digest_json(identity)}


def training_provenance(config: dict, identity: dict) -> dict | None:
    directory = config.get("training", {}).get("output_dir")
    if directory is None:
        return None
    result_path = Path(directory) / "result.json"
    if not result_path.exists():
        return None
    result = json.loads(result_path.read_text())
    if (
        result["dataset_id"] != identity["dataset_id"]
        or result["checkpoint_identity"] != identity["checkpoint"]
    ):
        raise ValueError(
            "Evaluation checkpoint or dataset does not match the declared training result."
        )
    return result


def synchronize(device: str) -> None:
    import torch

    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    elif device.startswith("mps"):
        torch.mps.synchronize()


def collect_predictions(
    adapter: Segmenter, dataset: BenchmarkDataset, split_name: str, settings: dict
) -> list[dict]:
    records = []
    split = dataset.split(split_name)
    for start in range(0, len(split["images"]), settings["batch_size"]):
        images = split["images"][start : start + settings["batch_size"]]
        outputs = adapter.predict([dataset.image(image) for image in images])
        for image, prediction in zip(images, outputs, strict=True):
            prediction.validate(
                (image["height"], image["width"]), len(dataset.label_names)
            )
            records.extend(
                prediction_records(
                    image["id"],
                    prediction.select(
                        settings["score_cutoff"], settings["max_detections"]
                    ),
                )
            )
    return records


def predict(config: dict, split_name: str, *, resume: bool = False) -> Path:
    from .adapters import load_adapter

    dataset = BenchmarkDataset(Path(config["dataset"]))
    identity = run_identity(config, dataset)
    split = dataset.split(split_name)
    run = Path(config["run_dir"])
    manifest_path = run / "run.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing["identity"] != identity:
            raise ValueError("Run identity changed; use a new run directory.")
        current_packages = environment()["packages"]
        previous_packages = existing["environment"]["packages"]
        for name in (
            "torch",
            "torchvision",
            "transformers",
            "ultralytics",
            "dfine-seg",
            "numpy",
        ):
            if current_packages.get(name) != previous_packages.get(name):
                raise ValueError(
                    f"Inference dependency {name} changed; use a new run directory."
                )
    else:
        if run.exists() and any(run.iterdir()):
            raise FileExistsError(
                "Run directory is nonempty without a valid run manifest."
            )
        write_json(
            manifest_path,
            {
                "identity": identity,
                "config": config,
                "environment": environment(),
                "training": training_provenance(config, identity),
            },
        )
    output = run / "predictions" / split_name
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()) and not resume:
        raise FileExistsError(
            "Predictions already exist; pass --resume or use a new run."
        )
    settings = config["evaluation"]
    adapter = None
    missing = [
        image
        for image in split["images"]
        if not (output / f"{image['id']:08d}.json.gz").exists()
    ]
    if missing:
        adapter = load_adapter(
            config["model"],
            dataset.label_names,
            settings["score_cutoff"],
            settings["max_detections"],
            settings["mask_threshold"],
        )
    for start in range(0, len(missing), settings["batch_size"]):
        batch = missing[start : start + settings["batch_size"]]
        images = [dataset.image(image) for image in batch]
        predictions = adapter.predict(images)
        for image, prediction in zip(batch, predictions, strict=True):
            prediction.validate(
                (image["height"], image["width"]), len(dataset.label_names)
            )
            prediction = prediction.select(
                settings["score_cutoff"], settings["max_detections"]
            )
            path = output / f"{image['id']:08d}.json.gz"
            temporary = path.with_suffix(".tmp")
            with gzip.open(temporary, "wt") as stream:
                json.dump(
                    {
                        "run_id": identity["run_id"],
                        "image_id": image["id"],
                        "predictions": prediction_records(image["id"], prediction),
                    },
                    stream,
                    allow_nan=False,
                )
            os.replace(temporary, path)
        print(
            f"predicted {start + len(batch)}/{len(missing)} remaining images",
            flush=True,
        )
    return output


def read_predictions(
    config: dict, dataset: BenchmarkDataset, split_name: str
) -> tuple[dict, list[dict]]:
    identity = run_identity(config, dataset)
    manifest = json.loads((Path(config["run_dir"]) / "run.json").read_text())
    if manifest["identity"] != identity:
        raise ValueError("Run configuration or checkpoint changed.")
    records = []
    for image in dataset.split(split_name)["images"]:
        path = (
            Path(config["run_dir"])
            / "predictions"
            / split_name
            / f"{image['id']:08d}.json.gz"
        )
        with gzip.open(path, "rt") as stream:
            stored = json.load(stream)
        if stored["run_id"] != identity["run_id"] or stored["image_id"] != image["id"]:
            raise ValueError(f"Prediction identity mismatch at {path}.")
        if any(record["image_id"] != image["id"] for record in stored["predictions"]):
            raise ValueError(f"Prediction image ID mismatch at {path}.")
        records.extend(stored["predictions"])
    return identity, records


def calibrate(config: dict) -> dict:
    dataset = BenchmarkDataset(Path(config["dataset"]))
    split = config["splits"]["validation"]
    identity, records = read_predictions(config, dataset, split)
    result = {
        "run_id": identity["run_id"],
        "split": split,
        **calibrate_threshold(
            dataset.split(split), records, config["evaluation"]["score_cutoff"]
        ),
    }
    write_json(Path(config["run_dir"]) / "threshold.json", result)
    return result


def evaluate(config: dict, split_name: str) -> dict:
    dataset = BenchmarkDataset(Path(config["dataset"]))
    identity, records = read_predictions(config, dataset, split_name)
    threshold = json.loads((Path(config["run_dir"]) / "threshold.json").read_text())
    if (
        threshold["run_id"] != identity["run_id"]
        or threshold["split"] != config["splits"]["validation"]
    ):
        raise ValueError("Threshold must be selected on this run's validation split.")
    truth = dataset.split(split_name)
    operating = operating_metrics(truth, records, threshold["threshold"])
    samples = [
        sample
        for sample in dataset.manifest["samples"]
        if sample["split"] == split_name
    ]
    groups = {
        sample["id"]: str(
            sample["capture_session_id"] or sample["video_id"] or sample["sample_id"]
        )
        for sample in samples
    }
    result = {
        "run_id": identity["run_id"],
        "split": split_name,
        "images": len(truth["images"]),
        "instances": len(truth["annotations"]),
        "evaluation_source_sha256": digest_file(Path(__file__).with_name("metrics.py")),
        "coco": coco_metrics(truth, records, config["evaluation"]["max_detections"]),
        "operating": operating,
        "bootstrap_union": bootstrap_union(
            operating,
            groups,
            config["evaluation"]["seed"],
            config["evaluation"]["bootstrap_repetitions"],
        ),
    }
    write_json(Path(config["run_dir"]) / f"metrics-{split_name}.json", result)
    return result


def select_checkpoint(config: dict, checkpoints: list[Path]) -> dict:
    from .adapters import load_adapter

    dataset = BenchmarkDataset(Path(config["dataset"]))
    settings = config["evaluation"]
    split_name = config["splits"]["validation"]
    results = []
    for checkpoint in checkpoints:
        model = {**config["model"], "checkpoint": str(checkpoint.resolve())}
        identity = checkpoint_identity(model)
        adapter = load_adapter(
            model,
            dataset.label_names,
            settings["score_cutoff"],
            settings["max_detections"],
            settings["mask_threshold"],
        )
        records = collect_predictions(adapter, dataset, split_name, settings)
        metrics = coco_metrics(
            dataset.split(split_name), records, settings["max_detections"]
        )
        if metrics["mask"]["ap"] is None:
            raise ValueError("Validation mask AP is undefined; no annotated instances.")
        results.append(
            {
                "checkpoint": model["checkpoint"],
                "identity": identity,
                "mask_ap": metrics["mask"]["ap"],
            }
        )
        del adapter
    if not results:
        raise ValueError("Supply at least one checkpoint.")
    selected = max(results, key=lambda result: result["mask_ap"])
    result = {
        "dataset_id": dataset.dataset_id,
        "split": split_name,
        "metric": "coco_mask_ap",
        "selected": selected,
        "candidates": results,
    }
    # Selection is a separate artifact; it must not make a prediction run directory
    # nonempty before its immutable run manifest is created.
    write_json(Path(config["run_dir"]).with_suffix(".selection.json"), result)
    return result


def profile(config: dict, split_name: str, warmup: int, iterations: int) -> dict:
    from .adapters import load_adapter

    if warmup < 0 or iterations < 1:
        raise ValueError("Warmup must be nonnegative and iterations positive.")
    dataset = BenchmarkDataset(Path(config["dataset"]))
    settings = config["evaluation"]
    images = dataset.split(split_name)["images"][: settings["batch_size"]]
    inputs = [dataset.image(image) for image in images]
    adapter = load_adapter(
        config["model"],
        dataset.label_names,
        settings["score_cutoff"],
        settings["max_detections"],
        settings["mask_threshold"],
    )
    device = config["model"].get("device", "cpu")
    for _ in range(warmup):
        adapter.predict(inputs)
    synchronize(device)
    timings = []
    import torch

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(iterations):
        synchronize(device)
        start = time.perf_counter()
        adapter.predict(inputs)
        synchronize(device)
        timings.append((time.perf_counter() - start) * 1000)
    # Profile forward separately so hook synchronization does not distort the
    # end-to-end measurements. Native adapters still own their preprocessing.
    native = adapter.adapter.model
    if config["model"]["backend"] == "yolo" or not isinstance(native, torch.nn.Module):
        native = native.model
    forward_timings = []
    forward_batches = []
    forward_started = []

    def before_forward(module, inputs):
        synchronize(device)
        forward_started.append(time.perf_counter())

    def after_forward(module, inputs, outputs):
        synchronize(device)
        forward_timings.append((time.perf_counter() - forward_started.pop()) * 1000)

    handles = [
        native.register_forward_pre_hook(before_forward),
        native.register_forward_hook(after_forward),
    ]
    try:
        for _ in range(iterations):
            calls_before = len(forward_timings)
            adapter.predict(inputs)
            forward_batches.append(sum(forward_timings[calls_before:]))
    finally:
        for handle in handles:
            handle.remove()
    result = {
        "identity": run_identity(config, dataset),
        "environment": environment(),
        "scope": "adapter end-to-end; decoded RGB input through original-resolution CPU masks; excludes image decoding and model loading",
        "split": split_name,
        "image_ids": [image["id"] for image in images],
        "image_sizes": [[image["height"], image["width"]] for image in images],
        "warmup": warmup,
        "iterations": iterations,
        "batch_size": len(images),
        "batch_latency_ms": {
            "mean": float(np.mean(timings)),
            "p50": float(np.median(timings)),
            "p95": float(np.quantile(timings, 0.95)),
        },
        "images_per_second": 1000 * len(images) / float(np.mean(timings)),
        "model_forward_ms": (
            {
                "mean": float(np.mean(forward_batches)),
                "p50": float(np.median(forward_batches)),
                "calls": len(forward_timings),
            }
            if forward_timings
            else None
        ),
        "parameters": sum(parameter.numel() for parameter in native.parameters()),
        "parameter_dtypes": sorted(
            {str(parameter.dtype) for parameter in native.parameters()}
        ),
        "peak_cuda_allocated_bytes": (
            torch.cuda.max_memory_allocated(device)
            if device.startswith("cuda")
            else None
        ),
    }
    write_json(Path(config["run_dir"]).with_suffix(".profile.json"), result)
    return result
