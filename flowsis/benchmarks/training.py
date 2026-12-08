from __future__ import annotations

import contextlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .adapters import MappedAdapter
from .contracts import Segmenter
from .data import BenchmarkDataset, decode_mask
from .metrics import coco_metrics
from .runner import checkpoint_identity, collect_predictions
from .storage import BoundedLog, digest_json, environment, write_json


class TrainingDataset(Dataset):
    def __init__(
        self, dataset: BenchmarkDataset, split: str, horizontal_flip: float = 0.0
    ) -> None:
        self.dataset = dataset
        self.images = dataset.split(split)["images"]
        self.annotations = defaultdict(list)
        for annotation in dataset.split(split)["annotations"]:
            self.annotations[annotation["image_id"]].append(annotation)
        self.horizontal_flip = horizontal_flip

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict:
        from PIL import Image

        record = self.images[index]
        image = self.dataset.image(record)
        annotations = self.annotations[record["id"]]
        masks = torch.from_numpy(
            np.stack(
                [decode_mask(annotation["segmentation"]) for annotation in annotations]
            )
            if annotations
            else np.zeros((0, image.height, image.width), np.bool_)
        )
        if random.random() < self.horizontal_flip:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            masks = masks.flip(-1)
        from .adapters import mask_boxes

        return {
            "image": image,
            "masks": masks,
            "boxes": mask_boxes(masks),
            "labels": torch.tensor(
                [annotation["category_id"] for annotation in annotations],
                dtype=torch.long,
            ),
            "image_id": record["id"],
        }


def validation_ap(adapter: Segmenter, dataset: BenchmarkDataset, config: dict) -> float:
    wrapped = MappedAdapter(adapter, dataset.label_names)
    records = collect_predictions(
        wrapped, dataset, config["splits"]["validation"], config["evaluation"]
    )
    score = coco_metrics(
        dataset.split(config["splits"]["validation"]),
        records,
        config["evaluation"]["max_detections"],
    )["mask"]["ap"]
    if score is None:
        raise ValueError("Validation mask AP is undefined.")
    return score


def train(config: dict, resume: bool) -> dict:
    dataset = BenchmarkDataset(Path(config["dataset"]))
    dataset.split(config["splits"]["train"])
    validation = dataset.split(config["splits"]["validation"])
    if not validation["annotations"]:
        raise ValueError(
            "Validation needs annotated instances for checkpoint selection."
        )
    options = config.get("training", {})
    unknown = set(options) - {
        "output_dir",
        "seed",
        "epochs",
        "batch_size",
        "num_workers",
        "learning_rate",
        "weight_decay",
        "horizontal_flip",
        "amp",
        "native",
        "max_polygon_pixel_error",
        "log_megabytes",
        "max_minutes",
    }
    if unknown:
        raise ValueError(f"Unknown training settings: {sorted(unknown)}")
    for key, minimum in (("epochs", 1), ("batch_size", 1), ("num_workers", 0)):
        value = options.get(key, minimum)
        if type(value) is not int or value < minimum:
            raise ValueError(f"Training {key} must be an integer >= {minimum}.")
    if not 0 <= options.get("horizontal_flip", 0.5) <= 1:
        raise ValueError("horizontal_flip must be between zero and one.")
    for key in ("learning_rate", "max_minutes", "log_megabytes"):
        if key in options and (not np.isfinite(options[key]) or options[key] <= 0):
            raise ValueError(f"Training {key} must be finite and positive.")
    backend = config["model"]["backend"]
    if backend in {"yolo", "dfine-seg"} and options.get("max_polygon_pixel_error", 0.0):
        raise ValueError(
            "Native benchmark training now uses bitmap masks; remove "
            "training.max_polygon_pixel_error. Polygon export is a separate diagnostic."
        )
    if backend == "flowsis":
        raise ValueError(
            "Train FlowSIS with flowsis-train-base, then benchmark its checkpoint here."
        )
    if backend == "dfine-seg" and resume:
        raise ValueError(
            "D-FINE-seg's native trainer does not support optimizer-state resume; start a new run from weights explicitly."
        )
    if backend in ("mask2former", "rf-detr") and config["model"].get(
        "device", "cpu"
    ) not in ("cpu", "cuda", "cuda:0"):
        raise ValueError(
            "Transformers training currently supports CPU or one visible CUDA device; expose the desired GPU as cuda:0."
        )
    output = Path(options["output_dir"]).expanduser().resolve()
    runtime = environment()
    identity = {
        "dataset_id": dataset.dataset_id,
        "model": config["model"],
        "initial_checkpoint": checkpoint_identity(config["model"]),
        "training": options,
        "splits": config["splits"],
        "evaluation": config["evaluation"],
        "source": runtime["benchmark_source"],
        "packages": {
            name: runtime["packages"].get(name)
            for name in (
                "torch",
                "torchvision",
                "transformers",
                "ultralytics",
                "dfine-seg",
                "numpy",
            )
        },
    }
    manifest = output / "training.json"
    if manifest.exists():
        if not resume:
            raise FileExistsError(
                "Training output exists; pass --resume or use a new output_dir."
            )
        if json.loads(manifest.read_text())["identity"] != identity:
            raise ValueError("Training dataset, checkpoint, or configuration changed.")
    elif resume:
        raise FileNotFoundError("Cannot resume without an existing training manifest.")
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError("Training output directory must be empty.")
        write_json(manifest, {"identity": identity, "environment": runtime})
    seed = options.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    log = BoundedLog(
        output / "native.log", int(options.get("log_megabytes", 2) * 1024 * 1024)
    )
    from .native_training import train_dfine, train_yolo
    from .torch_training import train_maskrcnn, train_transformers

    functions = {
        "yolo": train_yolo,
        "dfine-seg": train_dfine,
        "maskrcnn": train_maskrcnn,
        "mask2former": train_transformers,
        "rf-detr": train_transformers,
    }
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        result = functions[backend](config, dataset, output, resume)
    result["training_id"] = digest_json(identity)
    result["dataset_id"] = dataset.dataset_id
    result["seed"] = seed
    result["checkpoint_identity"] = checkpoint_identity(
        {**config["model"], "checkpoint": result["checkpoint"]}
    )
    write_json(output / "result.json", result)
    return result
