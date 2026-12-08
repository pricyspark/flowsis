from __future__ import annotations

import json
import shutil
from pathlib import Path
from unittest.mock import patch

from .adapters import load_adapter
from .data import BenchmarkDataset
from .metrics import coco_metrics
from .runner import collect_predictions
from .storage import BoundedLog, append_record, write_json
from .training import validation_ap


def train_yolo(
    config: dict, dataset: BenchmarkDataset, output: Path, resume: bool
) -> dict:
    from ultralytics import YOLO

    from .adapters import YoloAdapter
    from .yolo_bitmap import BitmapSegmentationTrainer, bitmap_yolo_options

    options = config["training"]
    descriptor = output / "bitmap.json"
    write_json(
        descriptor,
        {
            "source": str(dataset.root),
            "train": config["splits"]["train"],
            "val": config["splits"]["validation"],
        },
    )
    model = YOLO(
        str(output / "latest.pt") if resume else config["model"]["checkpoint"],
        task="segment",
    )
    selection_path = output / "selection.json"
    best = (
        json.loads(selection_path.read_text())["mask_ap"]
        if selection_path.exists()
        else -1.0
    )
    settings = config["evaluation"]

    def on_save(trainer) -> None:
        nonlocal best
        # Keep the unstripped optimizer state: Ultralytics strips its own last.pt
        # at train end. The suite's latest.pt remains a resumable checkpoint.
        shutil.copyfile(trainer.last, output / "latest.pt")
        adapter = YoloAdapter(
            str(output / "latest.pt"),
            config["model"].get("device", "cpu"),
            settings["score_cutoff"],
            settings["max_detections"],
            settings["mask_threshold"],
            dict(config["model"].get("options", {})),
        )
        score = validation_ap(adapter, dataset, config)
        append_record(
            output / "epochs.jsonl", {"epoch": trainer.epoch + 1, "mask_ap": score}
        )
        if score > best:
            best = score
            shutil.copyfile(output / "latest.pt", output / "best.pt")
            write_json(
                selection_path,
                {
                    "epoch": trainer.epoch + 1,
                    "mask_ap": best,
                    "metric": "coco_mask_ap",
                    "split": config["splits"]["validation"],
                },
            )

    model.add_callback("on_model_save", on_save)
    native = dict(options.get("native", {}))
    for common, native_key in (
        ("learning_rate", "lr0"),
        ("weight_decay", "weight_decay"),
        ("horizontal_flip", "fliplr"),
        ("amp", "amp"),
    ):
        if common in options:
            if native_key in native:
                raise ValueError(
                    f"Specify either training.{common} or native.{native_key}, not both."
                )
            native[native_key] = options[common]
    protected = {
        "data",
        "project",
        "name",
        "exist_ok",
        "save",
        "save_period",
        "plots",
        "resume",
        "fraction",
        "classes",
        "single_cls",
        "val",
        "split",
        "time",
        "device",
        "epochs",
        "batch",
        "workers",
        "seed",
    }
    if protected & native.keys():
        raise ValueError(
            f"Native YOLO settings override benchmark invariants: {protected & native.keys()}"
        )
    native = bitmap_yolo_options(native)
    write_json(
        output / "native-input.json",
        {"format": "independent_bitmap_masks", "options": native},
    )
    model.train(
        trainer=BitmapSegmentationTrainer,
        data=str(descriptor),
        project=str(output),
        name="native",
        exist_ok=True,
        epochs=options.get("epochs", 100),
        batch=options.get("batch_size", 4),
        workers=options.get("num_workers", 0),
        seed=options.get("seed", 42),
        device=config["model"].get("device", "cpu"),
        save=True,
        save_period=-1,
        plots=False,
        resume=resume,
        time=options["max_minutes"] / 60 if options.get("max_minutes") else None,
        **native,
    )
    return {
        "checkpoint": str(output / "best.pt"),
        "mask_ap": best,
        "resume_supported": True,
        "resume_semantics": "Native Ultralytics EMA/optimizer resume; not bitwise trajectory replay.",
    }


def train_dfine(
    config: dict, dataset: BenchmarkDataset, output: Path, resume: bool
) -> dict:
    from importlib.resources import files

    from dfine_seg.api.ckpt import load_and_describe
    from dfine_seg.dl.train import Trainer
    from loguru import logger
    from omegaconf import OmegaConf

    from .dfine_bitmap import BitmapLoader

    options = config["training"]
    native_data = output / "dataset"
    native_data.mkdir(parents=True)
    write_json(
        native_data / "bitmap.json",
        {
            "source": str(dataset.root),
            "train": config["splits"]["train"],
            "val": config["splits"]["validation"],
        },
    )
    defaults = OmegaConf.load(str(files("dfine_seg").joinpath("config/default.yaml")))
    cfg = OmegaConf.merge(defaults, options.get("native", {}))
    initial_state, checkpoint_info = load_and_describe(config["model"]["checkpoint"])
    del initial_state
    protected = {
        "model_name": checkpoint_info["model_name"],
        "task": "segment",
        "exp_name": "benchmark",
        "exp": "benchmark",
        "now_dir": "benchmark",
        "train.root": str(output),
        "train.data_path": str(native_data),
        "train.pretrained_model_path": config["model"]["checkpoint"],
        "train.path_to_save": str(output / "native"),
        "train.debug_img_path": str(output / "debug"),
        "train.eval_preds_path": str(output / "eval-preds"),
        "train.label_to_name": dict(enumerate(dataset.label_names)),
        "train.coco_dataset": False,
        "train.use_one_class": False,
        "train.ignore_background_epochs": 0,
        "train.ddp.enabled": False,
        "train.to_visualize_eval": False,
        "train.debug_img_processing": False,
        "train.use_wandb": False,
        "train.decision_metrics": ["coco_mask_ap"],
        "train.epochs": options.get("epochs", 100),
        "train.batch_size": options.get("batch_size", 4),
        "train.num_workers": options.get("num_workers", 0),
        "train.seed": options.get("seed", 42),
        "train.device": config["model"].get("device", "cpu"),
        "train.amp_enabled": options.get("amp", False),
        "train.mosaic_augs.mosaic_prob": 0.0,
        "train.max_walltime_min": options.get("max_minutes"),
    }
    for key, value in protected.items():
        OmegaConf.update(cfg, key, value, merge=False)
    for common, native_key in (
        ("learning_rate", "train.base_lr"),
        ("weight_decay", "train.weight_decay"),
        ("horizontal_flip", "train.augs.left_right_flip"),
    ):
        if common in options:
            OmegaConf.update(cfg, native_key, options[common])
    write_json(output / "native-config.json", OmegaConf.to_container(cfg, resolve=True))
    settings = config["evaluation"]
    epochs = []

    class BenchmarkTrainer(Trainer):
        def evaluate(self, **kwargs):
            self.save_weights("evaluation.pt")
            model_config = {
                **config["model"],
                "checkpoint": str(output / "native" / "evaluation.pt"),
            }
            adapter = load_adapter(
                model_config,
                dataset.label_names,
                settings["score_cutoff"],
                settings["max_detections"],
                settings["mask_threshold"],
            )
            records = collect_predictions(
                adapter, dataset, config["splits"]["validation"], settings
            )
            score = coco_metrics(
                dataset.split(config["splits"]["validation"]),
                records,
                settings["max_detections"],
            )["mask"]["ap"]
            epochs.append(score)
            append_record(
                output / "epochs.jsonl", {"epoch": len(epochs), "mask_ap": score}
            )
            (output / "native" / "evaluation.pt").unlink()
            return {"coco_mask_ap": score}

        def save_model(self, metrics, best_metric):
            # Save a best checkpoint even if every validation AP equals zero.
            if len(epochs) == 1:
                best_metric = -1.0
            return super().save_model(metrics, best_metric)

    # D-FINE-seg exposes no loader factory; scope the substitution to construction.
    with patch("dfine_seg.dl.train.Loader", BitmapLoader):
        trainer = BenchmarkTrainer(cfg)
    # Replace its unbounded file rotation with the suite's two-segment log.
    logger.remove()
    logger.add(BoundedLog(output / "dfine.log"), format="{message}")

    def log_metrics(train_metrics, metrics, loss, epoch, **kwargs):
        # The native table formatter requires metrics from its own evaluator.
        # Retain the actual shared AP and native loss without inventing fields.
        append_record(
            output / "native-metrics.jsonl",
            {"epoch": epoch, "loss": float(loss), **metrics},
        )
        logger.info(f"Epoch {epoch}: loss={loss}, {metrics}")

    with patch("dfine_seg.dl.train.save_metrics", log_metrics):
        trainer.train()
    return {
        "checkpoint": str(output / "native" / "model.pt"),
        "mask_ap": max(epochs),
        "resume_supported": False,
    }
