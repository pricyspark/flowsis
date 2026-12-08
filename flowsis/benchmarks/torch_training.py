from __future__ import annotations

import random
import time
from pathlib import Path

import torch

from .adapters import TorchvisionAdapter, TransformersAdapter
from .data import BenchmarkDataset
from .storage import append_record, write_json
from .training import TrainingDataset, validation_ap


def train_maskrcnn(
    config: dict, dataset: BenchmarkDataset, output: Path, resume: bool
) -> dict:
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
    from torchvision.transforms.functional import pil_to_tensor

    from flowsis.artifacts import atomic_torch_save

    options = config["training"]
    device = config["model"].get("device", "cpu")
    # Supply a downloaded torchvision weights file, keeping initial weights hashed.
    model = maskrcnn_resnet50_fpn_v2(
        weights=None, weights_backbone=None, **options.get("native", {})
    )
    state = torch.load(
        config["model"]["checkpoint"], map_location="cpu", weights_only=True
    )
    model.load_state_dict(state.get("model", state))
    model.roi_heads.box_predictor = FastRCNNPredictor(
        model.roi_heads.box_predictor.cls_score.in_features,
        len(dataset.label_names) + 1,
    )
    predictor = model.roi_heads.mask_predictor
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        predictor.conv5_mask.in_channels,
        predictor.conv5_mask.out_channels,
        len(dataset.label_names) + 1,
    )
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=options.get("learning_rate", 0.0001),
        weight_decay=options.get("weight_decay", 0.01),
    )
    epochs = options.get("epochs", 100)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    amp = options.get("amp", False) and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    generator = torch.Generator().manual_seed(options.get("seed", 42))
    start, best = 0, -1.0
    if resume:
        saved = torch.load(output / "latest.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        start, best = saved["epoch"], saved["best"]
        torch.set_rng_state(saved["torch_rng"])
        if torch.cuda.is_available() and saved["cuda_rng"]:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        random.setstate(saved["python_rng"])
        generator.set_state(saved["loader_rng"])
    training = TrainingDataset(
        dataset, config["splits"]["train"], options.get("horizontal_flip", 0.5)
    )
    loader = torch.utils.data.DataLoader(
        training,
        batch_size=options.get("batch_size", 4),
        shuffle=True,
        num_workers=options.get("num_workers", 0),
        collate_fn=list,
        generator=generator,
    )
    adapter = TorchvisionAdapter.__new__(TorchvisionAdapter)
    adapter.model, adapter.device, adapter.label_names = (
        model,
        device,
        dataset.label_names,
    )
    adapter.mask_threshold = config["evaluation"]["mask_threshold"]
    model.roi_heads.score_thresh = config["evaluation"]["score_cutoff"]
    model.roi_heads.detections_per_img = config["evaluation"]["max_detections"]
    started = time.monotonic()
    for epoch in range(start, epochs):
        model.train()
        loss_sum = 0.0
        for batch in loader:
            images = [
                pil_to_tensor(item["image"]).to(device).float() / 255 for item in batch
            ]
            targets = [
                {
                    "boxes": item["boxes"].to(device),
                    "labels": (item["labels"] + 1).to(device),
                    "masks": item["masks"].to(device),
                }
                for item in batch
            ]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=torch.device(device).type, enabled=amp):
                losses = model(images, targets)
                loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss.")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach())
        scheduler.step()
        model.eval()
        score = validation_ap(adapter, dataset, config)
        improved = score > best
        best = max(best, score)
        state = {
            "model": model.state_dict(),
            "label_names": list(dataset.label_names),
            "epoch": epoch + 1,
            "best": best,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
            ),
            "python_rng": random.getstate(),
            "loader_rng": generator.get_state(),
        }
        atomic_torch_save(state, output / "latest.pt")
        if improved:
            atomic_torch_save(
                {"model": model.state_dict(), "label_names": list(dataset.label_names)},
                output / "best.pt",
            )
            write_json(
                output / "selection.json",
                {"epoch": epoch + 1, "mask_ap": best, "metric": "coco_mask_ap"},
            )
        append_record(
            output / "epochs.jsonl",
            {"epoch": epoch + 1, "loss": loss_sum / len(loader), "mask_ap": score},
        )
        if (
            options.get("max_minutes")
            and time.monotonic() - started >= options["max_minutes"] * 60
        ):
            break
    return {
        "checkpoint": str(output / "best.pt"),
        "mask_ap": best,
        "resume_supported": True,
    }


def train_transformers(
    config: dict, dataset: BenchmarkDataset, output: Path, resume: bool
) -> dict:
    import torch.nn.functional as F
    from transformers import (
        AutoImageProcessor,
        AutoModelForInstanceSegmentation,
        Mask2FormerForUniversalSegmentation,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    options = config["training"]
    backend = config["model"]["backend"]
    source = config["model"]["checkpoint"]
    model_options = dict(config["model"].get("options", {}))
    processor_options = model_options.pop("processor", {})
    if "revision" in model_options:
        processor_options.setdefault("revision", model_options["revision"])
    processor = AutoImageProcessor.from_pretrained(source, **processor_options)
    model_class = (
        Mask2FormerForUniversalSegmentation
        if backend == "mask2former"
        else AutoModelForInstanceSegmentation
    )
    labels = dict(enumerate(dataset.label_names))
    model = model_class.from_pretrained(
        source,
        id2label=labels,
        label2id={name: index for index, name in labels.items()},
        ignore_mismatched_sizes=True,
        **model_options,
    )
    settings = config["evaluation"]
    adapter = TransformersAdapter.__new__(TransformersAdapter)
    adapter.processor, adapter.model, adapter.backend = processor, model, backend
    adapter.label_names, adapter.device = dataset.label_names, config["model"].get(
        "device", "cpu"
    )
    adapter.cutoff, adapter.limit, adapter.mask_threshold = (
        settings["score_cutoff"],
        settings["max_detections"],
        settings["mask_threshold"],
    )

    def collate(batch: list[dict]) -> dict:
        inputs = processor(
            images=[item["image"] for item in batch], return_tensors="pt"
        )
        height, width = inputs.pixel_values.shape[-2:]
        masks, class_labels, targets = [], [], []
        for index, item in enumerate(batch):
            valid = inputs.get("pixel_mask")
            valid_h = (
                int(valid[index].any(dim=1).sum()) if valid is not None else height
            )
            valid_w = int(valid[index].any(dim=0).sum()) if valid is not None else width
            resized = (
                F.interpolate(
                    item["masks"][:, None].float(),
                    size=(valid_h, valid_w),
                    mode="nearest",
                )[:, 0]
                if len(item["masks"])
                else torch.empty((0, valid_h, valid_w))
            )
            resized = F.pad(resized, (0, width - valid_w, 0, height - valid_h))
            masks.append(resized)
            class_labels.append(item["labels"])
            xyxy = item["boxes"] / torch.tensor(
                [item["image"].width, item["image"].height] * 2
            )
            xyxy *= torch.tensor([valid_w / width, valid_h / height] * 2)
            boxes = torch.cat(
                ((xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]), dim=1
            )
            targets.append(
                {
                    "class_labels": item["labels"],
                    "boxes": boxes,
                    "masks": resized,
                    "image_id": torch.tensor(item["image_id"]),
                    "orig_size": torch.tensor(
                        [item["image"].height, item["image"].width]
                    ),
                    "size": torch.tensor([height, width]),
                    "area": resized.flatten(1).sum(1),
                    "iscrowd": torch.zeros(len(resized), dtype=torch.long),
                }
            )
        if backend == "mask2former":
            inputs.update(mask_labels=masks, class_labels=class_labels)
        else:
            inputs["labels"] = targets
        return inputs

    class BenchmarkTrainer(Trainer):
        def evaluate(
            self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"
        ):
            was_training = self.model.training
            self.model.eval()
            adapter.model = self.model
            metrics = {
                f"{metric_key_prefix}_mask_ap": validation_ap(adapter, dataset, config)
            }
            self.model.train(was_training)
            self.log(metrics)
            self.control = self.callback_handler.on_evaluate(
                self.args, self.state, self.control, metrics
            )
            return metrics

    class TimeBudget(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.started = time.monotonic()

        def on_epoch_end(self, args, state, control, **kwargs):
            if (
                options.get("max_minutes")
                and time.monotonic() - self.started >= options["max_minutes"] * 60
            ):
                control.should_training_stop = True
            return control

    native = dict(options.get("native", {}))
    protected = {
        "output_dir",
        "remove_unused_columns",
        "report_to",
        "save_strategy",
        "eval_strategy",
        "save_total_limit",
        "load_best_model_at_end",
        "metric_for_best_model",
        "greater_is_better",
        "logging_strategy",
        "disable_tqdm",
        "use_cpu",
        "push_to_hub",
        "save_only_model",
        "dataloader_drop_last",
        "train_sampling_strategy",
    }
    if native.keys() & protected:
        raise ValueError(
            f"Native Trainer settings override benchmark invariants: {native.keys() & protected}"
        )
    args = TrainingArguments(
        output_dir=str(output / "native"),
        num_train_epochs=options.get("epochs", 100),
        per_device_train_batch_size=options.get("batch_size", 4),
        dataloader_num_workers=options.get("num_workers", 0),
        learning_rate=options.get("learning_rate", 0.0001),
        weight_decay=options.get("weight_decay", 0.01),
        seed=options.get("seed", 42),
        remove_unused_columns=False,
        report_to="none",
        save_strategy="epoch",
        eval_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="mask_ap",
        greater_is_better=True,
        logging_strategy="epoch",
        disable_tqdm=True,
        use_cpu=adapter.device == "cpu",
        fp16=options.get("amp", False) and adapter.device.startswith("cuda"),
        **native,
    )
    trainer = BenchmarkTrainer(
        model=model,
        args=args,
        data_collator=collate,
        train_dataset=TrainingDataset(
            dataset, config["splits"]["train"], options.get("horizontal_flip", 0.5)
        ),
        eval_dataset=TrainingDataset(dataset, config["splits"]["validation"]),
        processing_class=processor,
        callbacks=[TimeBudget()],
    )
    trainer.train(resume_from_checkpoint=True if resume else None)
    trainer.save_model(str(output / "best"))
    processor.save_pretrained(output / "best")
    return {
        "checkpoint": str(output / "best"),
        "mask_ap": trainer.state.best_metric,
        "resume_supported": True,
    }
