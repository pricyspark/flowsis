"""Exact-mask Ultralytics training input, implemented with Codex assistance."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from ultralytics.models.yolo.segment import SegmentationTrainer

from .adapters import mask_boxes
from .data import BenchmarkDataset
from .training import TrainingDataset


class YoloBitmapDataset(TrainingDataset):
    """Letterbox independent masks; preserve holes and disconnected regions."""

    def __init__(
        self,
        dataset: BenchmarkDataset,
        split: str,
        size: int,
        horizontal_flip: float = 0.0,
        vertical_flip: float = 0.0,
    ) -> None:
        super().__init__(dataset, split, horizontal_flip)
        self.size = size
        self.vertical_flip = vertical_flip
        self.im_files = [
            str(dataset.root / image["file_name"]) for image in self.images
        ]
        self.labels = [
            {
                "cls": np.array(
                    [a["category_id"] for a in self.annotations[i["id"]]]
                ).reshape(-1, 1)
            }
            for i in self.images
        ]
        self.rect = False

    def __getitem__(self, index: int) -> dict:
        row = super().__getitem__(index)
        image = torch.from_numpy(np.array(row["image"])).permute(2, 0, 1)
        masks = row["masks"]
        height, width = image.shape[1:]
        scale = self.size / max(height, width)
        resized = (max(1, round(height * scale)), max(1, round(width * scale)))
        image = (
            F.interpolate(
                image[None].float(), resized, mode="bilinear", align_corners=False
            )[0]
            .round()
            .byte()
        )
        masks = (
            F.interpolate(masks[:, None].float(), resized, mode="nearest")[:, 0].bool()
            if len(masks)
            else torch.zeros((0, *resized), dtype=torch.bool)
        )
        top = (self.size - resized[0]) // 2
        left = (self.size - resized[1]) // 2
        padding = (
            left,
            self.size - resized[1] - left,
            top,
            self.size - resized[0] - top,
        )
        image = F.pad(image, padding, value=114)
        masks = F.pad(masks, padding)
        if random.random() < self.vertical_flip:
            image, masks = image.flip(-2), masks.flip(-2)
        keep = masks.flatten(1).any(1)
        masks, labels = masks[keep], row["labels"][keep]
        semantic = torch.zeros((self.size, self.size), dtype=torch.long)
        # Match the native semantic auxiliary target: smallest covering object wins.
        for instance in masks.sum((1, 2)).argsort(descending=True):
            semantic[masks[instance]] = labels[instance]
        boxes = mask_boxes(masks)
        boxes = (
            torch.cat(
                ((boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]), 1
            )
            / self.size
        )
        return {
            "img": image,
            "masks": masks.to(torch.uint8),
            "sem_masks": semantic,
            "cls": labels[:, None].float(),
            "bboxes": boxes,
            "batch_idx": torch.zeros(len(labels), dtype=torch.long),
            "im_file": self.im_files[index],
            "ori_shape": (height, width),
            "resized_shape": (self.size, self.size),
            "ratio_pad": ((scale, scale), (left, top)),
        }

    @staticmethod
    def collate_fn(rows: list[dict]) -> dict:
        return {
            **{
                key: tuple(row[key] for row in rows)
                for key in ("im_file", "ori_shape", "resized_shape", "ratio_pad")
            },
            "img": torch.stack([row["img"] for row in rows]),
            "sem_masks": torch.stack([row["sem_masks"] for row in rows]),
            **{
                key: torch.cat([row[key] for row in rows])
                for key in ("masks", "cls", "bboxes")
            },
            "batch_idx": torch.cat(
                [row["batch_idx"] + index for index, row in enumerate(rows)]
            ),
        }


class BitmapSegmentationTrainer(SegmentationTrainer):
    def get_dataset(self) -> dict:
        # The descriptor contains only the frozen snapshot and train/val names.
        descriptor = json.loads(Path(self.args.data).read_text())
        self.bitmap_source = BenchmarkDataset(Path(descriptor["source"]))
        return {
            "train": descriptor["train"],
            "val": descriptor["val"],
            "names": dict(enumerate(self.bitmap_source.label_names)),
            "nc": len(self.bitmap_source.label_names),
            "channels": 3,
        }

    def build_dataset(
        self, img_path: str, mode: str = "train", batch: int | None = None
    ) -> YoloBitmapDataset:
        return YoloBitmapDataset(
            self.bitmap_source,
            img_path,
            self.args.imgsz,
            self.args.fliplr if mode == "train" else 0.0,
            self.args.flipud if mode == "train" else 0.0,
        )

    def final_eval(self) -> None:
        # Use the suite's original-mask validation and checkpoint selection.
        pass


def bitmap_yolo_options(native: dict) -> dict:
    """Reject polygon-dependent augmentation rather than silently ignoring it."""
    native = dict(native)
    for key in (
        "mosaic",
        "mixup",
        "cutmix",
        "copy_paste",
        "degrees",
        "translate",
        "scale",
        "shear",
        "perspective",
        "hsv_h",
        "hsv_s",
        "hsv_v",
        "multi_scale",
        "bgr",
        "erasing",
        "overlap_mask",
        "rect",
        "tile",
    ):
        if native.get(key, 0):
            raise ValueError(
                f"Bitmap YOLO training does not support native.{key}; use 0/False."
            )
        native[key] = False if key in {"overlap_mask", "rect", "tile"} else 0.0
    if native.get("mask_ratio", 1) != 1:
        raise ValueError("Bitmap YOLO training requires native.mask_ratio=1.")
    native["mask_ratio"] = 1
    native["close_mosaic"] = 0
    return native
