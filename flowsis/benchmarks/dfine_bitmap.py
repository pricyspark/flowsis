"""D-FINE-seg loaders for exact RLE masks, implemented with Codex assistance."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from dfine_seg.dl.dataset import CustomDataset, Loader
from omegaconf import DictConfig

from .adapters import mask_boxes
from .data import BenchmarkDataset, decode_mask


class DfineBitmapDataset(CustomDataset):
    def __init__(
        self,
        source: BenchmarkDataset,
        split_name: str,
        img_size: tuple[int, int],
        mode: str,
        cfg: DictConfig,
    ) -> None:
        if cfg.train.in_channels != 3:
            raise ValueError(
                "The benchmark snapshot contains RGB images; in_channels must be 3."
            )
        self.source = source
        split = source.split(split_name)
        self.images = split["images"]
        self.annotations = {image["id"]: [] for image in self.images}
        for annotation in split["annotations"]:
            self.annotations[annotation["image_id"]].append(annotation)
        paths = [str(source.root / image["file_name"]) for image in self.images]
        super().__init__(img_size, source.root, pd.DataFrame(paths), False, mode, cfg)
        self.transform.set_mask_interpolation(cv2.INTER_NEAREST)
        for transform in self.transform.transforms:
            # Native letterboxing has a separate path for nearest-neighbor masks.
            if hasattr(transform, "dense_mask"):
                transform.dense_mask = True
                transform.mask_fill = 0

    def _assert_has_polygons(self) -> None:
        # Input is validated RLE, not polygon label files.
        pass

    def label_classes(self) -> list[np.ndarray]:
        return [
            np.array([a["category_id"] for a in self.annotations[i["id"]]], dtype=int)
            for i in self.images
        ]

    def __getitem__(self, index: int) -> tuple:
        record = self.images[index]
        image = np.array(self.source.image(record))
        annotations = self.annotations[record["id"]]
        masks = [decode_mask(a["segmentation"]).astype(np.uint8) for a in annotations]
        boxes = [a["bbox"] for a in annotations]
        boxes = np.array(boxes, dtype=np.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        transformed = self.transform(
            image=image,
            masks=masks,
            bboxes=boxes,
            class_labels=[a["category_id"] for a in annotations],
            box_indices=list(range(len(annotations))),
        )
        image_tensor = transformed["image"]
        height, width = image_tensor.shape[1:]
        indices = [int(i) for i in transformed["box_indices"]]
        mask_tensor = (
            torch.stack([transformed["masks"][i].to(torch.uint8) for i in indices])
            if indices
            else torch.zeros((0, height, width), dtype=torch.uint8)
        )
        labels = torch.as_tensor(transformed["class_labels"], dtype=torch.long)
        keep = mask_tensor.bool().flatten(1).any(1)
        mask_tensor, labels = mask_tensor[keep], labels[keep]
        boxes_tensor = mask_boxes(mask_tensor)
        boxes_tensor = torch.cat(
            (
                (boxes_tensor[:, :2] + boxes_tensor[:, 2:]) / 2,
                boxes_tensor[:, 2:] - boxes_tensor[:, :2],
            ),
            dim=1,
        ) / torch.tensor([width, height, width, height])
        return (
            image_tensor,
            labels,
            boxes_tensor,
            mask_tensor,
            str(self.source.root / record["file_name"]),
            torch.tensor([record["height"], record["width"]]),
            None,
            None,
            None,
        )


class BitmapLoader(Loader):
    def _get_splits(self) -> None:
        descriptor = json.loads((self.root_path / "bitmap.json").read_text())
        self.source = BenchmarkDataset(Path(descriptor["source"]))
        self.split_names = {"train": descriptor["train"], "val": descriptor["val"]}
        self.splits = {
            role: pd.DataFrame(
                [i["file_name"] for i in self.source.split(name)["images"]]
            )
            for role, name in self.split_names.items()
        }
        self.splits["test"] = []

    def _make_dataset(self, split: str, mode: str | None = None) -> DfineBitmapDataset:
        return DfineBitmapDataset(
            self.source, self.split_names[split], self.img_size, mode or split, self.cfg
        )

    def build_dataloaders(self, distributed=False):
        if distributed:
            raise ValueError("Bitmap benchmark training supports one device.")
        if self.cfg.train.mosaic_augs.mosaic_prob:
            raise ValueError("Bitmap D-FINE-seg training requires mosaic_prob=0.")
        if self.multiscale_prob:
            raise ValueError("Bitmap D-FINE-seg training requires multiscale_prob=0.")
        return (
            self._build_dataloader_impl(self._make_dataset("train"), shuffle=True),
            self._build_dataloader_impl(self._make_dataset("val")),
            None,
        )
