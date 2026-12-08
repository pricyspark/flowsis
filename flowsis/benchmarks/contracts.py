from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from PIL import Image


@dataclass(frozen=True)
class Prediction:
    """Independent instance masks and absolute xyxy boxes in original coordinates."""

    boxes: NDArray[np.float32]
    labels: NDArray[np.int64]
    scores: NDArray[np.float32]
    masks: NDArray[np.bool_]

    @classmethod
    def empty(cls, height: int, width: int) -> Prediction:
        return cls(
            np.empty((0, 4), np.float32),
            np.empty(0, np.int64),
            np.empty(0, np.float32),
            np.empty((0, height, width), np.bool_),
        )

    def validate(self, size: tuple[int, int], num_classes: int) -> None:
        count = len(self.scores)
        if (
            self.boxes.shape != (count, 4)
            or self.labels.shape != (count,)
            or self.scores.shape != (count,)
            or self.masks.shape != (count, *size)
        ):
            raise ValueError("Prediction shapes do not match the original image.")
        if self.masks.dtype != np.bool_ or self.labels.dtype.kind not in "iu":
            raise TypeError("Masks must be boolean and labels must be integers.")
        if not np.isfinite(self.boxes).all() or not np.isfinite(self.scores).all():
            raise ValueError("Predictions contain non-finite values.")
        if ((self.scores < 0) | (self.scores > 1)).any():
            raise ValueError("Confidence scores must be between zero and one.")
        if ((self.labels < 0) | (self.labels >= num_classes)).any():
            raise ValueError("Prediction labels are outside the benchmark vocabulary.")
        if (self.boxes[:, 2:] < self.boxes[:, :2]).any():
            raise ValueError("Boxes must use ordered xyxy coordinates.")

    def select(self, cutoff: float, limit: int) -> Prediction:
        order = np.argsort(-self.scores, kind="stable")
        order = order[self.scores[order] >= cutoff][:limit]
        return Prediction(
            self.boxes[order], self.labels[order], self.scores[order], self.masks[order]
        )


class Segmenter(Protocol):
    label_names: tuple[str, ...]

    def predict(self, images: list[Image.Image]) -> list[Prediction]: ...
