from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from flowsis.selection.types import Box

COLORS = (
    (230, 180, 90),
    (75, 173, 235),
    (133, 185, 82),
    (186, 132, 204),
    (100, 217, 230),
    (147, 140, 246),
    (194, 205, 101),
    (236, 158, 170),
)
OUTLINE_SHADOW = (24, 24, 24)
OVERLAP_TINT = (186, 186, 186)
VIVID_FILL_COLORS = (
    (235, 155, 0),
    (0, 105, 245),
    (48, 188, 0),
    (242, 50, 120),
    (0, 192, 245),
    (70, 38, 245),
    (255, 85, 0),
    (180, 170, 0),
)
VIVID_OVERLAP_TINT = (210, 0, 215)


class FillOverlay:
    def __init__(self, *, vivid: bool = False) -> None:
        self.colors = VIVID_FILL_COLORS if vivid else COLORS
        self.overlap_tint = VIVID_OVERLAP_TINT if vivid else OVERLAP_TINT
        self.previous_tints: np.ndarray | None = None
        self.previous_coverage: np.ndarray | None = None

    def blend(
        self,
        frame: np.ndarray,
        tints: np.ndarray,
        coverage: np.ndarray,
        alpha: float,
    ) -> np.ndarray:
        # Ease hue changes only where a mask is present in consecutive frames.
        if (
            self.previous_tints is not None
            and self.previous_coverage is not None
            and self.previous_coverage.shape == coverage.shape
        ):
            continuing = self.previous_coverage & coverage
            eased = cv2.addWeighted(self.previous_tints, 0.8, tints, 0.2, 0.0)
            tints[continuing] = eased[continuing]
        self.previous_tints = tints
        self.previous_coverage = coverage
        return cv2.addWeighted(frame, 1.0 - alpha, tints, alpha, 0.0)


OVERLAY_ALPHAS = {"outline": 0.15, "fill": 0.35, "vivid-fill": 0.50}


def overlay_settings(
    style: str, alpha: float | None
) -> tuple[float, FillOverlay | None]:
    if alpha is None:
        alpha = OVERLAY_ALPHAS[style]
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("--mask-alpha must be between zero and one.")
    fill = None if style == "outline" else FillOverlay(vivid=style == "vivid-fill")
    return alpha, fill


@dataclass(frozen=True)
class MaskOverlay:
    mask: NDArray[np.bool_]
    track_id: int
    box: Box
    label: int
    score: float
    query_index: int | None = None
    suffix: str = ""


def render_masks(
    frame: NDArray[np.uint8],
    instances: Sequence[MaskOverlay],
    label_names: tuple[str, ...],
    *,
    mask_alpha: float,
    elapsed_ms: float,
    debug_overlay: bool = False,
    fill_overlay: FillOverlay | None = None,
) -> NDArray[np.uint8]:
    rendered = frame.copy()
    contours = []
    colors = fill_overlay.colors if fill_overlay else COLORS
    coverage = np.zeros(frame.shape[:2], dtype=bool) if fill_overlay else None
    overlap = np.zeros_like(coverage) if coverage is not None else None
    for instance in instances:
        color = colors[instance.track_id % len(colors)]
        mask = instance.mask
        if mask_alpha:
            rendered[mask] = color
        if coverage is not None and overlap is not None:
            overlap |= coverage & mask
            coverage |= mask
        else:
            boundaries, _ = cv2.findContours(
                mask.view(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )
            contours.append((color, boundaries))
    if fill_overlay is not None and coverage is not None and overlap is not None:
        rendered[overlap] = fill_overlay.overlap_tint
        rendered = fill_overlay.blend(frame, rendered, coverage, mask_alpha)
    elif mask_alpha:
        # Blend once so overlapping fills never accumulate opacity.
        cv2.addWeighted(
            frame, 1.0 - mask_alpha, rendered, mask_alpha, 0.0, dst=rendered
        )
    for _, boundaries in contours:
        cv2.drawContours(rendered, boundaries, -1, OUTLINE_SHADOW, 3, cv2.LINE_AA)
    for color, boundaries in contours:
        cv2.drawContours(rendered, boundaries, -1, color, 1, cv2.LINE_AA)
    for instance in instances:
        color = colors[instance.track_id % len(colors)]
        x1, y1, x2, y2 = (round(value) for value in instance.box)
        label_index = instance.label
        label = (
            label_names[label_index]
            if 0 <= label_index < len(label_names)
            else f"class_{label_index}"
        )
        text = f"{label} #{instance.track_id + 1}{instance.suffix}"
        if debug_overlay:
            cv2.rectangle(rendered, (x1, y1), (x2, y2), color, 1)
            text += f" {instance.score:.2f}"
            if instance.query_index is not None:
                text += f" q={instance.query_index}"
        origin = (max(x1, 0), max(y1 - 7, 20))
        cv2.putText(
            rendered,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            OUTLINE_SHADOW,
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            rendered,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color if fill_overlay is None else (224, 224, 224),
            1,
            cv2.LINE_AA,
        )
    if debug_overlay:
        cv2.putText(
            rendered,
            f"{len(instances)} instances | {elapsed_ms:.1f} ms | q/esc: quit",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return rendered
