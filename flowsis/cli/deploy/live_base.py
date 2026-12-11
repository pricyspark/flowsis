from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from flowsis.base_checkpoint import load_base
from flowsis.cli.deploy.common import (
    add_live_arguments,
    open_writer as open_writer,
    resize_square_frame as resize_square_frame,
    run_video,
    validate_live_arguments,
)
from flowsis.cli.deploy.overlay import (
    OVERLAP_TINT as OVERLAP_TINT,
    FillOverlay as FillOverlay,
    MaskOverlay,
    overlay_settings,
    render_masks,
)
from flowsis.selection import SelectionTracker, detections_from_mapping
from flowsis.set_mask import BasePrediction
from flowsis.utils import get_device

WINDOW_NAME = "FlowSIS Set Segmentation"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run set-based FlowSIS inference on a video or camera feed."
    )
    parser.add_argument("--model-path", type=Path, default=Path("outputs/base/final"))
    add_live_arguments(parser, mask_threshold_default=0.5)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cpu-preprocess", action="store_true")
    return parser.parse_args()


def render_result(
    frame: np.ndarray,
    prediction: BasePrediction,
    label_names: tuple[str, ...],
    *,
    tracker: SelectionTracker,
    mask_threshold: float,
    mask_alpha: float,
    elapsed_ms: float,
    debug_overlay: bool = False,
    fill_overlay: FillOverlay | None = None,
) -> np.ndarray:
    instances = prediction.instances
    masks = (instances.mask_logits.sigmoid() >= mask_threshold).cpu().numpy()
    detections = detections_from_mapping(
        {
            "boxes": instances.boxes,
            "labels": instances.labels,
            "scores": instances.scores,
            "masks": masks,
            "frame_size": frame.shape[:2],
        }
    )
    queries = instances.query_indices.cpu().tolist() if debug_overlay else []
    overlays = [
        MaskOverlay(
            masks[index],
            track.track_id,
            track.box,
            track.label,
            track.score,
            queries[index] if debug_overlay else None,
        )
        for track in tracker.update(detections)
        if track.misses == 0 and (index := track.last_detection_index) is not None
    ]
    return render_masks(
        frame,
        overlays,
        label_names,
        mask_alpha=mask_alpha,
        elapsed_ms=elapsed_ms,
        debug_overlay=debug_overlay,
        fill_overlay=fill_overlay,
    )


def main() -> None:
    args = parse_args()
    validate_live_arguments(args)
    mask_alpha, fill_overlay = overlay_settings(args.overlay_style, args.mask_alpha)
    model = load_base(
        args.model_path,
        device=torch.device(args.device) if args.device else get_device(),
        use_amp=args.amp,
        detector_amp=args.detector_amp,
        device_preprocess=not args.cpu_preprocess,
    )
    tracker = SelectionTracker()

    def render_frame(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
        started = time.perf_counter()
        prediction = model.infer_frame(
            frame,
            detection_threshold=args.detection_threshold,
            max_detections=args.max_detections,
        )
        return render_result(
            frame,
            prediction,
            model.label_names,
            tracker=tracker,
            mask_threshold=args.mask_threshold,
            mask_alpha=mask_alpha,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            debug_overlay=args.debug_overlay,
            fill_overlay=fill_overlay,
        )

    frame_count = run_video(args, render_frame, window_name=WINDOW_NAME)
    print("live_base_complete", {"frames": frame_count, "output": args.output_path})


if __name__ == "__main__":
    main()
