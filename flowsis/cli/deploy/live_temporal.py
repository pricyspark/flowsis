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
    run_video,
    validate_live_arguments,
)
from flowsis.cli.deploy.overlay import (
    FillOverlay,
    MaskOverlay,
    overlay_settings,
    render_masks,
)
from flowsis.pretrained import load_flow_estimator
from flowsis.temporal_checkpoint import load_temporal_checkpoint
from flowsis.temporal_model import FlowSISTemporal, TemporalFramePrediction
from flowsis.utils import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run temporal FlowSIS inference on a video or camera feed."
    )
    parser.add_argument("--base-model", "--model-path", type=Path, required=True)
    parser.add_argument("--temporal-model", type=Path, required=True)
    parser.add_argument("--flow-model", default="raft_small")
    parser.add_argument("--flow-checkpoint", default="things")
    parser.add_argument(
        "--base-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fall back to the top current detection when no track is selected.",
    )
    parser.add_argument(
        "--stale-base-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fall back when the selected track missed the current detection.",
    )
    parser.add_argument(
        "--fallback-mask",
        choices=("base", "refined"),
        default="refined",
        help="Mask source for the fallback detection. Defaults to refined.",
    )
    parser.add_argument(
        "--show-all-tracks",
        action="store_true",
        help="Show all currently observed tracks alongside the selected mask.",
    )
    add_live_arguments(parser)
    return parser.parse_args()


def render_result(
    frame: NDArray[np.uint8],
    prediction: TemporalFramePrediction,
    label_names: tuple[str, ...],
    *,
    mask_alpha: float,
    elapsed_ms: float,
    debug_overlay: bool = False,
    fill_overlay: FillOverlay | None = None,
    show_all_tracks: bool = False,
) -> NDArray[np.uint8]:
    selected = prediction.selected
    overlays = []
    height, width = frame.shape[:2]
    for track in prediction.tracks:
        selection = (
            selected
            if selected is not None and track.track_id == selected.track_id
            else None
        )
        if selection is None and (not show_all_tracks or track.misses):
            continue
        mask = prediction.masks_by_track.get(track.track_id)
        if mask is None:
            continue
        track_height, track_width = track.frame_size or (height, width)
        sx, sy = width / track_width, height / track_height
        x1, y1, x2, y2 = track.box
        suffix = ""
        if selection is not None and prediction.used_base_fallback:
            suffix = f" | {prediction.fallback_mask_source} fallback"
        elif selection is not None and show_all_tracks:
            suffix = " | selected"
        overlays.append(
            MaskOverlay(
                mask.cpu().numpy(),
                track.track_id,
                (x1 * sx, y1 * sy, x2 * sx, y2 * sy),
                selection.label if selection is not None else track.label,
                selection.score if selection is not None else track.score,
                (
                    selection.index
                    if selection is not None
                    else track.last_detection_index
                ),
                suffix,
            )
        )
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
    device = torch.device(args.device) if args.device else get_device()
    base = load_base(
        args.base_model, device=device, use_amp=False, detector_amp=args.detector_amp
    )
    if args.detection_threshold is not None:
        base.detection_threshold = args.detection_threshold
    if args.mask_threshold is not None:
        base.mask_threshold = args.mask_threshold
    if args.max_detections is not None:
        base.max_detections = args.max_detections
    flow = load_flow_estimator(args.flow_model, args.flow_checkpoint).to(device)
    temporal = load_temporal_checkpoint(args.temporal_model, device=device)
    runtime = FlowSISTemporal(
        base,
        flow,
        temporal,
        base_fallback=args.base_fallback,
        stale_base_fallback=args.stale_base_fallback,
        fallback_mask=args.fallback_mask,
    )

    def render_frame(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
        started = time.perf_counter()
        prediction = runtime.infer_frame(frame)
        return render_result(
            frame,
            prediction,
            base.label_names,
            mask_alpha=mask_alpha,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            debug_overlay=args.debug_overlay,
            fill_overlay=fill_overlay,
            show_all_tracks=args.show_all_tracks,
        )

    frame_count = run_video(
        args, render_frame, window_name="FlowSIS Temporal Segmentation"
    )
    print("live_temporal_complete", {"frames": frame_count, "output": args.output_path})


if __name__ == "__main__":
    main()
