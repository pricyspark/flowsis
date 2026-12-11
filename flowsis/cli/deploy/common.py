from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import datetime
import math
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray


class FrameRecorder:
    """Save rendered frames to a separate MP4 for each recording session."""

    def __init__(self, root: Path, fps: float) -> None:
        self.root = root
        self.fps = fps if math.isfinite(fps) and fps > 0 else 30.0
        self.path: Path | None = None
        self.writer: cv2.VideoWriter | None = None
        self.frame_count = 0

    def toggle(self) -> None:
        if self.path is not None:
            self.close()
            return
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / datetime.now().strftime("%Y%m%d_%H%M%S_%f.mp4")
        self.frame_count = 0
        print(f"Recording started: {self.path}")

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self.path is not None:
            print(f"Recording stopped: {self.frame_count} frames for {self.path}")
            self.path = None

    def write(self, frame: NDArray[np.uint8]) -> None:
        if self.path is None:
            return
        if self.writer is None:
            self.writer = cv2.VideoWriter(
                str(self.path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                (frame.shape[1], frame.shape[0]),
            )
            if not self.writer.isOpened():
                self.writer.release()
                self.writer = None
                raise RuntimeError(f"Unable to open recording video: {self.path}")
        self.writer.write(frame)
        self.frame_count += 1

    def draw_status(self, rendered: NDArray[np.uint8]) -> None:
        recording = self.path is not None
        text = (
            f"REC {self.frame_count} | r: stop recording"
            if recording
            else "r: start recording"
        )
        cv2.putText(
            rendered,
            text,
            (10, rendered.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255) if recording else (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


def resolve_video_source(source: str) -> int | str:
    if source == "live":
        return 0
    if source.isdigit():
        return int(source)
    return source


def center_square(frame: NDArray) -> NDArray:
    height, width = frame.shape[:2]
    size = min(height, width)
    top = (height - size) // 2
    left = (width - size) // 2
    return np.ascontiguousarray(frame[top : top + size, left : left + size])


def add_live_arguments(
    parser: argparse.ArgumentParser, *, mask_threshold_default: float | None = None
) -> None:
    parser.add_argument(
        "--video-source",
        default="live",
        help="Use 'live', a camera index, or a video file path.",
    )
    parser.add_argument("--output-path", type=Path)
    parser.add_argument(
        "--record-dir",
        type=Path,
        default=Path("recordings"),
        help="Save MP4 recordings here when r toggles recording in the live window.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--detection-threshold", type=float)
    parser.add_argument("--mask-threshold", type=float, default=mask_threshold_default)
    parser.add_argument("--max-detections", type=int)
    parser.add_argument(
        "--overlay-style",
        choices=("outline", "fill", "vivid-fill"),
        default="outline",
        help="Use mask contours, muted fills, or high-contrast fills on reflective tools.",
    )
    parser.add_argument(
        "--mask-alpha",
        type=float,
        help="Mask fill opacity. Defaults to 0.15, 0.35, and 0.50 by overlay style.",
    )
    parser.add_argument(
        "--debug-overlay",
        action="store_true",
        help="Show detection boxes, confidence scores, query IDs, and timing.",
    )
    parser.add_argument(
        "--detector-amp",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument(
        "--display-size",
        type=int,
        help=(
            "Resize the square frame to SIZE x SIZE before inference and rendering "
            "(for example, 640)."
        ),
    )
    parser.add_argument("--max-frames", type=int)


def validate_live_arguments(args: argparse.Namespace) -> None:
    for name in ("detection_threshold", "mask_threshold"):
        value = getattr(args, name)
        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError(
                f"--{name.replace('_', '-')} must be between zero and one."
            )
    if args.max_detections is not None and args.max_detections <= 0:
        raise ValueError("--max-detections must be positive.")
    if args.display_size is not None and args.display_size <= 0:
        raise ValueError("--display-size must be positive.")
    if args.no_display and args.output_path is None:
        raise ValueError("--no-display requires --output-path.")


def open_writer(path: Path, *, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps if fps > 0 else 30.0, size
    )
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open output video: {path}")
    return writer


def resize_square_frame(frame: np.ndarray, size: int | None) -> np.ndarray:
    if size is None or frame.shape[:2] == (size, size):
        return frame
    interpolation = cv2.INTER_AREA if size < min(frame.shape[:2]) else cv2.INTER_LINEAR
    return cv2.resize(frame, (size, size), interpolation=interpolation)


def run_video(
    args: argparse.Namespace,
    render_frame: Callable[[NDArray[np.uint8]], NDArray[np.uint8]],
    *,
    window_name: str,
) -> int:
    capture = cv2.VideoCapture(resolve_video_source(args.video_source))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video source: {args.video_source}")
    writer: cv2.VideoWriter | None = None
    recorder = FrameRecorder(args.record_dir, float(capture.get(cv2.CAP_PROP_FPS)))
    frame_count = 0
    try:
        while args.max_frames is None or frame_count < args.max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            frame = center_square(frame)
            frame = resize_square_frame(frame, args.display_size)
            rendered = render_frame(frame)
            recorder.write(rendered)
            if args.output_path is not None:
                if writer is None:
                    writer = open_writer(
                        args.output_path,
                        fps=float(capture.get(cv2.CAP_PROP_FPS)),
                        size=(rendered.shape[1], rendered.shape[0]),
                    )
                writer.write(rendered)
            if not args.no_display:
                recorder.draw_status(rendered)
                cv2.imshow(window_name, rendered)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("r"):
                    recorder.toggle()
                if key in {27, ord("q")}:
                    break
            frame_count += 1
    finally:
        recorder.close()
        capture.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
    return frame_count
