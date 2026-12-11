import numpy as np
import torch

from flowsis.cli.deploy.live_base import (
    OVERLAP_TINT,
    FillOverlay,
    render_result,
    resize_square_frame,
)
from flowsis.selection import SelectionTracker
from flowsis.set_mask import BasePrediction, InstancePrediction


def test_resize_square_frame_uses_requested_size() -> None:
    frame = np.zeros((480, 480, 3), dtype=np.uint8)

    resized = resize_square_frame(frame, 640)

    assert resized.shape == (640, 640, 3)


def test_resize_square_frame_preserves_frame_without_size() -> None:
    frame = np.zeros((480, 480, 3), dtype=np.uint8)

    resized = resize_square_frame(frame, None)

    assert resized is frame


def test_same_class_overlay_survives_query_reordering_and_a_missed_frame() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    masks = torch.full((2, 100, 100), -10.0)
    masks[0, 30:63, 12:76] = 10.0
    masks[1, 44:77, 24:88] = 10.0
    boxes = torch.tensor([[12, 30, 87, 76], [12, 30, 87, 76]])
    tracker = SelectionTracker()

    def render(
        order: list[int], queries: list[int], fill: FillOverlay | None = None
    ) -> np.ndarray:
        prediction = BasePrediction(
            instances=InstancePrediction(
                query_indices=torch.tensor(queries, dtype=torch.long),
                scores=torch.linspace(0.98, 0.9, len(order)),
                labels=torch.zeros(len(order), dtype=torch.long),
                boxes=boxes[order],
                mask_logits=masks[order],
            ),
            union_logits=None,
        )
        return render_result(
            frame,
            prediction,
            ("forceps",),
            tracker=tracker,
            mask_threshold=0.5,
            mask_alpha=0.15,
            elapsed_ms=0.0,
            fill_overlay=fill,
        )

    first = render([0, 1], [3, 7])
    assert not np.array_equal(first[36, 40], first[70, 40])
    np.testing.assert_array_equal(first[54, 40], first[70, 40])
    np.testing.assert_array_equal(render([1, 0], [15, 28]), first)
    np.testing.assert_array_equal(render([], []), frame)
    np.testing.assert_array_equal(render([0, 1], [4, 9]), first)

    fill = FillOverlay()
    filled = render([0, 1], [3, 7], fill)
    np.testing.assert_array_equal(
        filled[54, 40], np.rint(np.array(OVERLAP_TINT) * 0.15)
    )
    np.testing.assert_array_equal(render([1, 0], [15, 28], fill), filled)

    vivid_fill = FillOverlay(vivid=True)
    vivid = render([0, 1], [3, 7], vivid_fill)
    assert np.ptp(vivid[54, 40]) >= 25
    np.testing.assert_array_equal(render([1, 0], [15, 28], vivid_fill), vivid)


def test_fill_overlay_eases_color_changes_within_current_mask() -> None:
    renderer = FillOverlay()
    frame = np.full((2, 3, 3), 60, dtype=np.uint8)
    original = np.array([[True, True, False], [False, False, False]])
    shifted = np.array([[False, True, True], [False, False, False]])
    warm, cool = (0, 0, 200), (200, 0, 0)

    def render(coverage: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
        tints = frame.copy()
        tints[coverage] = color
        return renderer.blend(frame, tints, coverage, alpha=0.5)

    first = render(original, warm)
    second = render(shifted, cool)
    np.testing.assert_array_equal(first[0, 1], [30, 30, 130])
    np.testing.assert_array_equal(second[0, 0], frame[0, 0])
    np.testing.assert_array_equal(second[0, 1], [50, 30, 110])
    np.testing.assert_array_equal(second[0, 2], [130, 30, 30])
    np.testing.assert_array_equal(render(np.zeros_like(shifted), warm), frame)
    np.testing.assert_array_equal(render(shifted, warm)[0, 1], first[0, 1])
