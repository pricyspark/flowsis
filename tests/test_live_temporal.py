from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from pytest import MonkeyPatch

from flowsis.cli.deploy import live_temporal
from flowsis.cli.deploy.overlay import MaskOverlay
from flowsis.selection import SelectionResult, SelectionTracker, TrackDetection
from flowsis.temporal_model import TemporalFramePrediction


def test_overlay_uses_runtime_selection_and_can_show_other_observed_tracks(
    monkeypatch: MonkeyPatch,
) -> None:
    tracker = SelectionTracker()
    first, second = tracker.update(
        [
            TrackDetection((2, 4, 12, 16), 0.8, 0, index=7, frame_size=(20, 20)),
            TrackDetection((12, 4, 19, 16), 0.9, 0, index=8, frame_size=(20, 20)),
        ]
    )
    selected = SelectionResult(
        index=8,
        box=second.box,
        score=0.9,
        label=1,
        selection_score=0.9,
        track_length=1,
        matched_frames=1,
        score_breakdown={},
        track_id=second.track_id,
    )
    mask = torch.zeros((40, 40), dtype=torch.bool)
    mask[9:31, 25:37] = True
    prediction = TemporalFramePrediction(
        logits_by_track={},
        masks_by_track={first.track_id: torch.ones_like(mask), second.track_id: mask},
        selected=selected,
        tracks=(first, second),
        used_base_fallback=True,
        fallback_mask_source="refined",
    )
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    overlays: list[MaskOverlay] = []

    def capture_overlays(
        image: NDArray[np.uint8],
        instances: Sequence[MaskOverlay],
        label_names: tuple[str, ...],
        **options: object,
    ) -> NDArray[np.uint8]:
        overlays[:] = instances
        return image

    monkeypatch.setattr(live_temporal, "render_masks", capture_overlays)
    live_temporal.render_result(
        frame, prediction, ("forceps", "scissors"), mask_alpha=0.45, elapsed_ms=0.0
    )
    (chosen,) = overlays
    assert chosen.track_id == second.track_id
    assert chosen.label == selected.label
    assert chosen.box == (24, 8, 38, 32)
    assert chosen.suffix == " | refined fallback"
    np.testing.assert_array_equal(chosen.mask, mask.numpy())

    live_temporal.render_result(
        frame,
        prediction,
        ("forceps", "scissors"),
        show_all_tracks=True,
        mask_alpha=0.45,
        elapsed_ms=0.0,
    )
    assert [overlay.track_id for overlay in overlays] == [
        first.track_id,
        second.track_id,
    ]
