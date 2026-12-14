from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from flowsis.base import FlowSISBase
from flowsis.pretrained.flow import PTLFlowEstimator
from flowsis.selection import (
    SelectionResult,
    SelectionTracker,
    Track,
    TrackDetection,
    TrackSelector,
)
from flowsis.set_mask import SetMaskOutput
from flowsis.temporal import TemporalRefinementBranch


@dataclass(frozen=True)
class TemporalFramePrediction:
    logits_by_track: dict[int, torch.Tensor]
    masks_by_track: dict[int, torch.Tensor]
    selected: SelectionResult | None
    tracks: tuple[Track, ...]
    used_base_fallback: bool = False
    history_reliability_by_track: dict[int, float] = field(default_factory=dict)
    base_fallback_reason: str | None = None
    candidate_logits_by_track: dict[int, torch.Tensor] = field(default_factory=dict)
    warped_logits_by_track: dict[int, torch.Tensor] = field(default_factory=dict)
    fallback_mask_source: Literal["base", "refined"] | None = None

    @property
    def selected_mask(self) -> torch.Tensor | None:
        if self.selected is None or self.selected.track_id is None:
            return None
        return self.masks_by_track.get(self.selected.track_id)


@dataclass
class _RecurrentTrackState:
    logits: torch.Tensor
    hidden: torch.Tensor
    observation_age: int


class FlowSISTemporal:
    """Stateful inference pipeline with segmentation-independent selection."""

    def __init__(
        self,
        base: FlowSISBase,
        flow: PTLFlowEstimator,
        temporal: TemporalRefinementBranch,
        *,
        tracker: SelectionTracker | None = None,
        selector: TrackSelector | None = None,
        base_fallback: bool = False,
        stale_base_fallback: bool = False,
        fallback_mask: Literal["base", "refined"] = "base",
        skip_initial_refinement: bool = False,
        identity_refinement: bool = False,
    ) -> None:
        if temporal.feature_channels != base.head.mask_dim:
            raise ValueError(
                "Temporal feature channels must equal the base mask feature dimension."
            )
        self.base = base.eval()
        self.flow = flow.eval()
        self.temporal = temporal.eval()
        self.tracker = tracker or SelectionTracker()
        self.selector = selector or TrackSelector()
        self.base_fallback = base_fallback
        self.stale_base_fallback = stale_base_fallback
        self.fallback_mask = fallback_mask
        self.skip_initial_refinement = skip_initial_refinement
        self.identity_refinement = identity_refinement
        self.previous_frame: torch.Tensor | None = None
        self.previous_features: torch.Tensor | None = None
        self.states: dict[int, _RecurrentTrackState] = {}

    @property
    def device(self) -> torch.device:
        return self.base.device

    def reset(self) -> None:
        self.previous_frame = None
        self.previous_features = None
        self.states.clear()
        self.tracker.reset()
        self.selector.reset()

    def accepted_queries(self, scores: torch.Tensor) -> torch.Tensor:
        accepted = (
            (scores >= self.base.detection_threshold).nonzero(as_tuple=False).flatten()
        )
        if self.base.max_detections is not None and accepted.numel():
            order = torch.argsort(scores[accepted], descending=True)
            accepted = accepted[order[: self.base.max_detections]]
        return accepted

    @torch.inference_mode()
    def infer_frame(
        self, bgr_frame: NDArray[np.uint8], *, capture_candidates: bool = False
    ) -> TemporalFramePrediction:
        if bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3:
            raise ValueError(f"Expected an HWC BGR frame, got {bgr_frame.shape}.")
        rgb = np.ascontiguousarray(bgr_frame[..., ::-1])
        inputs = self.base.detector.preprocess([rgb], device_preprocess=True)
        pixels = inputs["pixel_values"].to(self.device)
        pixel_mask = inputs.get("pixel_mask")
        pixel_mask = (
            pixel_mask.to(self.device) if isinstance(pixel_mask, torch.Tensor) else None
        )
        output = self.base(pixels, pixel_mask=pixel_mask)
        frame = (
            torch.from_numpy(rgb)
            .permute(2, 0, 1)[None]
            .to(self.device, dtype=torch.float32)
            / 255.0
        )
        frame = F.interpolate(
            frame, size=pixels.shape[-2:], mode="bilinear", align_corners=False
        )
        backward_flow = (
            None
            if self.previous_frame is None
            else self.flow(frame, self.previous_frame)
        )
        return self.infer_observations(
            output,
            frame,
            backward_flow,
            output_size=bgr_frame.shape[:2],
            capture_candidates=capture_candidates,
        )

    @torch.inference_mode()
    def infer_observations(
        self,
        output: SetMaskOutput,
        frame: torch.Tensor,
        backward_flow: torch.Tensor | None,
        *,
        output_size: tuple[int, int],
        capture_candidates: bool = False,
        reference: TemporalFramePrediction | None = None,
    ) -> TemporalFramePrediction:
        """Refine precomputed observations, optionally replaying another arm's associations."""
        height, width = output.mask_logits.shape[-2:]
        class_scores = output.detector.query_logits.sigmoid()
        scores, labels = class_scores.max(dim=-1)
        accepted = self.accepted_queries(scores[0])
        if reference is None:
            corners = self.base.head.center_to_corners(output.detector.query_boxes[0])
            scale = corners.new_tensor((width, height, width, height))
            boxes = corners.clamp(0.0, 1.0) * scale
            detections = [
                TrackDetection(
                    box=tuple(float(value) for value in boxes[query].tolist()),
                    score=float(scores[0, query]),
                    label=int(labels[0, query]),
                    index=int(query),
                    mask=(
                        output.mask_logits[0, query].sigmoid()
                        >= self.base.mask_threshold
                    )
                    .cpu()
                    .numpy(),
                    class_distribution=output.class_weights[0, query]
                    .float()
                    .cpu()
                    .numpy(),
                    query_embedding=output.detector.query_embeddings[0, query]
                    .float()
                    .cpu()
                    .numpy(),
                    frame_size=(height, width),
                )
                for query in accepted
            ]
            tracks = tuple(self.tracker.update(detections, backward_flow=backward_flow))
        else:
            tracks = reference.tracks
        active_ids = {track.track_id for track in tracks}
        self.states = {
            track_id: state
            for track_id, state in self.states.items()
            if track_id in active_ids
        }
        logits_by_track: dict[int, torch.Tensor] = {}
        masks_by_track: dict[int, torch.Tensor] = {}
        warped_logits_by_track: dict[int, torch.Tensor] = {}
        reliability_by_track: dict[int, torch.Tensor] = {}
        current_frame_only = getattr(self.temporal, "current_frame_only", False)
        for track in tracks:
            observed = track.misses == 0 and track.last_detection_index is not None
            query = track.last_detection_index if observed else 0
            current_logits = (
                output.mask_logits[:, query : query + 1]
                if observed
                else output.mask_logits.new_zeros((1, 1, height, width))
            )
            if self.identity_refinement:
                final_logits = (
                    current_logits
                    if observed
                    else self.temporal.missing_base_logit.to(
                        current_logits.dtype
                    ).expand_as(current_logits)
                )
            elif current_frame_only:
                if self.skip_initial_refinement and track.age == 1:
                    final_logits = current_logits
                else:
                    score = (
                        scores[0, query]
                        if self.temporal.runtime_observation_scores
                        else output.class_weights[0, query].amax()
                    )
                    final_logits, _ = self.temporal.refine_current(
                        frame,
                        current_logits,
                        current_features=output.pixel_features,
                        observation_valid=current_logits.new_tensor([observed]),
                        observation_score=(
                            score.reshape(1)
                            if observed
                            else current_logits.new_zeros(1)
                        ),
                    )
            else:
                previous = self.states.get(track.track_id)
                history_age = (
                    previous.observation_age + 1 if previous is not None else 1
                )
                has_history = (
                    previous is not None
                    and self.previous_frame is not None
                    and self.previous_features is not None
                )
                if not has_history:
                    previous_logits = current_logits
                    previous_hidden = current_logits.new_zeros(
                        (1, self.temporal.hidden_channels, height, width)
                    )
                    previous_frame = frame
                    previous_features = output.pixel_features
                    track_flow = frame.new_zeros((1, 2, *frame.shape[-2:]))
                else:
                    assert (
                        previous is not None
                        and self.previous_frame is not None
                        and self.previous_features is not None
                    )
                    previous_logits = previous.logits
                    previous_hidden = previous.hidden
                    previous_frame = self.previous_frame
                    previous_features = self.previous_features
                    assert backward_flow is not None
                    track_flow = backward_flow
                if self.skip_initial_refinement and not has_history:
                    final_logits = current_logits
                    hidden = previous_hidden
                else:
                    refined = self.temporal(
                        frame,
                        previous_frame,
                        current_logits,
                        previous_logits,
                        track_flow,
                        current_features=output.pixel_features,
                        previous_features=previous_features,
                        previous_hidden=previous_hidden,
                        observation_valid=current_logits.new_tensor([float(observed)]),
                        observation_score=current_logits.new_tensor(
                            [
                                (
                                    0.0
                                    if not observed
                                    and getattr(
                                        self.temporal,
                                        "runtime_observation_scores",
                                        False,
                                    )
                                    else track.score
                                )
                            ]
                        ),
                        class_agreement=current_logits.new_tensor(
                            [track.class_stability]
                        ),
                        history_age=current_logits.new_tensor([history_age]),
                    )
                    assert refined.hidden_state is not None
                    final_logits = refined.final_logits
                    hidden = refined.hidden_state
                    if capture_candidates and has_history:
                        warped_logits_by_track[track.track_id] = (
                            refined.propagated_logits.masked_fill(
                                ~refined.warp_validity.bool(), -20.0
                            )[0, 0]
                        )
                    reliability = getattr(refined, "history_reliability", None)
                    if reliability is not None:
                        reliability_by_track[track.track_id] = reliability.reshape(())
                self.states[track.track_id] = _RecurrentTrackState(
                    final_logits.detach(),
                    hidden.detach(),
                    0 if observed else history_age,
                )
            logits = F.interpolate(
                final_logits,
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            logits_by_track[track.track_id] = logits
            masks_by_track[track.track_id] = (
                logits.sigmoid() >= self.base.mask_threshold
            )
        self.previous_frame = frame
        self.previous_features = (
            None
            if current_frame_only or self.identity_refinement
            else output.pixel_features
        )
        candidate_logits_by_track = logits_by_track.copy() if capture_candidates else {}
        if reference is None:
            selected = self.selector.select(tracks)
            selected_track = next(
                (
                    t
                    for t in tracks
                    if selected is not None and t.track_id == selected.track_id
                ),
                None,
            )
            fallback_reason = None
            if selected is None and self.base_fallback:
                fallback_reason = "no_selection"
            elif (
                self.stale_base_fallback
                and selected_track is not None
                and selected_track.misses
            ):
                fallback_reason = "stale_selection"
            used_fallback = False
            if fallback_reason and accepted.numel():
                order = torch.argsort(scores[0, accepted], descending=True)
                query = int(accepted[order[0]])
                track = next(
                    (
                        t
                        for t in tracks
                        if t.misses == 0 and t.last_detection_index == query
                    ),
                    None,
                )
                if track is not None:
                    selected = SelectionResult(
                        index=query,
                        box=track.box,
                        score=float(scores[0, query]),
                        label=(
                            track.label
                            if self.fallback_mask == "refined"
                            else int(labels[0, query])
                        ),
                        selection_score=float(scores[0, query]),
                        track_length=track.age,
                        matched_frames=track.hits,
                        score_breakdown={f"provisional_{self.fallback_mask}": 1.0},
                        track_id=track.track_id,
                    )
                    used_fallback = True
        else:
            selected = reference.selected
            used_fallback = reference.used_base_fallback
            fallback_reason = reference.base_fallback_reason
        if used_fallback and self.fallback_mask == "base":
            assert selected is not None and selected.track_id is not None
            logits = F.interpolate(
                output.mask_logits[:, selected.index : selected.index + 1],
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            logits_by_track[selected.track_id] = logits
            masks_by_track[selected.track_id] = (
                logits.sigmoid() >= self.base.mask_threshold
            )
        return TemporalFramePrediction(
            logits_by_track,
            masks_by_track,
            selected,
            tuple(tracks),
            used_fallback,
            (
                dict(
                    zip(
                        reliability_by_track,
                        torch.stack(tuple(reliability_by_track.values())).tolist(),
                        strict=True,
                    )
                )
                if reliability_by_track
                else {}
            ),
            fallback_reason if used_fallback else None,
            candidate_logits_by_track,
            warped_logits_by_track,
            fallback_mask_source=self.fallback_mask if used_fallback else None,
        )


__all__ = ["FlowSISTemporal", "TemporalFramePrediction"]
