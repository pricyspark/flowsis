"""Base evaluation regression tests."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flowsis.cli.eval.evaluate_base import (
    _mask_separation_diagnostics,
    _precision_recall_curve,
    evaluate_model_with_curves,
    write_precision_recall_curves,
)
from flowsis.matching import box_overlap_stratum, corners_to_center


def test_precision_recall_curve_ranks_predictions_by_score() -> None:
    curve = _precision_recall_curve(
        [(0.7, True), (0.8, False), (0.9, True)],
        targets=2,
    )

    np.testing.assert_allclose(curve["scores"], [0.9, 0.8, 0.7])
    np.testing.assert_allclose(curve["recall"], [0.5, 0.5, 1.0])
    np.testing.assert_allclose(curve["precision"], [1.0, 0.5, 2.0 / 3.0])


@pytest.mark.parametrize(
    ("boxes", "threshold", "expected"),
    [
        ([], 0.0, "empty"),
        ([[0, 0, 1, 1]], 0.0, "nonoverlapping"),
        ([[0, 0, 0.5, 1], [0.5, 0, 1, 1]], 0.0, "nonoverlapping"),
        ([[0, 0, 0.5, 0.5], [0.75, 0.75, 1, 1]], 0.0, "nonoverlapping"),
        ([[0, 0, 1, 1], [0, 0, 0.5, 0.5]], 0.0, "overlapping"),
        ([[0, 0, 1, 1], [0, 0, 0.5, 0.5]], 0.25, "nonoverlapping"),
        ([[0, 0, 1, 1], [0, 0, 0.5, 0.5]], 0.24, "overlapping"),
        ([[0, 0, 0, 0], [0, 0, 0, 0]], 0.0, "nonoverlapping"),
    ],
)
def test_overlap_groups_use_distinct_box_pairs(boxes, threshold, expected):
    assert (
        box_overlap_stratum(torch.tensor(boxes).reshape(-1, 4), threshold) == expected
    )


@pytest.fixture
def evaluation_case():
    boxes = torch.tensor(
        [
            [0, 0, 0.75, 0.75],
            [0.25, 0.25, 1, 1],
            [0, 0, 0.25, 0.25],
            [0.75, 0.75, 1, 1],
            [0.25, 0.25, 0.75, 0.75],
        ]
    )
    masks = torch.zeros(5, 8, 8)
    for index, box in enumerate(boxes):
        x0, y0, x1, y1 = (box * 8).int().tolist()
        masks[index, y0:y1, x0:x1] = 1
    object_images = torch.tensor([0, 0, 1, 1, 2])
    query_boxes = torch.zeros(4, 2, 4)
    query_boxes[0] = corners_to_center(boxes[:2])
    query_boxes[1] = corners_to_center(boxes[2:4])
    query_boxes[2, 0] = corners_to_center(boxes[4])
    logits = torch.full((4, 2, 2), -8.0)
    logits[0, :, 0] = torch.tensor([8.0, 7.0])
    logits[1, :, 1] = torch.tensor([6.0, 5.0])  # Incorrect classes only here.
    logits[2:, 0, 0] = 4.0  # Includes one empty-image false positive.
    mask_logits = torch.full((4, 2, 8, 8), -8.0)
    mask_logits[0] = masks[:2] * 16 - 8
    mask_logits[1] = masks[2:4] * 16 - 8
    mask_logits[2, 0] = masks[4] * 16 - 8
    detector_output = SimpleNamespace(query_logits=logits, query_boxes=query_boxes)
    model = SimpleNamespace(
        device=torch.device("cpu"),
        detection_threshold=0.5,
        label_names=("tool", "other"),
        eval=lambda: None,
        detector_autocast_context=nullcontext,
        detector=SimpleNamespace(
            preprocess=lambda *a, **kw: {"pixel_values": torch.zeros(4, 3, 8, 8)},
            forward_features=lambda *a, **kw: detector_output,
        ),
        head=lambda *a, **kw: SimpleNamespace(
            detector=detector_output, mask_logits=mask_logits
        ),
    )
    batch = {
        "images": [None] * 4,
        "batch_size": 4,
        "object_image_indices": object_images,
        "object_labels": torch.zeros(5, dtype=torch.long),
        "object_boxes": boxes,
        "target_masks": masks,
    }
    args = SimpleNamespace(
        detection_threshold=None,
        mask_threshold=0.5,
        amp=False,
        max_images=None,
        overlap_iou_threshold=0.0,
    )
    return model, [batch], args


def test_evaluation_separates_overlap_metrics_and_keeps_overall(
    evaluation_case, tmp_path
):
    summary, curves = evaluate_model_with_curves(*evaluation_case)
    overlap = summary["overlap_strata"]["overlapping"]
    separate = summary["overlap_strata"]["nonoverlapping"]
    empty = summary["overlap_strata"]["empty"]
    assert (overlap["images"], overlap["targets"], overlap["predictions"]) == (1, 2, 2)
    assert (separate["images"], separate["targets"], separate["predictions"]) == (
        2,
        3,
        3,
    )
    assert (empty["images"], empty["targets"], empty["predictions"]) == (1, 0, 1)
    for name in ("box_ap50", "mask_ap50", "matched_dice", "precision", "recall"):
        assert overlap[name] == pytest.approx(1.0)
        # Two higher-scored false positives precede the only correct prediction.
        expected = 1 / 9 if name in ("box_ap50", "mask_ap50") else 1 / 3
        assert separate[name] == pytest.approx(expected)
    assert separate["oracle_dice"] == pytest.approx(1.0)
    assert empty["box_ap50"] is None
    assert empty["mask_ap50"] is None
    assert empty["matched_dice"] is None
    assert empty["precision"] == 0.0
    assert (summary["images"], summary["targets"], summary["predictions"]) == (4, 5, 6)
    assert summary["matched_dice"] == pytest.approx(3 / 5)
    assert summary["precision"] == pytest.approx(3 / 6)
    assert summary["recall"] == pytest.approx(3 / 5)
    assert summary["box_ap50"] == pytest.approx((1 + 1 + 3 / 5) / 5)
    assert summary["false_positives_per_empty_image"] == 1
    assert "box AP50 (overlapping)" in curves
    assert "mask AP50 (nonoverlapping)" in curves
    average_precision = {
        "box AP50": summary["box_ap50"],
        "mask AP50": summary["mask_ap50"],
    }
    for stratum in ("overlapping", "nonoverlapping"):
        for metric in ("box", "mask"):
            average_precision[f"{metric} AP50 ({stratum})"] = summary["overlap_strata"][
                stratum
            ][f"{metric}_ap50"]
    write_precision_recall_curves(tmp_path, curves, average_precision)
    assert "box AP50 (overlapping)" in (tmp_path / "precision_recall.csv").read_text()
    assert (tmp_path / "precision_recall.png").stat().st_size > 0


def test_evaluation_respects_max_images_within_batch(evaluation_case):
    model, loader, args = evaluation_case
    args.max_images = 1
    summary, curves = evaluate_model_with_curves(model, loader, args)
    assert (summary["images"], summary["targets"], summary["predictions"]) == (1, 2, 2)
    assert summary["matched_dice"] == 1.0
    assert summary["box_ap50"] == 1.0
    assert summary["overlap_strata"]["nonoverlapping"]["images"] == 0
    assert summary["overlap_strata"]["nonoverlapping"]["precision"] is None
    assert "box AP50 (nonoverlapping)" not in curves


def test_instance_diagnostics_count_exclusive_neighbor_spill_and_misses(
    evaluation_case,
):
    model, loader, args = evaluation_case
    result = model.head()
    targets = loader[0]["target_masks"]
    result.mask_logits[0, 0] = torch.maximum(targets[0], targets[1]) * 16 - 8
    args.instance_diagnostics = True

    summary, _ = evaluate_model_with_curves(model, loader, args)
    diagnostics = summary["instance_diagnostics"]
    overlapping = diagnostics["overlapping_multi"]
    assert overlapping["localized_matches"] == 2
    assert overlapping["neighbor_spill_pixels"] == 20
    assert overlapping["neighbor_spill_fraction"] == pytest.approx(20 / 92)
    assert overlapping["visible_pixel_recall"] == 1.0
    assert overlapping["merged_images"] == 1
    assert overlapping["merged_queries"] == 1
    assert diagnostics["nonoverlapping_multi"]["class_independent_matched_dice"] == 1.0
    assert diagnostics["multi"]["wrong_class_box_targets"] == 2
    assert (
        diagnostics["multi"]["wrong_class_box_targets"]
        == diagnostics["same_class_multi"]["wrong_class_box_targets"]
    )
    assert diagnostics["nonoverlapping_multi"]["neighbor_spill_fraction"] is None
    assert diagnostics["all"]["visible_pixel_recall"] == pytest.approx(88 / 96)


def test_mask_separation_counts_unmatched_targets_as_zero() -> None:
    targets = torch.tensor([[[1, 0]], [[0, 1]]], dtype=torch.bool)
    dice_sum, merged = _mask_separation_diagnostics(
        targets.any(0, keepdim=True), targets
    )
    assert dice_sum / len(targets) == pytest.approx(1 / 3)
    assert merged == 1
    assert _mask_separation_diagnostics(targets.flip(0), targets) == (2.0, 0)
    assert _mask_separation_diagnostics(targets[:0], targets) == (0.0, 0)


def test_current_reference_refines_only_accepted_queries_and_counts_capture_misses(
    evaluation_case,
):
    model, loader, args = evaluation_case
    original_head = model.head

    def head(*a, **kw):
        output = original_head(*a, **kw)
        output.pixel_features = torch.zeros(4, 2, 8, 8)
        return output

    model.head = head
    batch = loader[0]
    batch["images"] = torch.zeros(4, 3, 8, 8, dtype=torch.uint8)
    batch["capture_groups"] = ["capture-a", "capture-b", "capture-b", "empty"]
    args.detection_threshold = 0.9995
    args.accepted_ap_only = args.by_capture = True
    calls = []

    def refine(frame, logits, **kwargs):
        calls.append(len(frame))
        return logits - 20, None

    refiner = SimpleNamespace(runtime_observation_scores=True, refine_current=refine)
    summary, _ = evaluate_model_with_curves(
        model, loader, args, current_refiner=refiner
    )

    assert calls == [1]
    assert summary["box_ap50"] == pytest.approx(1 / 5)
    assert summary["mask_ap50"] == 0
    assert summary["by_capture"]["capture-a"]["targets"] == 2
    assert summary["by_capture"]["capture-b"] == {"targets": 3, "matched_dice": 0}


def test_overlap_threshold_changes_group_without_changing_overall(evaluation_case):
    model, loader, args = evaluation_case
    args.overlap_iou_threshold = 0.5
    summary, _ = evaluate_model_with_curves(model, loader, args)
    assert summary["overlap_iou_threshold"] == 0.5
    assert summary["overlap_strata"]["overlapping"]["images"] == 0
    assert summary["overlap_strata"]["overlapping"]["box_ap50"] is None
    assert summary["overlap_strata"]["nonoverlapping"]["targets"] == 5
    assert summary["matched_dice"] == pytest.approx(3 / 5)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan")])
def test_invalid_overlap_threshold_is_rejected(evaluation_case, threshold):
    model, loader, args = evaluation_case
    args.overlap_iou_threshold = threshold
    with pytest.raises(ValueError, match="overlap-iou-threshold"):
        evaluate_model_with_curves(model, loader, args)
