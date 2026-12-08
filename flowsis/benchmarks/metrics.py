from __future__ import annotations

import contextlib
import io
from collections import defaultdict

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy.ndimage import maximum_filter, minimum_filter

from .contracts import Prediction
from .data import decode_mask, encode_mask


def boundary_f1(prediction: np.ndarray, target: np.ndarray) -> float:
    predicted_boundary = maximum_filter(
        prediction, size=3, mode="constant", cval=0
    ) != minimum_filter(prediction, size=3, mode="constant", cval=0)
    target_boundary = maximum_filter(
        target, size=3, mode="constant", cval=0
    ) != minimum_filter(target, size=3, mode="constant", cval=0)
    predicted_count, target_count = int(predicted_boundary.sum()), int(
        target_boundary.sum()
    )
    if not predicted_count or not target_count:
        return float(predicted_count == target_count)
    precision = (
        np.count_nonzero(predicted_boundary & maximum_filter(target_boundary, size=3))
        / predicted_count
    )
    recall = (
        np.count_nonzero(target_boundary & maximum_filter(predicted_boundary, size=3))
        / target_count
    )
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def prediction_records(image_id: int, prediction: Prediction) -> list[dict]:
    return [
        {
            "image_id": image_id,
            "category_id": int(label),
            "score": float(score),
            "bbox": [
                float(box[0]),
                float(box[1]),
                float(box[2] - box[0]),
                float(box[3] - box[1]),
            ],
            "segmentation": encode_mask(mask),
        }
        for box, label, score, mask in zip(
            prediction.boxes,
            prediction.labels,
            prediction.scores,
            prediction.masks,
            strict=True,
        )
    ]


def coco_metrics(
    ground_truth: dict, predictions: list[dict], max_detections: int = 100
) -> dict:
    """Official COCO matching, 101-point interpolation, area ranges and class means."""
    result = {}
    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO()
        truth.dataset = ground_truth
        truth.createIndex()
        for kind in ("segm", "bbox"):
            # loadRes chooses box area if a bbox is present. For mask AP, area must
            # come from the mask, especially for thin instruments and AP by size.
            records = [
                {
                    key: value
                    for key, value in record.items()
                    if key != ("bbox" if kind == "segm" else "segmentation")
                }
                for record in predictions
            ]
            if records:
                detected = truth.loadRes(records)
            else:
                detected = COCO()
                detected.dataset = {
                    "images": ground_truth["images"],
                    "categories": ground_truth["categories"],
                    "annotations": [],
                }
                detected.createIndex()
            evaluator = COCOeval(truth, detected, kind)
            evaluator.params.maxDets = [1, 10, max_detections]
            evaluator.evaluate()
            evaluator.accumulate()
            precision = evaluator.eval["precision"]
            recall = evaluator.eval["recall"]

            def mean_defined(values: np.ndarray) -> float | None:
                values = values[values >= 0]
                return float(values.mean()) if values.size else None

            prefix = "mask" if kind == "segm" else "box"
            result[prefix] = {
                "ap": mean_defined(precision[:, :, :, 0, -1]),
                "ap50": mean_defined(precision[0, :, :, 0, -1]),
                "ap75": mean_defined(precision[5, :, :, 0, -1]),
                "ap_small": mean_defined(precision[:, :, :, 1, -1]),
                "ap_medium": mean_defined(precision[:, :, :, 2, -1]),
                "ap_large": mean_defined(precision[:, :, :, 3, -1]),
                "ar": mean_defined(recall[:, :, 0, -1]),
                "per_class": {
                    category["name"]: {
                        "ap": mean_defined(precision[:, :, index, 0, -1]),
                        "ap50": mean_defined(precision[0, :, index, 0, -1]),
                    }
                    for index, category in enumerate(
                        sorted(
                            ground_truth["categories"], key=lambda value: value["id"]
                        )
                    )
                },
            }
    return result


def operating_metrics(
    ground_truth: dict, predictions: list[dict], threshold: float
) -> dict:
    """Image-averaged foreground union scores and class-aware mask matching at .5."""
    truth_by_image, predicted_by_image = defaultdict(list), defaultdict(list)
    for annotation in ground_truth["annotations"]:
        truth_by_image[annotation["image_id"]].append(annotation)
    for prediction in predictions:
        if prediction["score"] >= threshold:
            predicted_by_image[prediction["image_id"]].append(prediction)
    images = []
    tp = fp = fn = empty_fp = empty_images = 0
    for image in ground_truth["images"]:
        image_id = image["id"]
        targets = truth_by_image[image_id]
        detected = sorted(
            predicted_by_image[image_id], key=lambda value: -value["score"]
        )
        target_union = np.zeros((image["height"], image["width"]), np.bool_)
        predicted_union = np.zeros_like(target_union)
        target_masks = [decode_mask(target["segmentation"]) for target in targets]
        for mask in target_masks:
            target_union |= mask
        used: set[int] = set()
        for prediction in detected:
            mask = decode_mask(prediction["segmentation"])
            predicted_union |= mask
            candidates = [
                index
                for index, target in enumerate(targets)
                if index not in used
                and target["category_id"] == prediction["category_id"]
            ]
            overlaps = [
                float(
                    np.count_nonzero(mask & target_masks[index])
                    / max(np.count_nonzero(mask | target_masks[index]), 1)
                )
                for index in candidates
            ]
            if overlaps and max(overlaps) >= 0.5:
                used.add(candidates[int(np.argmax(overlaps))])
        intersection = int(np.count_nonzero(target_union & predicted_union))
        area = int(target_union.sum() + predicted_union.sum())
        union = int(np.count_nonzero(target_union | predicted_union))
        # Both empty is a correct foreground prediction, with score one.
        images.append(
            {
                "image_id": image_id,
                "union_dice": 2 * intersection / area if area else 1.0,
                "union_iou": intersection / union if union else 1.0,
                "union_boundary_f1": boundary_f1(predicted_union, target_union),
            }
        )
        tp += len(used)
        fp += len(detected) - len(used)
        fn += len(targets) - len(used)
        if not targets:
            empty_images += 1
            empty_fp += len(detected)
    return {
        "threshold": threshold,
        "union_dice": float(np.mean([image["union_dice"] for image in images])),
        "union_iou": float(np.mean([image["union_iou"] for image in images])),
        "union_boundary_f1": float(
            np.mean([image["union_boundary_f1"] for image in images])
        ),
        "boundary_tolerance_pixels": 1,
        "mask_precision50": tp / (tp + fp) if tp + fp else 0.0,
        "mask_recall50": tp / (tp + fn) if tp + fn else 0.0,
        "mask_f1_50": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "false_positives_per_empty_image": (
            empty_fp / empty_images if empty_images else None
        ),
        "images": images,
    }


def calibrate_threshold(
    ground_truth: dict, predictions: list[dict], cutoff: float
) -> dict:
    candidates = sorted({cutoff, *np.linspace(max(cutoff, 0.05), 1, 20).tolist()})
    truth_by_image, predicted_by_image = defaultdict(list), defaultdict(list)
    for target in ground_truth["annotations"]:
        truth_by_image[target["image_id"]].append(target)
    for prediction in predictions:
        predicted_by_image[prediction["image_id"]].append(prediction)
    matches = []
    for image in ground_truth["images"]:
        targets = truth_by_image[image["id"]]
        detected = sorted(
            predicted_by_image[image["id"]], key=lambda value: -value["score"]
        )
        if not detected:
            continue
        overlaps = (
            mask_utils.iou(
                [record["segmentation"] for record in detected],
                [record["segmentation"] for record in targets],
                [0] * len(targets),
            )
            if targets
            else np.zeros((len(detected), 0))
        )
        used: set[int] = set()
        for index, prediction in enumerate(detected):
            candidates_for_class = [
                target_index
                for target_index, target in enumerate(targets)
                if target_index not in used
                and target["category_id"] == prediction["category_id"]
            ]
            matched = False
            if candidates_for_class:
                best = max(
                    candidates_for_class,
                    key=lambda target_index: overlaps[index, target_index],
                )
                if overlaps[index, best] >= 0.5:
                    used.add(best)
                    matched = True
            matches.append((prediction["score"], matched))
    scores = np.array([score for score, _ in matches])
    true_positives = np.array([matched for _, matched in matches], dtype=np.bool_)
    curve = []
    targets_count = len(ground_truth["annotations"])
    for threshold in candidates:
        accepted = scores >= threshold
        tp = int(true_positives[accepted].sum())
        denominator = int(accepted.sum()) + targets_count
        curve.append(
            {
                "threshold": threshold,
                "mask_f1_50": 2 * tp / denominator if denominator else 0.0,
            }
        )
    # Prefer the higher threshold when validation F1 ties.
    best = max(curve, key=lambda point: (point["mask_f1_50"], point["threshold"]))
    return {"threshold": best["threshold"], "objective": "mask_f1_50", "curve": curve}


def bootstrap_union(
    operating: dict, sample_groups: dict[int, str], seed: int, repetitions: int
) -> dict:
    """Paired comparisons can reuse the same seed and identical group ordering."""
    groups = sorted(set(sample_groups.values()))
    if repetitions <= 0 or len(groups) < 2:
        return {"groups": len(groups), "intervals": None}
    by_group = {group: [] for group in groups}
    for record in operating["images"]:
        by_group[sample_groups[record["image_id"]]].append(record)
    # Weight groups by their image counts, matching the reported image mean.
    totals = np.array(
        [
            [
                sum(record[metric] for record in by_group[group])
                for metric in ("union_dice", "union_iou")
            ]
            for group in groups
        ]
    )
    counts = np.array([len(by_group[group]) for group in groups])
    rng = np.random.default_rng(seed)
    values = np.empty((repetitions, 2))
    for index in range(repetitions):
        selected = rng.integers(0, len(groups), len(groups))
        values[index] = totals[selected].sum(axis=0) / counts[selected].sum()
    return {
        "groups": len(groups),
        "repetitions": repetitions,
        "seed": seed,
        "intervals": {
            metric: np.quantile(values[:, index], [0.025, 0.975]).tolist()
            for index, metric in enumerate(("union_dice", "union_iou"))
        },
    }
