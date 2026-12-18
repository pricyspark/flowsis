from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset
from scipy.optimize import linear_sum_assignment

from flowsis.artifacts import atomic_write_text
from flowsis.base_checkpoint import load_base
from flowsis.cli.common import dataset_from_args, ensure_split_exists
from flowsis.cli.eval.profile_base import synchronize
from flowsis.cli.train.train_base import (
    build_dataloader,
    build_dataset,
    load_label_names,
)
from flowsis.matching import (
    box_overlap_stratum,
    center_to_corners,
    match_object_queries,
)
from flowsis.utils import build_autocast_context, get_device, set_seed
from flowsis.set_mask import SetMaskOutput
from flowsis.temporal import TemporalRefinementBranch
from flowsis.temporal_checkpoint import load_temporal_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate set-based FlowSIS instance and union segmentation."
    )
    parser.add_argument("--model-path", type=Path, default=Path("outputs/base/final"))
    parser.add_argument("--dataset-path", default="data/segmentation-dataset")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--output-path", type=Path, default=Path("outputs/base-eval.json")
    )
    parser.add_argument(
        "--pr-output-dir",
        type=Path,
        help="Write box and mask AP50 precision-recall curves as CSV and PNG.",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--detection-threshold", type=float)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--instance-diagnostics", action="store_true")
    parser.add_argument("--by-capture", action="store_true")
    parser.add_argument("--measure-latency", action="store_true")
    parser.add_argument(
        "--accepted-ap-only",
        action="store_true",
        help="Compute AP using candidates at or above the detection threshold.",
    )
    parser.add_argument(
        "--current-frame-refiner",
        type=Path,
        help="Apply a saved current-frame-only refiner to accepted queries.",
    )
    parser.add_argument(
        "--overlap-iou-threshold",
        type=float,
        default=0.0,
        help="Group images as overlapping if any ground-truth box pair has IoU "
        "strictly above this value (default: any positive intersection).",
    )
    parser.add_argument(
        "--oracle-target-text",
        action="store_true",
        help="Use target one-hot text for matched queries to isolate text-mixture errors.",
    )
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--device")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--detector-amp",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.current_frame_refiner and not args.accepted_ap_only:
        parser.error("--current-frame-refiner requires --accepted-ap-only.")
    return args


def _mask_metrics(
    prediction: torch.Tensor, target: torch.Tensor
) -> tuple[float, float]:
    prediction = prediction.bool()
    target = target.bool()
    intersection = float((prediction & target).sum().item())
    prediction_area = float(prediction.sum().item())
    target_area = float(target.sum().item())
    union = prediction_area + target_area - intersection
    dice = (2.0 * intersection + 1.0) / (prediction_area + target_area + 1.0)
    iou = (intersection + 1.0) / (union + 1.0)
    return dice, iou


def _boundary(mask: torch.Tensor) -> torch.Tensor:
    values = mask.float()[None, None]
    dilated = F.max_pool2d(values, 3, stride=1, padding=1)
    eroded = -F.max_pool2d(-values, 3, stride=1, padding=1)
    return (dilated != eroded)[0, 0]


def _boundary_f1(prediction: torch.Tensor, target: torch.Tensor) -> float:
    predicted_boundary = _boundary(prediction)
    target_boundary = _boundary(target)
    predicted_neighborhood = F.max_pool2d(
        predicted_boundary.float()[None, None], 3, stride=1, padding=1
    )[0, 0].bool()
    target_neighborhood = F.max_pool2d(
        target_boundary.float()[None, None], 3, stride=1, padding=1
    )[0, 0].bool()
    precision = (
        predicted_boundary & target_neighborhood
    ).sum() / predicted_boundary.sum().clamp_min(1)
    recall = (
        target_boundary & predicted_neighborhood
    ).sum() / target_boundary.sum().clamp_min(1)
    return float(
        (2.0 * precision * recall / (precision + recall).clamp_min(1e-7)).item()
    )


def _box_iou(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    top_left = torch.maximum(left[..., None, :2], right[..., :2])
    bottom_right = torch.minimum(left[..., None, 2:], right[..., 2:])
    intersection = (bottom_right - top_left).clamp_min(0.0).prod(dim=-1)
    left_area = (
        (left[..., 2:] - left[..., :2]).clamp_min(0.0).prod(dim=-1, keepdim=True)
    )
    right_area = (right[..., 2:] - right[..., :2]).clamp_min(0.0).prod(dim=-1)
    return intersection / (left_area + right_area - intersection).clamp_min(1e-7)


def _average_precision(records: list[tuple[float, bool]], targets: int) -> float:
    if targets == 0:
        return 0.0
    records.sort(key=lambda item: item[0], reverse=True)
    true_positives = 0
    precision_sum = 0.0
    for rank, (_, is_true_positive) in enumerate(records, start=1):
        if is_true_positive:
            true_positives += 1
            precision_sum += true_positives / rank
    return precision_sum / targets


def _precision_recall_curve(
    records: list[tuple[float, bool]], targets: int
) -> dict[str, np.ndarray]:
    ranked = sorted(records, key=lambda item: item[0], reverse=True)
    scores = np.asarray([score for score, _ in ranked], dtype=np.float64)
    true_positives = np.asarray(
        [is_true_positive for _, is_true_positive in ranked], dtype=np.float64
    )
    cumulative_true_positives = np.cumsum(true_positives)
    cumulative_false_positives = np.cumsum(1.0 - true_positives)
    recall = (
        cumulative_true_positives / targets
        if targets
        else np.zeros_like(cumulative_true_positives)
    )
    precision = cumulative_true_positives / np.maximum(
        cumulative_true_positives + cumulative_false_positives,
        np.finfo(np.float64).eps,
    )
    return {"scores": scores, "recall": recall, "precision": precision}


def write_precision_recall_curves(
    output_dir: Path,
    curves: dict[str, dict[str, np.ndarray]],
    average_precision: dict[str, float],
) -> None:
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "precision_recall.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "score", "recall", "precision"])
        for name, curve in curves.items():
            for score, recall, precision in zip(
                curve["scores"],
                curve["recall"],
                curve["precision"],
                strict=True,
            ):
                writer.writerow([name, score, recall, precision])

    figure, axis = plt.subplots(figsize=(8, 7))
    for name, curve in curves.items():
        axis.step(
            curve["recall"],
            curve["precision"],
            where="post",
            label=f"{name} (AP={average_precision[name]:.3f})",
        )
    axis.set(
        xlim=(0.0, 1.0),
        ylim=(0.0, 1.01),
        xlabel="Recall",
        ylabel="Precision",
        title="FlowSIS precision-recall at IoU 0.50",
    )
    axis.grid(alpha=0.25)
    axis.legend(loc="lower left")
    figure.tight_layout()
    figure.savefig(output_dir / "precision_recall.png", dpi=180)
    plt.close(figure)


def _greedy_ap_records(
    scores: torch.Tensor,
    labels: torch.Tensor,
    similarity: torch.Tensor,
    target_labels: torch.Tensor,
    *,
    threshold: float,
) -> list[tuple[float, bool]]:
    records: list[tuple[float, bool]] = []
    used: set[int] = set()
    for query in torch.argsort(scores, descending=True).tolist():
        label = int(labels[query].item())
        candidates = [
            index
            for index in range(target_labels.numel())
            if index not in used and int(target_labels[index].item()) == label
        ]
        match = None
        if candidates:
            values = similarity[query, candidates]
            best = int(torch.argmax(values).item())
            if float(values[best].item()) >= threshold:
                match = candidates[best]
                used.add(match)
        records.append((float(scores[query].item()), match is not None))
    return records


def _instance_diagnostics(
    target_masks: torch.Tensor,
    matched_masks: torch.Tensor,
    matches: torch.Tensor,
    target_labels: torch.Tensor,
    labels: torch.Tensor,
    accepted: torch.Tensor,
    box_similarity: torch.Tensor,
    mask_similarity: torch.Tensor,
) -> Counter[str]:
    target_indices = torch.arange(matches.numel(), device=matches.device)
    same_class = labels[:, None] == target_labels
    accepted_boxes = accepted[:, None] & (box_similarity >= 0.5)
    correct_boxes = accepted_boxes & same_class
    has_box = accepted_boxes.any(dim=0)
    has_correct_box = correct_boxes.any(dim=0)
    localized = correct_boxes[matches, target_indices]
    correctly_classified = accepted[matches] & (labels[matches] == target_labels)
    stats = Counter(
        images=1,
        targets=matches.numel(),
        missing_box_targets=int((~has_box).sum().item()),
        wrong_class_box_targets=int((has_box & ~has_correct_box).sum().item()),
        localized_matches=int(localized.sum().item()),
        visible_target_pixels=int(target_masks.sum().item()),
        recovered_target_pixels=int(
            (matched_masks & target_masks & correctly_classified[:, None, None])
            .sum()
            .item()
        ),
    )
    if matches.numel() > 1:
        # A pixel also labeled as part of this target has ambiguous ownership.
        localized_masks = matched_masks & localized[:, None, None]
        neighbors = target_masks.any(dim=0) & ~target_masks
        stats["localized_mask_pixels"] = int(localized_masks.sum().item())
        stats["neighbor_spill_pixels"] = int((localized_masks & neighbors).sum().item())
    # Count extra accepted masks at IoU >= 0.5 on already recovered instances.
    good_masks = same_class & accepted[:, None] & (mask_similarity >= 0.5)
    recovered = good_masks[matches, target_indices]
    used_queries = torch.zeros_like(accepted)
    used_queries[matches[recovered]] = True
    stats["duplicate_mask_queries"] = int(
        ((good_masks & recovered).any(dim=1) & ~used_queries).sum().item()
    )
    return stats


def _mask_separation_diagnostics(
    predictions: torch.Tensor, targets: torch.Tensor
) -> tuple[float, int]:
    """Return assigned Dice sum and number of masks covering multiple targets."""
    if not predictions.shape[0] or not targets.shape[0]:
        return 0.0, 0
    predicted_pixels = predictions.flatten(1).float()
    target_pixels = targets.flatten(1).float()
    intersection = predicted_pixels @ target_pixels.T
    target_area = target_pixels.sum(dim=1)
    predicted_area = predicted_pixels.sum(dim=1)
    dice = 2 * intersection / (predicted_area[:, None] + target_area).clamp_min(1)
    dice_matrix = dice.cpu().numpy()
    rows, columns = linear_sum_assignment(dice_matrix, maximize=True)
    covered = (intersection >= 0.5 * target_area) & (target_area > 0)
    merged_queries = int((covered.sum(dim=1) >= 2).sum().item())
    return float(dice_matrix[rows, columns].sum()), merged_queries


def _refine_accepted_queries(
    refiner: TemporalRefinementBranch,
    output: SetMaskOutput,
    images: torch.Tensor | list[torch.Tensor],
    scores: torch.Tensor,
    accepted: torch.Tensor,
) -> None:
    for image, rgb in enumerate(images):
        queries = accepted[image].nonzero(as_tuple=True)[0]
        if not queries.numel():
            continue
        frame = rgb.to(device=scores.device, dtype=torch.float32)[None] / 255
        pixel_features = output.pixel_features[image : image + 1].float()
        for indices in queries.split(4):
            size = indices.numel()
            logits, _ = refiner.refine_current(
                frame.expand(size, -1, -1, -1),
                output.mask_logits[image, indices, None].float(),
                current_features=pixel_features.expand(size, -1, -1, -1),
                observation_valid=accepted[image, indices],
                observation_score=(
                    scores[image, indices]
                    if refiner.runtime_observation_scores
                    else output.class_weights[image, indices].amax(dim=-1)
                ).float(),
            )
            output.mask_logits[image, indices] = logits[:, 0].to(
                output.mask_logits.dtype
            )


@torch.inference_mode()
def evaluate_model_with_curves(
    model: Any,
    loader: Any,
    args: argparse.Namespace,
    *,
    current_refiner: TemporalRefinementBranch | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    overlap_threshold = getattr(args, "overlap_iou_threshold", 0.0)
    diagnose_instances = getattr(args, "instance_diagnostics", False)
    by_capture = getattr(args, "by_capture", False)
    measure_latency = getattr(args, "measure_latency", False)
    accepted_ap_only = getattr(args, "accepted_ap_only", False)
    if not 0.0 <= overlap_threshold <= 1.0:
        raise ValueError("--overlap-iou-threshold must be between 0 and 1.")
    threshold = (
        model.detection_threshold
        if args.detection_threshold is None
        else args.detection_threshold
    )
    values: dict[str, list[float]] = defaultdict(list)
    per_class: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    per_count: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    box_records: list[tuple[float, bool]] = []
    mask_records: list[tuple[float, bool]] = []
    strata = ("overlapping", "nonoverlapping", "empty")
    overlap_values: dict[str, dict[str, list[float]]] = {
        stratum: {
            name: []
            for name in (
                "oracle_dice",
                "oracle_iou",
                "matched_dice",
                "matched_iou",
                "boundary_f1",
                "union_dice",
                "union_iou",
            )
        }
        for stratum in strata
    }
    overlap_counts: dict[str, Counter[str]] = {stratum: Counter() for stratum in strata}
    overlap_box_records: dict[str, list[tuple[float, bool]]] = {
        stratum: [] for stratum in strata
    }
    overlap_mask_records: dict[str, list[tuple[float, bool]]] = {
        stratum: [] for stratum in strata
    }
    target_count = prediction_count = true_positive_count = 0
    empty_images = empty_false_positives = image_count = 0
    diagnostics: dict[str, Counter[str]] = defaultdict(Counter)
    separation_dice: dict[str, float] = defaultdict(float)
    separation_by_capture: dict[str, list[tuple[float, int, int]]] = defaultdict(list)
    capture_dice: dict[str, list[float]] = defaultdict(list)
    timings: list[float] = []
    model.eval()
    for batch in loader:
        if measure_latency:
            synchronize(model.device)
            started = time.perf_counter()
        inputs = model.detector.preprocess(batch["images"], device_preprocess=True)
        pixels = cast(torch.Tensor, inputs["pixel_values"]).to(model.device)
        pixel_mask = inputs.get("pixel_mask")
        if isinstance(pixel_mask, torch.Tensor):
            pixel_mask = pixel_mask.to(model.device)
        else:
            pixel_mask = None
        with model.detector_autocast_context():
            detector_output = model.detector.forward_features(
                pixels, pixel_mask=pixel_mask
            )
        if measure_latency:
            synchronize(model.device)
            detector_seconds = time.perf_counter() - started
        object_images = batch["object_image_indices"].to(model.device)
        object_labels = batch["object_labels"].to(model.device)
        object_boxes = batch["object_boxes"].to(model.device)
        target_masks = batch["target_masks"].to(model.device) >= 0.5
        matches = match_object_queries(
            detector_output.query_logits,
            detector_output.query_boxes,
            object_images,
            object_labels,
            object_boxes,
        )
        class_weights = None
        if getattr(args, "oracle_target_text", False) and matches.numel():
            class_weights = model.head.query_text_fusion.predicted_class_weights(
                detector_output.query_logits
            ).clone()
            class_weights[object_images, matches] = F.one_hot(
                object_labels, num_classes=class_weights.shape[-1]
            ).to(class_weights.dtype)
        if measure_latency:
            synchronize(model.device)
            started = time.perf_counter()
        with build_autocast_context(enabled=args.amp, device=model.device):
            output = model.head(detector_output, class_weights=class_weights)
        scores, labels = output.detector.query_logits.sigmoid().max(dim=-1)
        predicted_boxes = center_to_corners(output.detector.query_boxes).clamp(0.0, 1.0)
        accepted = scores >= threshold
        if current_refiner is not None:
            _refine_accepted_queries(
                current_refiner, output, batch["images"], scores, accepted
            )
        if measure_latency:
            synchronize(model.device)
            timings.append(1000 * (detector_seconds + time.perf_counter() - started))
        image_object_counts = torch.bincount(
            object_images, minlength=batch["batch_size"]
        )
        images_to_evaluate = batch["batch_size"]
        if args.max_images is not None:
            images_to_evaluate = min(images_to_evaluate, args.max_images - image_count)
        if images_to_evaluate <= 0:
            break
        image_strata = [
            box_overlap_stratum(object_boxes[object_images == image], overlap_threshold)
            for image in range(images_to_evaluate)
        ]
        prediction_count += int(accepted[:images_to_evaluate].sum().item())
        target_count += int((object_images < images_to_evaluate).sum().item())
        if matches.numel():
            oracle_logits = output.mask_logits[object_images, matches]
            oracle_logits = F.interpolate(
                oracle_logits[:, None],
                size=target_masks.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )[:, 0]
            for target_index in range(matches.numel()):
                image = int(object_images[target_index].item())
                if image >= images_to_evaluate:
                    continue
                overlap_stratum = image_strata[image]
                query = int(matches[target_index].item())
                target = target_masks[target_index]
                oracle_prediction = (
                    oracle_logits[target_index].sigmoid() >= args.mask_threshold
                )
                oracle_dice, oracle_iou = _mask_metrics(oracle_prediction, target)
                query_accepted = bool(accepted[image, query])
                if query_accepted or not accepted_ap_only:
                    values["oracle_dice"].append(oracle_dice)
                    values["oracle_iou"].append(oracle_iou)
                    overlap_values[overlap_stratum]["oracle_dice"].append(oracle_dice)
                    overlap_values[overlap_stratum]["oracle_iou"].append(oracle_iou)
                label = int(object_labels[target_index].item())
                valid = query_accepted and int(labels[image, query]) == label
                dice, iou, boundary = 0.0, 0.0, 0.0
                if valid:
                    dice, iou = oracle_dice, oracle_iou
                    boundary = _boundary_f1(oracle_prediction, target)
                values["matched_dice"].append(dice)
                if by_capture:
                    capture_dice[batch["capture_groups"][image]].append(dice)
                values["matched_iou"].append(iou)
                values["boundary_f1"].append(boundary)
                for name, value in (
                    ("matched_dice", dice),
                    ("matched_iou", iou),
                    ("boundary_f1", boundary),
                ):
                    overlap_values[overlap_stratum][name].append(value)
                per_class[label]["matched_dice"].append(dice)
                per_class[label]["matched_iou"].append(iou)
                count = int(image_object_counts[image].item())
                stratum = "single" if count == 1 else "multi"
                per_count[stratum]["matched_dice"].append(dice)
                per_count[stratum]["matched_iou"].append(iou)
                box_overlap = float(
                    _box_iou(
                        predicted_boxes[image, query : query + 1],
                        object_boxes[target_index : target_index + 1],
                    )[0, 0].item()
                )
                if valid and box_overlap >= 0.5:
                    true_positive_count += 1
                    overlap_counts[overlap_stratum]["true_positives"] += 1
        for image in range(images_to_evaluate):
            overlap_stratum = image_strata[image]
            target_indices = torch.nonzero(
                object_images == image, as_tuple=False
            ).flatten()
            target_labels = object_labels[target_indices]
            target_box_values = object_boxes[target_indices]
            box_similarity = _box_iou(predicted_boxes[image], target_box_values)
            ap_queries = accepted[image] if accepted_ap_only else slice(None)
            image_box_records = _greedy_ap_records(
                scores[image, ap_queries],
                labels[image, ap_queries],
                box_similarity[ap_queries],
                target_labels,
                threshold=0.5,
            )
            box_records.extend(image_box_records)
            overlap_box_records[overlap_stratum].extend(image_box_records)
            if target_indices.numel():
                low_targets = F.interpolate(
                    target_masks[target_indices, None].float(),
                    size=output.mask_logits.shape[-2:],
                    mode="nearest",
                )[:, 0].bool()
            else:
                low_targets = target_masks.new_empty(
                    (0, *output.mask_logits.shape[-2:])
                )
            query_masks = output.mask_logits[image].sigmoid() >= args.mask_threshold
            if target_indices.numel():
                intersection = (
                    (query_masks[:, None] & low_targets[None]).sum(dim=(-2, -1)).float()
                )
                union = (
                    (query_masks[:, None] | low_targets[None]).sum(dim=(-2, -1)).float()
                )
                mask_similarity = intersection / union.clamp_min(1.0)
            else:
                mask_similarity = scores.new_empty((scores.shape[1], 0))
            if diagnose_instances and target_indices.numel():
                stats = _instance_diagnostics(
                    target_masks[target_indices],
                    oracle_logits[target_indices].sigmoid() >= args.mask_threshold,
                    matches[target_indices],
                    target_labels,
                    labels[image],
                    accepted[image],
                    box_similarity,
                    mask_similarity,
                )
                diagnostics["all"].update(stats)
                if target_indices.numel() == 1:
                    diagnostics["single"].update(stats)
                else:
                    accepted_logits = output.mask_logits[image, accepted[image]]
                    targets = target_masks[target_indices]
                    predictions = (
                        F.interpolate(
                            accepted_logits[:, None],
                            size=targets.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        )[:, 0].sigmoid()
                        >= args.mask_threshold
                        if accepted_logits.shape[0]
                        else targets[:0]
                    )
                    dice_sum, merged = _mask_separation_diagnostics(
                        predictions, targets
                    )
                    stats["merged_queries"] = merged
                    stats["merged_images"] = int(merged > 0)
                    cohorts = ["multi", f"{overlap_stratum}_multi"]
                    if target_labels.unique().numel() < target_labels.numel():
                        cohorts.append("same_class_multi")
                    for cohort in cohorts:
                        diagnostics[cohort].update(stats)
                        separation_dice[cohort] += dice_sum
                    if by_capture:
                        separation_by_capture[batch["capture_groups"][image]].append(
                            (dice_sum, targets.shape[0], int(merged > 0))
                        )
            image_mask_records = _greedy_ap_records(
                scores[image, ap_queries],
                labels[image, ap_queries],
                mask_similarity[ap_queries],
                target_labels,
                threshold=0.5,
            )
            mask_records.extend(image_mask_records)
            overlap_mask_records[overlap_stratum].extend(image_mask_records)
            accepted_queries = torch.nonzero(accepted[image], as_tuple=False).flatten()
            target_union = (
                target_masks[target_indices].any(dim=0)
                if target_indices.numel()
                else target_masks.new_zeros(target_masks.shape[-2:])
            )
            if accepted_queries.numel():
                union_logits = output.mask_logits[image, accepted_queries].amax(dim=0)
                union_prediction = (
                    F.interpolate(
                        union_logits[None, None],
                        size=target_union.shape,
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0].sigmoid()
                    >= args.mask_threshold
                )
            else:
                union_prediction = torch.zeros_like(target_union)
            union_dice, union_iou = _mask_metrics(union_prediction, target_union)
            values["union_dice"].append(union_dice)
            values["union_iou"].append(union_iou)
            overlap_values[overlap_stratum]["union_dice"].append(union_dice)
            overlap_values[overlap_stratum]["union_iou"].append(union_iou)
            overlap_counts[overlap_stratum].update(
                images=1,
                targets=target_indices.numel(),
                predictions=accepted_queries.numel(),
            )
            object_count = target_indices.numel()
            stratum = (
                "empty"
                if object_count == 0
                else "single" if object_count == 1 else "multi"
            )
            per_count[stratum]["union_dice"].append(union_dice)
            per_count[stratum]["union_iou"].append(union_iou)
            if not target_indices.numel():
                empty_images += 1
                empty_false_positives += accepted_queries.numel()
            image_count += 1
            if args.max_images is not None and image_count >= args.max_images:
                break
        if args.max_images is not None and image_count >= args.max_images:
            break
    summary = {
        name: sum(metric) / max(len(metric), 1) for name, metric in values.items()
    }
    summary.update(
        {
            "box_ap50": _average_precision(box_records, target_count),
            "mask_ap50": _average_precision(mask_records, target_count),
            "precision": true_positive_count / max(prediction_count, 1),
            "recall": true_positive_count / max(target_count, 1),
            "false_positives_per_empty_image": empty_false_positives
            / max(empty_images, 1),
            "images": image_count,
            "targets": target_count,
            "predictions": prediction_count,
            "overlap_iou_threshold": overlap_threshold,
            "overlap_strata": {
                stratum: {
                    **{
                        name: sum(metric) / len(metric) if metric else None
                        for name, metric in overlap_values[stratum].items()
                    },
                    **{
                        name: overlap_counts[stratum][name]
                        for name in (
                            "images",
                            "targets",
                            "predictions",
                            "true_positives",
                        )
                    },
                    "box_ap50": (
                        _average_precision(
                            overlap_box_records[stratum],
                            overlap_counts[stratum]["targets"],
                        )
                        if overlap_counts[stratum]["targets"]
                        else None
                    ),
                    "mask_ap50": (
                        _average_precision(
                            overlap_mask_records[stratum],
                            overlap_counts[stratum]["targets"],
                        )
                        if overlap_counts[stratum]["targets"]
                        else None
                    ),
                    "precision": (
                        overlap_counts[stratum]["true_positives"]
                        / max(overlap_counts[stratum]["predictions"], 1)
                        if overlap_counts[stratum]["images"]
                        else None
                    ),
                    "recall": (
                        overlap_counts[stratum]["true_positives"]
                        / overlap_counts[stratum]["targets"]
                        if overlap_counts[stratum]["targets"]
                        else None
                    ),
                }
                for stratum in strata
            },
            "per_class": {
                model.label_names[label]: {
                    name: sum(metric) / max(len(metric), 1)
                    for name, metric in metrics.items()
                }
                for label, metrics in per_class.items()
            },
            "object_count_strata": {
                stratum: {
                    name: sum(metric) / max(len(metric), 1)
                    for name, metric in metrics.items()
                }
                for stratum, metrics in per_count.items()
            },
        }
    )
    if diagnose_instances:
        summary["instance_diagnostics"] = {}
        for cohort, stats in diagnostics.items():
            summary["instance_diagnostics"][cohort] = {
                **stats,
                "visible_pixel_recall": (
                    stats["recovered_target_pixels"] / stats["visible_target_pixels"]
                    if stats["visible_target_pixels"]
                    else None
                ),
                "neighbor_spill_fraction": (
                    stats["neighbor_spill_pixels"] / stats["localized_mask_pixels"]
                    if stats["localized_mask_pixels"]
                    else None
                ),
            }
            if cohort in separation_dice:
                summary["instance_diagnostics"][cohort][
                    "class_independent_matched_dice"
                ] = (separation_dice[cohort] / stats["targets"])
        if by_capture:
            summary["multi_tool_by_capture"] = {
                group: {
                    "images": len(rows),
                    "targets": sum(row[1] for row in rows),
                    "class_independent_matched_dice": (
                        sum(row[0] for row in rows) / sum(row[1] for row in rows)
                    ),
                    "merged_images": sum(row[2] for row in rows),
                }
                for group, rows in separation_by_capture.items()
            }
    if by_capture:
        summary["by_capture"] = {
            group: {"targets": len(dice), "matched_dice": statistics.mean(dice)}
            for group, dice in capture_dice.items()
        }
    if timings:
        summary["inference_median_ms_per_batch"] = statistics.median(
            timings[10:] or timings
        )
    curves = {
        "box AP50": _precision_recall_curve(box_records, target_count),
        "mask AP50": _precision_recall_curve(mask_records, target_count),
    }
    for stratum in strata:
        targets = overlap_counts[stratum]["targets"]
        if targets:
            curves[f"box AP50 ({stratum})"] = _precision_recall_curve(
                overlap_box_records[stratum], targets
            )
            curves[f"mask AP50 ({stratum})"] = _precision_recall_curve(
                overlap_mask_records[stratum], targets
            )
    return summary, curves


def evaluate_model(model: Any, loader: Any, args: argparse.Namespace) -> dict[str, Any]:
    summary, _ = evaluate_model_with_curves(model, loader, args)
    return summary


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device) if args.device else get_device()
    model = load_base(
        args.model_path,
        device=device,
        use_amp=args.amp,
        detector_amp=args.detector_amp,
    )
    dataset = dataset_from_args(args)
    ensure_split_exists(dataset, args.split, role="evaluation")
    split = cast(Dataset, dataset[args.split])
    current_refiner = None
    if args.current_frame_refiner:
        current_refiner = load_temporal_checkpoint(
            args.current_frame_refiner, device=device
        )
        if not current_refiner.current_frame_only:
            raise ValueError("The reference checkpoint must be current-frame-only.")
        if current_refiner.feature_channels != model.head.mask_dim:
            raise ValueError(
                "The reference refiner and mask head feature dimensions differ."
            )
    if args.by_capture and model.label_names != load_label_names(split):
        raise ValueError(
            "Evaluation dataset class order differs from the base checkpoint."
        )
    if args.max_images is not None:
        split = split.select(range(min(args.max_images, len(split))))
    data_args = argparse.Namespace(
        image_size=model.detector.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
    )
    evaluation_dataset = build_dataset(split, data_args, training=False)
    loader = build_dataloader(evaluation_dataset, data_args, training=False)
    summary, curves = evaluate_model_with_curves(
        model, loader, args, current_refiner=current_refiner
    )
    if args.by_capture:
        summary["evaluation"] = {
            "model_path": str(args.model_path),
            "current_frame_refiner": (
                str(args.current_frame_refiner) if args.current_frame_refiner else None
            ),
            "dataset_path": args.dataset_path,
            "dataset_fingerprint": split._fingerprint,
            "split": args.split,
            "accepted_ap_only": args.accepted_ap_only,
            "detection_threshold": (
                args.detection_threshold
                if args.detection_threshold is not None
                else model.detection_threshold
            ),
            "mask_threshold": args.mask_threshold,
            "batch_size": args.batch_size,
            "head_parameters": sum(
                parameter.numel() for parameter in model.head.parameters()
            ),
        }
    text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    print(text, end="")
    atomic_write_text(args.output_path, text)
    if args.pr_output_dir is not None:
        average_precision = {
            "box AP50": summary["box_ap50"],
            "mask AP50": summary["mask_ap50"],
        }
        for stratum, metrics in summary["overlap_strata"].items():
            if metrics["targets"]:
                average_precision[f"box AP50 ({stratum})"] = metrics["box_ap50"]
                average_precision[f"mask AP50 ({stratum})"] = metrics["mask_ap50"]
        write_precision_recall_curves(
            args.pr_output_dir,
            curves,
            average_precision,
        )


if __name__ == "__main__":
    main()
