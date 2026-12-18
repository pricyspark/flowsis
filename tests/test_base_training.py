from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from flowsis.cli.train.train_base import (
    collate_examples,
    resolve_warmup_steps,
    training_epoch_summary,
)
from flowsis.cli.train.train_detector import collate_examples as collate_detections
from flowsis.data.augment.rotate import rotation_augment
from flowsis.data.classes import CallablePipeline, PreparedDataset
from flowsis.matching import segmentation_objective


def example(objects: list[dict[str, object]]) -> dict[str, object]:
    return {
        "image": Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)),
        "image_id": 1,
        "height": 16,
        "width": 16,
        "objects": objects,
    }


def object_record(category: int, x: int) -> dict[str, object]:
    mask = np.zeros((16, 16), dtype=bool)
    mask[4:12, x : x + 4] = True
    return {
        "category": category,
        "bbox": [float(x), 4.0, 4.0, 8.0],
        "area": 32.0,
        "mask": mask,
    }


def test_collate_supports_multiple_instances_and_empty_images() -> None:
    batch = collate_examples(
        [example([object_record(0, 2), object_record(0, 10)]), example([])],
        image_size=16,
    )
    assert batch["batch_size"] == 2
    assert batch["target_masks"].shape == (2, 16, 16)
    assert batch["object_image_indices"].tolist() == [0, 0]
    assert batch["annotations"][1]["annotations"] == []


def _random_marker(example, *, rng, **kwargs):
    return {"marker": int(rng.integers(0, 2**31))}


@pytest.mark.parametrize("worker_seed", [None, 1234])
def test_seeded_augmentation_stream_repeats_across_runs_not_epochs(
    worker_seed: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = None if worker_seed is None else SimpleNamespace(seed=worker_seed)
    monkeypatch.setattr("flowsis.data.classes.get_worker_info", lambda: worker)

    def draws() -> list[int]:
        dataset = PreparedDataset(
            [{} for _ in range(4)],
            augment=CallablePipeline([_random_marker]),
            augmentation_seed=42,
        )
        return [dataset[index]["marker"] for _ in range(2) for index in range(4)]

    first = draws()
    assert first == draws()
    assert first[:4] != first[4:]


def test_all_empty_batch_has_canonical_empty_tensors() -> None:
    batch = collate_examples([example([]), example([])], image_size=16)
    assert batch["target_masks"].shape == (0, 16, 16)
    assert batch["object_boxes"].shape == (0, 4)
    assert batch["object_labels"].shape == (0,)


def test_collate_hashes_stable_string_image_ids_for_detector_targets() -> None:
    sample = example([object_record(0, 2)])
    sample["image_id"] = "image-241ea1b4d217d125"

    base_batch = collate_examples([sample], image_size=16)
    detector_batch = collate_detections([sample])

    assert isinstance(base_batch["annotations"][0]["image_id"], int)
    assert (
        detector_batch["annotations"][0]["image_id"]
        == base_batch["annotations"][0]["image_id"]
    )


def test_rotation_augmentation_preserves_empty_negative() -> None:
    result = rotation_augment(
        {
            "image": Image.fromarray(np.zeros((12, 16, 3), dtype=np.uint8)),
            "height": 12,
            "width": 16,
            "objects": [],
            "modified": False,
        },
        seed=4,
    )

    assert result["objects"] == []
    assert result["image"].size == (result["width"], result["height"])
    assert result["modified"]


def test_object_then_image_loss_reduction_balances_crowding() -> None:
    logits = torch.zeros(3, 2, 2, requires_grad=True)
    targets = torch.stack((torch.zeros(2, 2), torch.ones(2, 2), torch.ones(2, 2)))
    result = segmentation_objective(
        logits,
        targets,
        torch.tensor([0, 1, 1]),
        batch_size=2,
        bce_weight=1.0,
        dice_weight=0.0,
    )
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    torch.testing.assert_close(result["loss"], expected)


def test_segmentation_loss_ignores_marked_pixels() -> None:
    logits = torch.tensor([[[20.0, -20.0]]], requires_grad=True)
    targets = torch.zeros_like(logits)
    result = segmentation_objective(
        logits,
        targets,
        torch.tensor([0]),
        batch_size=1,
        valid_pixels=torch.tensor([[[False, True]]]),
        bce_weight=1.0,
        dice_weight=0.0,
    )

    assert float(result["loss"].detach()) < 1e-6


def test_neighbor_repulsion_penalizes_only_exclusive_visible_neighbors() -> None:
    targets = torch.tensor(
        [[[1.0, 1.0, 0.0, 0.0]], [[0.0, 1.0, 1.0, 0.0]], [[0.0, 0.0, 0.0, 1.0]]]
    )
    logits = torch.zeros_like(targets, requires_grad=True)
    images = torch.tensor([0, 0, 1])
    valid = torch.ones_like(targets)
    valid[1, 0, 0] = 0
    result = segmentation_objective(
        logits,
        targets,
        images,
        batch_size=2,
        valid_pixels=valid,
        bce_weight=0,
        dice_weight=0,
        neighbor_repulsion_weight=1,
    )
    result["loss"].backward()
    expected = torch.zeros_like(logits)
    expected[0, 0, 2] = 0.125
    torch.testing.assert_close(logits.grad, expected)
    torch.testing.assert_close(
        result["neighbor_repulsion"], torch.log(torch.tensor(2.0)) / 4
    )


def test_neighbor_repulsion_normalizes_large_fp16_masks_in_float32() -> None:
    targets = torch.zeros(2, 512, 512)
    targets[0, :, :256] = 1
    targets[1, :, 256:] = 1
    logits = torch.zeros_like(targets, dtype=torch.float16)
    result = segmentation_objective(
        logits, targets, torch.tensor([0, 0]), batch_size=1, neighbor_repulsion_weight=1
    )
    torch.testing.assert_close(
        result["neighbor_repulsion"], torch.log(torch.tensor(2.0))
    )


def test_warmup_ratio_scales_with_experiment_length() -> None:
    assert (
        resolve_warmup_steps(
            warmup_steps=0,
            warmup_ratio=0.05,
            total_steps=101,
        )
        == 5
    )


def test_warmup_ratio_and_steps_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="either"):
        resolve_warmup_steps(
            warmup_steps=10,
            warmup_ratio=0.05,
            total_steps=100,
        )


def test_training_epoch_summary_reports_throughput_and_stability() -> None:
    summary = training_epoch_summary(
        loss_sum=6.0,
        loss_square_sum=14.0,
        batches=3,
        images=12,
        seconds=2.0,
        grad_norm_sum=9.0,
        max_grad_norm=5.0,
        skipped_optimizer_steps=1,
        peak_memory_mb=1024.0,
    )

    assert summary == {
        "train_loss": 2.0,
        "train_loss_std": pytest.approx((2.0 / 3.0) ** 0.5),
        "train_batches": 3,
        "train_images": 12,
        "train_images_per_second": 6.0,
        "train_batches_per_second": 1.5,
        "mean_grad_norm": 3.0,
        "max_grad_norm": 5.0,
        "skipped_optimizer_steps": 1,
        "peak_memory_mb": 1024.0,
    }
