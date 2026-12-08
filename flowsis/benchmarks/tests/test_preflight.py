"""Overnight preflight invariants, checked with Codex assistance."""

import json

import pytest

from experiments.benchmark_preflight import (
    prepare_subset,
    score,
    select_images,
    write_config,
    write_yolo_learning_config,
    score_latest,
)
from flowsis.benchmarks.data import BenchmarkDataset
from flowsis.benchmarks.runner import load_config
from flowsis.benchmarks.storage import write_json


def test_preflight_subset_preserves_split_membership_and_pixels(
    tmp_path, bitmap_prepared
):
    destination = tmp_path / "small"
    prepare_subset(bitmap_prepared.root, destination)
    subset = BenchmarkDataset(destination)
    assert "test" not in subset.manifest["splits"]
    for name in ("train", "validation"):
        assert subset.split(name) == bitmap_prepared.split(name)
    assert subset.manifest["parent_dataset_id"] == bitmap_prepared.dataset_id
    train = {s["id"] for s in subset.manifest["samples"] if s["split"] == "train"}
    validation = {
        s["id"] for s in subset.manifest["samples"] if s["split"] == "validation"
    }
    assert not train & validation


def test_preflight_selection_covers_classes_and_sources():
    split = {
        "images": [{"id": i} for i in range(100)],
        "annotations": [{"image_id": i, "category_id": i % 11} for i in range(100)],
    }
    samples = [
        {"id": i, "video_id": "recording" if i >= 50 else None} for i in range(100)
    ]
    selected = select_images(split, samples, 16)
    assert len(selected) == 16
    assert {i % 11 for i in selected} == set(range(11))
    assert any(i < 50 for i in selected) and any(i >= 50 for i in selected)
    assert selected == select_images(split, samples, 16)


def test_colocation_subset_includes_large_and_multi_instance_images():
    split = {
        "images": [
            {"id": i, "width": 10 if i != 99 else 1000, "height": 10}
            for i in range(100)
        ],
        "annotations": [{"image_id": i, "category_id": i % 11} for i in range(100)]
        + [{"image_id": 80, "category_id": 0}] * 10,
    }
    samples = [
        {"id": i, "video_id": "recording" if i >= 50 else None} for i in range(100)
    ]
    selected = select_images(split, samples, 32, stress=True)
    assert len(selected) == 32
    assert {80, 99} <= selected
    assert {i % 11 for i in selected} == set(range(11))


@pytest.mark.parametrize("backend", ["yolo", "dfine-seg"])
@pytest.mark.parametrize("small", [False, True])
def test_preflight_configs_load_with_bounded_training(tmp_path, backend, small):
    path = write_config(
        tmp_path / "dataset", tmp_path / "run", backend, tmp_path / "weights.pt", small
    )
    config = load_config(path)
    assert config["training"]["max_minutes"] <= 60
    assert config["training"]["num_workers"] == 0
    assert config["training"]["output_dir"] == str(tmp_path / "run/training")
    if small and backend == "yolo":
        assert config["training"]["native"]["fliplr"] == 0
    if small and backend == "dfine-seg":
        assert not any(config["training"]["native"]["train"]["augs"].values())


def test_preflight_learning_score_uses_selected_checkpoint_without_test(
    tmp_path, prepared, monkeypatch
):
    from test_benchmarks import benchmark_config
    from flowsis.benchmarks import adapters
    from flowsis.benchmarks.contracts import Prediction
    from flowsis.benchmarks.runner import checkpoint_identity

    config = benchmark_config(tmp_path, prepared)
    config["training"] = {"output_dir": str(tmp_path / "training")}
    write_json(
        tmp_path / "training/result.json",
        {
            "checkpoint": config["model"]["checkpoint"],
            "dataset_id": prepared.dataset_id,
            "checkpoint_identity": checkpoint_identity(config["model"]),
        },
    )
    config_path = tmp_path / "train.json"
    write_json(config_path, config)

    class EmptyAdapter:
        label_names = prepared.label_names

        def predict(self, images):
            return [Prediction.empty(image.height, image.width) for image in images]

    monkeypatch.setattr(adapters, "load_adapter", lambda *args: EmptyAdapter())
    score(config_path, learning_check=True)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["training_mask_ap"] == summary["validation_mask_ap"] == 0
    assert not (tmp_path / "run/metrics-test.json").exists()


@pytest.mark.parametrize("learning_rate", [1e-4, 3e-4])
def test_corrected_yolo_learning_config_updates_each_image(tmp_path, learning_rate):
    path = write_yolo_learning_config(
        tmp_path / "dataset", tmp_path / "run", tmp_path / "weights.pt", learning_rate
    )
    config = load_config(path)
    training = config["training"]
    assert training["batch_size"] == training["native"]["nbs"] == 1
    assert training["learning_rate"] == learning_rate
    assert training["native"]["optimizer"] == "AdamW"
    assert training["native"]["warmup_epochs"] == 0
    assert training["native"]["lrf"] == 1
    assert training["native"]["fliplr"] == 0
    assert training["max_minutes"] == 90


def test_latest_diagnostic_scores_final_checkpoint_and_writes_overlays(
    tmp_path, prepared, monkeypatch
):
    import torch
    from test_benchmarks import benchmark_config
    from flowsis.benchmarks import adapters
    from flowsis.benchmarks.contracts import Prediction

    config = benchmark_config(tmp_path, prepared)
    training_dir = tmp_path / "training"
    training_dir.mkdir()
    checkpoint = training_dir / "latest.pt"
    torch.save({"epoch": 2, "updates": 48}, checkpoint)
    config["training"] = {"output_dir": str(training_dir)}
    config_path = tmp_path / "train.json"
    write_json(config_path, config)
    checkpoints = []

    class EmptyAdapter:
        label_names = prepared.label_names

        def predict(self, images):
            return [Prediction.empty(image.height, image.width) for image in images]

    def load_adapter(model, *args):
        checkpoints.append(model["checkpoint"])
        return EmptyAdapter()

    monkeypatch.setattr(adapters, "load_adapter", load_adapter)
    score_latest(config_path)
    summary = json.loads((tmp_path / "latest-summary.json").read_text())
    assert summary["epoch"] == 3
    assert summary["optimizer_updates"] == 48
    assert summary["training_mask_ap"] == summary["validation_mask_ap"] == 0
    assert checkpoints and set(checkpoints) == {str(checkpoint)}
    assert len(list((tmp_path / "overlays/train").glob("*.jpg"))) == 2
    assert not (tmp_path / "latest-diagnostic/metrics-test.json").exists()
