from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from flowsis.benchmarks.contracts import Prediction
from flowsis.benchmarks.data import (
    BenchmarkDataset,
    decode_mask,
    export_yolo,
    prepare_dataset,
)
from flowsis.benchmarks.metrics import (
    bootstrap_union,
    calibrate_threshold,
    coco_metrics,
    operating_metrics,
)
from flowsis.benchmarks.runner import calibrate, evaluate, load_config, predict
from flowsis.benchmarks.storage import BoundedLog


def perfect_records(truth: dict) -> list[dict]:
    return [
        {
            key: value
            for key, value in annotation.items()
            if key in ("image_id", "category_id", "bbox", "segmentation")
        }
        | {"score": 0.9}
        for annotation in truth["annotations"]
    ]


def test_snapshot_preserves_splits_empty_images_and_full_geometry(prepared):
    assert prepared.label_names == ("tool", "other")
    for name in ("train", "validation", "test"):
        split = prepared.split(name)
        assert len(split["images"]) == 2
        assert len(split["annotations"]) == 1
        assert prepared.image(split["images"][0]).size == (24, 12)
        assert decode_mask(split["annotations"][0]["segmentation"]).shape == (12, 24)
    path = prepared.root / "images/00000001.png"
    Image.new("RGB", (24, 12), "white").save(path)
    with pytest.raises(ValueError, match="changed"):
        BenchmarkDataset(prepared.root)


@pytest.mark.parametrize("problem", [None, "duplicate_image", "capture_crosses_splits"])
@pytest.mark.parametrize("split_by", ["sample", "session"])
def test_capture_sample_ids_are_groups_not_frame_identities(
    tmp_path, source_dataset, problem, split_by
):
    """Repeated capture IDs are valid within one split; added with Codex assistance."""
    from datasets import DatasetDict, load_from_disk

    source = source_dataset(tmp_path / "source")
    grouped = DatasetDict()
    for name, split in load_from_disk(source).items():
        capture = "shared" if problem == "capture_crosses_splits" else name
        split = split.remove_columns("sample_id").add_column(
            "sample_id", [capture] * len(split)
        )
        if problem == "duplicate_image":
            split = split.remove_columns("image_id").add_column(
                "image_id", [name] * len(split)
            )
        grouped[name] = split
    grouped.save_to_disk(tmp_path / "grouped")
    if problem:
        match = (
            "duplicate image identity"
            if problem == "duplicate_image"
            else "sample_id.*crosses"
        )
        with pytest.raises(ValueError, match=match):
            prepare_dataset(
                tmp_path / "grouped", tmp_path / "prepared", "v1", split_by=split_by
            )
        assert not (tmp_path / "prepared").exists()
    else:
        prepare_dataset(
            tmp_path / "grouped", tmp_path / "prepared", "v1", split_by=split_by
        )
        samples = BenchmarkDataset(tmp_path / "prepared").manifest["samples"]
        assert len({sample["image_id"] for sample in samples}) == 6
        assert [sample["sample_id"] for sample in samples] == [
            "train",
            "train",
            "validation",
            "validation",
            "test",
            "test",
        ]


@pytest.mark.parametrize("cross_split", [False, True])
@pytest.mark.parametrize("split_by", ["sample", "session"])
def test_saved_snippets_preserve_recording_identity(
    tmp_path, source_dataset, cross_split, split_by
):
    """Exercise the multi-run export contract, with Codex assistance."""
    from datasets import DatasetDict, load_from_disk

    source = source_dataset(tmp_path / "source")
    loaded = load_from_disk(source)
    snippets = DatasetDict()
    for name, split in loaded.items():
        split = split.add_column("video_id", ["recording" if cross_split else name] * 2)
        split = split.add_column("video_path", [""] * 2)
        split = split.add_column("sequence_id", [f"{name}:run-0", f"{name}:run-9"])
        split = split.add_column("frame_index", [0, 9])
        split = split.add_column("timestamp_seconds", [0.0, 0.3])
        split = split.remove_columns("sample_id").add_column("sample_id", [""] * 2)
        snippets[name] = split
    snippets.save_to_disk(tmp_path / "snippets")
    if cross_split:
        with pytest.raises(ValueError, match="video_id.*crosses"):
            prepare_dataset(
                tmp_path / "snippets",
                tmp_path / "snapshot",
                "runs-v1",
                split_by=split_by,
            )
        return
    prepare_dataset(
        tmp_path / "snippets", tmp_path / "snapshot", "runs-v1", split_by=split_by
    )
    prepared = BenchmarkDataset(tmp_path / "snapshot")
    train = [
        sample for sample in prepared.manifest["samples"] if sample["split"] == "train"
    ]
    assert [sample["video_id"] for sample in train] == ["train", "train"]
    assert [sample["sequence_id"] for sample in train] == ["train:run-0", "train:run-9"]
    assert [sample["frame_index"] for sample in train] == [0, 9]
    assert [sample["timestamp_seconds"] for sample in train] == [0.0, 0.3]
    assert len(prepared.split("train")["images"]) == 2
    assert len(prepared.split("train")["annotations"]) == 1


@pytest.mark.parametrize(
    "option,match", [("leak", "crosses"), ("ignored", "ignored pixels")]
)
def test_prepare_rejects_leakage_and_ignored_regions(
    tmp_path, option, match, source_dataset
):
    source = source_dataset(tmp_path / "source", **{option: True})
    with pytest.raises(ValueError, match=match):
        prepare_dataset(source, tmp_path / "prepared", "v1")
    assert not (tmp_path / "prepared").exists()


def test_sample_split_allows_shared_sessions_but_keeps_capture_groups(
    tmp_path, source_dataset
):
    """Sample holdouts may share sessions; regression added with Codex assistance."""
    source = source_dataset(tmp_path / "source", leak=True)
    prepare_dataset(source, tmp_path / "prepared", "sample-v1", split_by="sample")
    prepared = BenchmarkDataset(tmp_path / "prepared")
    assert prepared.manifest["split_grouping"] == "sample"
    assert {row["capture_session_id"] for row in prepared.manifest["samples"]} == {
        "leak"
    }


@pytest.mark.parametrize(
    "problem,match",
    [
        (None, None),
        ("sequence", "needs a recording identity"),
        ("recording", "needs a recording identity"),
        ("frame_index", "needs a recording identity"),
        ("shared_sequence", "sequence_id.*crosses"),
        ("overlap", "Duplicate video frame"),
        ("still_capture", "sample_id.*crosses"),
        ("pixels", "Identical image pixels"),
    ],
)
def test_section_import_preserves_assignments_and_checks_boundaries(
    tmp_path, source_dataset, problem, match
):
    """Explicit section import safeguards, added with Codex assistance."""
    from datasets import DatasetDict, load_from_disk

    source = source_dataset(tmp_path / "source", leak=True)
    loaded = load_from_disk(source)
    sections = DatasetDict()
    for index, (name, split) in enumerate(loaded.items()):
        split = split.remove_columns("sample_id").add_column(
            "sample_id",
            ["shared-video", "shared-still" if problem == "still_capture" else name],
        )
        split = split.add_column(
            "video_id", ["" if problem == "recording" else "recording", ""]
        )
        sequence = "shared" if problem == "shared_sequence" else f"recording:{name}"
        split = split.add_column(
            "sequence_id", ["" if problem == "sequence" else sequence, ""]
        )
        frame = (
            -1
            if problem == "frame_index"
            else (0 if problem == "overlap" else index * 100)
        )
        split = split.add_column("frame_index", [frame, -1])
        sections[name] = split
    if problem == "pixels":
        path = tmp_path / "source"
        (path / "validation-0.png").write_bytes((path / "train-0.png").read_bytes())
    sections.save_to_disk(tmp_path / "sections")
    destination = tmp_path / "snapshot"
    if match:
        with pytest.raises(ValueError, match=match):
            prepare_dataset(
                tmp_path / "sections", destination, "sections-v1", split_by="section"
            )
        assert not destination.exists()
        return
    prepare_dataset(
        tmp_path / "sections", destination, "sections-v1", split_by="section"
    )
    prepared = BenchmarkDataset(destination)
    assert prepared.manifest["split_grouping"] == "section"
    assert prepared.manifest["evaluation_scope"] == "within_recording_sections"
    for name in loaded:
        samples = [s for s in prepared.manifest["samples"] if s["split"] == name]
        assert [s["image_id"] for s in samples] == loaded[name]["image_id"]
        assert len(prepared.split(name)["images"]) == len(loaded[name])
        assert samples[0]["video_id"] == "recording"
        assert samples[0]["sequence_id"] == f"recording:{name}"
    # Merely having sequence metadata must not weaken the default policy.
    with pytest.raises(ValueError, match="crosses"):
        prepare_dataset(tmp_path / "sections", tmp_path / "strict", "strict-v1")


def test_mask_holes_survive_evaluation_but_polygon_loss_is_explicit(
    tmp_path, source_dataset
):
    source = source_dataset(tmp_path / "source", holes=True)
    prepare_dataset(source, tmp_path / "prepared", "v1")
    dataset = BenchmarkDataset(tmp_path / "prepared")
    mask = decode_mask(dataset.split("train")["annotations"][0]["segmentation"])
    assert not mask[5, 10]
    with pytest.raises(ValueError, match="YOLO polygon changes"):
        export_yolo(dataset, tmp_path / "yolo", "train", "validation")
    assert not (tmp_path / "yolo").exists()
    export_yolo(dataset, tmp_path / "yolo", "train", "validation", 1.0)
    assert not (tmp_path / "yolo/images/test").exists()
    report = json.loads((tmp_path / "yolo/conversion.json").read_text())
    assert report["instances"][0]["pixel_error"] > 0


def test_official_coco_metrics_perfect_empty_and_wrong_class(prepared):
    truth = prepared.split("test")
    predictions = perfect_records(truth)
    metrics = coco_metrics(truth, predictions)
    assert metrics["mask"]["ap"] == pytest.approx(1)
    assert metrics["box"]["ap"] == pytest.approx(1)
    assert metrics["mask"]["per_class"]["other"]["ap"] is None
    assert coco_metrics(truth, [])["mask"]["ap"] == 0
    predictions[0]["category_id"] = 1
    assert coco_metrics(truth, predictions)["mask"]["ap"] == 0


def test_operating_metrics_penalize_empty_image_false_positives(prepared):
    truth = prepared.split("validation")
    records = perfect_records(truth)
    false_positive = {**records[0], "image_id": truth["images"][1]["id"], "score": 0.2}
    metrics = operating_metrics(truth, [*records, false_positive], 0.1)
    assert metrics["union_dice"] == 0.5
    assert metrics["false_positives_per_empty_image"] == 1
    assert metrics["mask_precision50"] == 0.5
    calibration = calibrate_threshold(truth, [*records, false_positive], 0.001)
    assert 0.2 < calibration["threshold"] <= 0.9
    assert (
        operating_metrics(truth, [*records, false_positive], calibration["threshold"])[
            "mask_f1_50"
        ]
        == 1
    )


def test_contract_rejects_geometry_labels_and_nonfinite_scores():
    prediction = Prediction(
        np.zeros((1, 4), np.float32),
        np.array([0]),
        np.array([0.8], np.float32),
        np.ones((1, 12, 24), np.bool_),
    )
    prediction.validate((12, 24), 1)
    with pytest.raises(ValueError, match="shapes"):
        prediction.validate((24, 12), 1)
    with pytest.raises(ValueError, match="vocabulary"):
        Prediction(
            prediction.boxes, np.array([1]), prediction.scores, prediction.masks
        ).validate((12, 24), 1)
    with pytest.raises(ValueError, match="non-finite"):
        Prediction(
            prediction.boxes, prediction.labels, np.array([np.nan]), prediction.masks
        ).validate((12, 24), 1)


def benchmark_config(tmp_path: Path, prepared: BenchmarkDataset) -> dict:
    weights = tmp_path / "checkpoint.pt"
    weights.write_bytes(b"test checkpoint")
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "dataset": str(prepared.root),
                "run_dir": "run",
                "model": {
                    "backend": "flowsis",
                    "checkpoint": str(weights),
                    "device": "cpu",
                },
                "evaluation": {"bootstrap_repetitions": 20},
            }
        )
    )
    return load_config(path)


def test_prediction_resume_calibration_and_offline_evaluation(
    tmp_path, prepared, monkeypatch
):
    from flowsis.benchmarks import adapters

    config = benchmark_config(tmp_path, prepared)
    calls = []

    class FakeSegmenter:
        label_names = prepared.label_names

        def predict(self, images):
            calls.extend(images)
            result = []
            for image in images:
                mask = np.zeros((1, image.height, image.width), np.bool_)
                mask[:, 2:10, 4:20] = True
                if image.getpixel((0, 0))[1] != 0:
                    result.append(Prediction.empty(image.height, image.width))
                else:
                    result.append(
                        Prediction(
                            np.array([[4, 2, 20, 10]], np.float32),
                            np.array([0]),
                            np.array([0.9], np.float32),
                            mask,
                        )
                    )
            return result

    monkeypatch.setattr(adapters, "load_adapter", lambda *args: FakeSegmenter())
    output = predict(config, "validation")
    assert len(calls) == 2
    predict(config, "validation", resume=True)
    assert len(calls) == 2
    (output / "00000004.json.gz").unlink()
    predict(config, "validation", resume=True)
    assert len(calls) == 3
    assert calibrate(config)["split"] == "validation"
    predict(config, "test")
    monkeypatch.setattr(
        adapters,
        "load_adapter",
        lambda *args: pytest.fail("Offline evaluation must not load models."),
    )
    result = evaluate(config, "test")
    assert result["coco"]["mask"]["ap"] == pytest.approx(1)
    assert result["operating"]["union_dice"] == 1
    from flowsis.benchmarks.reporting import compare

    comparison = compare(
        [Path(config["run_dir"])], "test", tmp_path / "comparison.json"
    )
    assert comparison["summary"][0]["metrics"]["mask_ap"]["mean"] == pytest.approx(1)
    Path(config["model"]["checkpoint"]).write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError, match="identity changed"):
        predict(config, "test", resume=True)


def test_threshold_artifact_cannot_come_from_test(tmp_path, prepared, monkeypatch):
    from flowsis.benchmarks import adapters

    config = benchmark_config(tmp_path, prepared)

    class EmptySegmenter:
        def predict(self, images):
            return [Prediction.empty(image.height, image.width) for image in images]

    monkeypatch.setattr(adapters, "load_adapter", lambda *args: EmptySegmenter())
    predict(config, "validation")
    calibrate(config)
    path = Path(config["run_dir"]) / "threshold.json"
    threshold = json.loads(path.read_text())
    threshold["split"] = "test"
    path.write_text(json.dumps(threshold))
    with pytest.raises(ValueError, match="validation split"):
        evaluate(config, "validation")


def test_logs_are_bounded_and_bootstrap_groups_are_reproducible(tmp_path):
    path = tmp_path / "native.log"
    log = BoundedLog(path, 1024)
    for _ in range(20):
        log.write("x" * 800)
    assert path.stat().st_size <= 1024
    assert path.with_suffix(".log.1").stat().st_size <= 1024
    metrics = {
        "images": [
            {"image_id": 1, "union_dice": 0.0, "union_iou": 0.0},
            {"image_id": 2, "union_dice": 1.0, "union_iou": 1.0},
        ]
    }
    assert bootstrap_union(metrics, {1: "a", 2: "b"}, 42, 100) == bootstrap_union(
        metrics, {1: "a", 2: "b"}, 42, 100
    )


def test_explicit_model_class_mapping_and_empty_batches():
    from flowsis.benchmarks.adapters import MappedAdapter

    class Native:
        label_names = ("b", "a")

        def predict(self, images):
            return [
                Prediction(
                    np.array([[0, 0, 1, 1]], np.float32),
                    np.array([0]),
                    np.array([0.8], np.float32),
                    np.ones((1, 1, 1), np.bool_),
                )
            ]

    adapter = MappedAdapter(Native(), ("a", "b"))
    assert adapter.predict([Image.new("RGB", (1, 1))])[0].labels.tolist() == [1]
    with pytest.raises(ValueError, match="vocabulary"):
        MappedAdapter(Native(), ("a", "unknown"))


def test_config_rejects_overlapping_split_roles(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "dataset": "data",
                "run_dir": "run",
                "model": {"backend": "yolo", "checkpoint": "model.pt"},
                "splits": {"validation": "test"},
            }
        )
    )
    with pytest.raises(ValueError, match="distinct"):
        load_config(path)


def test_boundary_metrics_distinguish_full_foreground_from_empty():
    from flowsis.benchmarks.metrics import boundary_f1

    full = np.ones((12, 24), np.bool_)
    empty = np.zeros_like(full)
    assert boundary_f1(full, full) == 1
    assert boundary_f1(empty, empty) == 1
    assert boundary_f1(full, empty) == 0
