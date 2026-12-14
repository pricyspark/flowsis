import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from datasets import (
    ClassLabel,
    Dataset,
    DatasetDict,
    Features,
    List,
    load_from_disk,
)
from PIL import Image

from experiments.compare_matched_flowsis import report
from experiments.prepare_matched_flowsis import prepare
from flowsis.benchmarks.data import encode_mask
from flowsis.benchmarks.adapters import FlowSISAdapter
from flowsis.benchmarks.storage import digest_file, digest_json
from flowsis.data.masks import load_mask_bundle, save_mask_bundle


def test_flowsis_export_keeps_masks_and_scores_for_invalid_box_extents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boxes = torch.tensor([[8.0, 1.0, 3.0, 5.0], [1.0, 2.0, 4.0, 6.0]])
    logits = torch.ones((2, 8, 10))
    instances = SimpleNamespace(
        boxes=boxes,
        labels=torch.tensor([0, 0]),
        scores=torch.tensor([0.004, 0.9]),
        mask_logits=logits,
    )
    adapter = FlowSISAdapter.__new__(FlowSISAdapter)
    monkeypatch.setattr(
        adapter,
        "model",
        SimpleNamespace(
            infer=lambda *args, **kwargs: [SimpleNamespace(instances=instances)]
        ),
        raising=False,
    )
    adapter.cutoff, adapter.limit, adapter.mask_threshold = 0.001, 100, 0.5
    prediction = adapter.predict([Image.new("RGB", (10, 8))])[0]
    prediction.validate((8, 10), 1)
    np.testing.assert_array_equal(prediction.boxes, [[8, 1, 8, 5], [1, 2, 4, 6]])
    np.testing.assert_allclose(prediction.scores, [0.004, 0.9])
    assert prediction.masks.all() and prediction.masks.shape == (2, 8, 10)
    assert boxes[0, 2] == 3  # Export must not mutate native model outputs.


@pytest.fixture
def inputs(tmp_path):
    source, bundle, raw = [tmp_path / name for name in ("source", "bundle", "raw")]
    raw.mkdir()
    snapshot = bundle / "dataset"
    snapshot.mkdir(parents=True)
    image = raw / "image.png"
    Image.new("RGB", (4, 4), "white").save(image)
    mask = np.zeros((4, 4), bool)
    mask[1:3, 1:4] = True
    masks = save_mask_bundle(raw / "mask.npz", mask[None], ["instance"])
    obj = dict(
        track_id="real-track",
        instance_id="instance",
        category=0,
        mask_path=str(masks),
        mask_index=0,
        mask_valid=True,
        class_valid=True,
        base_valid=True,
        visible=True,
        preferred_track=True,
        annotation_confidence=0.8,
        bbox=[1.0, 1.0, 3.0, 2.0],
        area=6.0,
        visibility="visible",
        tool_id="7",
        tool_name="tool",
        tool_class="tool",
    )
    row = dict(
        image_id="frame",
        image_path=str(image),
        video_path="",
        video_id="video",
        sequence_id="old-section",
        sample_id="7",
        capture_session_id="session",
        source_type="video",
        frame_index=2,
        timestamp_seconds=0.2,
        mask_bundle_path=str(masks),
        base_eligible=True,
        height=4,
        width=4,
        tool_ids=["7"],
        objects=[obj],
    )
    features = Dataset.from_list([row]).features
    fields = dict(features)
    object_fields = dict(fields["objects"].feature)
    object_fields["category"] = ClassLabel(names=["tool"])
    fields["objects"] = List(object_fields)
    features = Features(fields)
    DatasetDict({"train": Dataset.from_list([row], features=features)}).save_to_disk(
        str(source)
    )
    with (raw / "image_manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["Image ID", "Filepath"])
        writer.writeheader()
        writer.writerow({"Image ID": "missing-still", "Filepath": "image.png"})
    samples, files = [], {}
    for index, (name, image_id) in enumerate(
        (("train", "missing-still"), ("validation", "frame")), 1
    ):
        filename = f"images/{index:08d}.png"
        files[filename] = digest_file(image)
        truth = {
            "images": [{"id": index, "file_name": filename, "width": 4, "height": 4}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": index,
                    "category_id": 0,
                    "segmentation": encode_mask(mask),
                    "area": 6,
                    "bbox": [1, 1, 3, 2],
                    "iscrowd": 0,
                }
            ],
            "categories": [{"id": 0, "name": "tool"}],
        }
        path = snapshot / f"{name}.json"
        path.write_text(json.dumps(truth))
        files[path.name] = digest_file(path)
        samples.append(
            dict(
                id=index,
                image_id=image_id,
                split=name,
                sample_id="7",
                capture_session_id="session",
                video_id="video" if index == 2 else None,
                sequence_id="benchmark-section" if index == 2 else None,
                frame_index=2 if index == 2 else -1,
                timestamp_seconds=0.2,
            )
        )
    manifest = dict(
        format_version=1,
        classes=["tool"],
        samples=samples,
        files=files,
        splits={s: f"{s}.json" for s in ("train", "validation")},
    )
    manifest["dataset_id"] = digest_json(manifest)
    (snapshot / "manifest.json").write_text(json.dumps(manifest))
    return source, bundle, raw, tmp_path / "output"


def test_restore_exact_splits_masks_boxes_and_track_metadata(inputs):
    prepare(*inputs)
    restored = load_from_disk(str(inputs[-1] / "training-data"))
    assert restored["train"]["image_id"] == ["missing-still"]
    row = restored["validation"][0]
    assert row["sequence_id"] == "benchmark-section"
    assert row["objects"][0]["track_id"] == "real-track"
    assert row["objects"][0]["bbox"] == [1, 1, 3, 2]  # xywh, not xyxy
    assert row["objects"][0]["annotation_confidence"] == 1
    assert load_mask_bundle(row["mask_bundle_path"]).masks.sum() == 6


def test_reject_changed_source_image_before_training(inputs):
    Image.new("RGB", (4, 4), "black").save(inputs[2] / "image.png")
    with pytest.raises(ValueError, match="Image differs"):
        prepare(*inputs)


def test_reject_changed_video_mask_instead_of_inventing_track(inputs):
    mask = np.ones((1, 4, 4), bool)
    save_mask_bundle(inputs[2] / "mask.npz", mask, ["instance"])
    with pytest.raises(ValueError, match="Cannot match exact temporal mask/track"):
        prepare(*inputs)


def test_report_requires_identical_scored_frames(tmp_path):
    temporal = tmp_path / "temporal-validation"
    temporal.mkdir()
    (temporal / "frames.csv").write_text(
        "video_id,frame_index,base_dice,temporal_dice\nv,1,0.8,0.9\n"
    )
    for backend in ("flowsis", "yolo", "dfine-seg"):
        root = tmp_path / "comparison" / backend
        (root / "coco").mkdir(parents=True)
        (root / "coco/metrics-validation.json").write_text(
            json.dumps(
                {
                    "coco": {"mask": {"ap": 0.5, "ap50": 0.7}},
                    "operating": {"union_dice": 0.8},
                }
            )
        )
        (root / "video.csv").write_text("video_id,frame_index,dice,iou\nv,1,0.7,0.6\n")
    report(tmp_path)
    assert "90.00%" in (tmp_path / "COMPARISON.md").read_text()
    (tmp_path / "comparison/yolo/video.csv").write_text(
        "video_id,frame_index,dice,iou\nv,2,0.7,0.6\n"
    )
    with pytest.raises(ValueError, match="different video frames"):
        report(tmp_path)
