import numpy as np
import pytest
from PIL import Image

from flowsis.benchmarks.data import BenchmarkDataset, encode_mask
from flowsis.benchmarks.storage import write_json
from flowsis.benchmarks.training import TrainingDataset
from flowsis.benchmarks.youtube_vis import prepare_youtube_vis
from flowsis.data.loaders import load_local_dataset
from flowsis.data.temporal import ClipSpec, TemporalClipDataset


@pytest.fixture
def labeled_splits(tmp_path):
    mask = np.zeros((16, 24), dtype=bool)
    mask[1:10, 1:12] = True
    mask[4:7, 4:7] = False
    mask[-1, -1] = True
    overlap = np.zeros_like(mask)
    overlap[:8, 6:14] = True
    sources = {}
    for video_id, split in enumerate(("train", "validation", "test"), start=1):
        frames = tmp_path / split / "JPEGImages"
        file_names = [f"clip{video_id}/{frame:05d}.jpg" for frame in (5, 10, 15)]
        (frames / f"clip{video_id}").mkdir(parents=True)
        for frame, name in enumerate(file_names):
            Image.new("RGB", (24, 16), (video_id * 30, frame * 30, 0)).save(
                frames / name
            )
        annotation = tmp_path / split / "instances.json"
        write_json(
            annotation,
            {
                "videos": [
                    {
                        "id": video_id,
                        "length": 3,
                        "width": 24,
                        "height": 16,
                        "file_names": file_names,
                    }
                ],
                "categories": [{"id": 9, "name": "dog"}, {"id": 3, "name": "cat"}],
                "annotations": [
                    {
                        "id": video_id * 10,
                        "video_id": video_id,
                        "category_id": 3,
                        "iscrowd": 0,
                        "segmentations": [encode_mask(mask), None, encode_mask(mask)],
                    },
                    {
                        "id": video_id * 10 + 1,
                        "video_id": video_id,
                        "category_id": 9,
                        "iscrowd": 0,
                        "segmentations": [
                            [[6, 0, 14, 0, 14, 8, 6, 8]],
                            None,
                            None,
                        ],
                    },
                ],
            },
        )
        sources[split] = (annotation, frames)
    return sources, np.stack([mask, overlap])


def test_youtube_vis_snapshot_and_native_flowsis_clip(tmp_path, labeled_splits):
    sources, expected = labeled_splits
    output = tmp_path / "benchmark"
    prepare_youtube_vis(output, **sources, include_flowsis=True)

    dataset = BenchmarkDataset(output)
    assert dataset.label_names == ("cat", "dog")
    assert dataset.manifest["source_category_ids"] == [3, 9]
    assert set(dataset.manifest["splits"]) == {"train", "validation", "test"}
    train = TrainingDataset(dataset, "train")
    np.testing.assert_array_equal(train[0]["masks"], expected)
    assert train[0]["labels"].tolist() == [0, 1]
    assert train[1]["masks"].shape == (0, 16, 24)
    assert [row["track_id"] for row in dataset.split("train")["annotations"]] == [
        10,
        11,
        10,
    ]
    meta = dataset.manifest["samples"][2]
    assert (meta["video_id"], meta["frame_index"], meta["source_file_name"]) == (
        "1",
        2,
        "clip1/00015.jpg",
    )
    source_file = sources["train"][1] / meta["source_file_name"]
    assert source_file.samefile(output / train.images[2]["file_name"])
    assert (
        output / dataset.manifest["source_annotations"]["train"]
    ).read_bytes() == sources["train"][0].read_bytes()

    native = load_local_dataset(output / "flowsis")
    clips = TemporalClipDataset(native["train"], image_size=16, training=False)
    clip = clips[ClipSpec(video_id="1", start=0, length=3, stride=1)]
    assert clip["track_ids"] == ("1:10", "1:11")
    assert clip["mask_valid"].tolist() == [[True, True], [False, False], [True, False]]

    source_file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Prepared dataset changed"):
        BenchmarkDataset(output)


def test_youtube_vis_rejects_leakage_and_unlabeled_validation(tmp_path, labeled_splits):
    import json

    sources, _ = labeled_splits
    output = tmp_path / "benchmark"
    with pytest.raises(ValueError, match="video IDs must be unique"):
        prepare_youtube_vis(output, sources["train"], sources["train"])
    assert not output.exists()

    validation, frames = sources["validation"]
    metadata_only = json.loads(validation.read_bytes())
    del metadata_only["annotations"]
    write_json(validation, metadata_only)
    with pytest.raises(ValueError, match="labeled YouTube-VIS ground truth"):
        prepare_youtube_vis(output, sources["train"], (validation, frames))
    assert not output.exists()
