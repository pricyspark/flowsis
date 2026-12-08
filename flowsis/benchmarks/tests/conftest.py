from pathlib import Path

import numpy as np
import pytest
from datasets import ClassLabel, Dataset, DatasetDict, Features, Value
from PIL import Image

from flowsis.benchmarks.data import BenchmarkDataset, prepare_dataset
from flowsis.data.masks import save_mask_bundle


def _source_dataset(
    root: Path,
    *,
    holes: bool = False,
    leak: bool = False,
    ignored: bool = False,
    complex_masks: bool = False,
) -> Path:
    root.mkdir(parents=True)
    features = Features(
        {
            "sample_id": Value("string"),
            "image_id": Value("string"),
            "image_path": Value("string"),
            "capture_session_id": Value("string"),
            "base_eligible": Value("bool"),
            "objects": [
                {
                    "category": ClassLabel(names=["tool", "other"]),
                    "mask_path": Value("string"),
                    "mask_index": Value("int64"),
                }
            ],
        }
    )
    splits = {}
    for split_index, split in enumerate(("train", "validation", "test")):
        rows = []
        for index in range(2):
            identity = f"{split}-{index}"
            image_path, mask_path = root / f"{identity}.png", root / f"{identity}.npz"
            Image.new("RGB", (24, 12), (30 * (split_index + 1), 20 * index, 0)).save(
                image_path
            )
            mask = np.zeros((12, 24), np.bool_)
            mask[2:10, 4:20] = True
            if holes or complex_masks:
                mask[4:8, 8:16] = False
            masks = mask[None]
            if complex_masks:
                mask[0:2, 0:2] = True  # disconnected part of the same instance
                second = np.zeros_like(mask)
                second[1:4, 3:7] = True  # overlapping instance with a different class
                masks = np.stack([mask, second])
                image = np.array(Image.open(image_path))
                if index == 0:
                    image[..., 1] = mask * 100
                    image[..., 2] = second * 200
                Image.fromarray(image).save(image_path)
            ignore = np.zeros_like(mask)
            if ignored:
                ignore[0, 0] = True
            save_mask_bundle(
                mask_path,
                masks,
                [f"{identity}-{i}" for i in range(len(masks))],
                ignore=ignore,
            )
            rows.append(
                {
                    "sample_id": identity,
                    "image_id": identity,
                    "image_path": str(image_path),
                    "capture_session_id": "leak" if leak else split,
                    "base_eligible": True,
                    "objects": (
                        [
                            {
                                "category": i,
                                "mask_path": str(mask_path),
                                "mask_index": i,
                            }
                            for i in range(len(masks))
                        ]
                        if index == 0
                        else []
                    ),
                }
            )
        splits[split] = Dataset.from_list(rows, features=features)
    path = root / "dataset"
    DatasetDict(splits).save_to_disk(path)
    return path


@pytest.fixture
def source_dataset():
    return _source_dataset


@pytest.fixture
def prepared(tmp_path: Path, source_dataset) -> BenchmarkDataset:
    source = source_dataset(tmp_path / "source")
    destination = tmp_path / "prepared"
    prepare_dataset(source, destination, "fixture-v1")
    return BenchmarkDataset(destination)


@pytest.fixture
def bitmap_prepared(tmp_path: Path, source_dataset) -> BenchmarkDataset:
    """Topology and overlapping instance coverage, added with Codex assistance."""
    source = source_dataset(tmp_path / "bitmap-source", complex_masks=True)
    destination = tmp_path / "bitmap-prepared"
    prepare_dataset(source, destination, "bitmap-fixture-v1")
    return BenchmarkDataset(destination)
