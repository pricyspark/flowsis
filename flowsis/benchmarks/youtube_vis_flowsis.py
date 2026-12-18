"""Materialize the native FlowSIS training view of a YouTube-VIS snapshot."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from datasets import ClassLabel, Dataset, DatasetDict, Features, Sequence, Value

from flowsis.data.masks import save_mask_bundle

from .data import BenchmarkDataset, decode_mask
from .storage import write_json


def write_flowsis_dataset(snapshot: Path) -> None:
    dataset = BenchmarkDataset(snapshot, verify=False)
    output = snapshot / "flowsis"
    features = Features(
        {
            "image_id": Value("string"),
            "sample_id": Value("string"),
            "video_id": Value("string"),
            "sequence_id": Value("string"),
            "frame_index": Value("int64"),
            "image_path": Value("string"),
            "video_path": Value("string"),
            "source_type": Value("string"),
            "objects": [
                {
                    "category": ClassLabel(names=list(dataset.label_names)),
                    "track_id": Value("string"),
                    "instance_id": Value("string"),
                    "bbox": Sequence(Value("float32"), length=4),
                    "area": Value("int64"),
                    "mask_path": Value("string"),
                    "mask_index": Value("int64"),
                    "mask_valid": Value("bool"),
                    "base_valid": Value("bool"),
                    "class_valid": Value("bool"),
                    "visible": Value("bool"),
                }
            ],
        }
    )
    samples = {sample["id"]: sample for sample in dataset.manifest["samples"]}
    splits = {}
    for split in dataset.manifest["splits"]:
        ground_truth = dataset.split(split)
        annotations: dict[int, list[dict]] = defaultdict(list)
        for annotation in ground_truth["annotations"]:
            annotations[annotation["image_id"]].append(annotation)
        rows = []
        for image in ground_truth["images"]:
            image_id = image["id"]
            sample = samples[image_id]
            mask_path = f"masks/{image_id:08d}.npz"
            masks, identities, objects = [], [], []
            for index, annotation in enumerate(annotations[image_id]):
                track_id = f"{sample['video_id']}:{annotation['track_id']}"
                instance_id = f"{track_id}:{sample['frame_index']}"
                masks.append(decode_mask(annotation["segmentation"]))
                identities.append(instance_id)
                objects.append(
                    {
                        "category": annotation["category_id"],
                        "track_id": track_id,
                        "instance_id": instance_id,
                        "bbox": annotation["bbox"],
                        "area": annotation["area"],
                        "mask_path": mask_path,
                        "mask_index": index,
                        "mask_valid": True,
                        "base_valid": True,
                        "class_valid": True,
                        "visible": True,
                    }
                )
            if masks:
                save_mask_bundle(output / mask_path, np.stack(masks), identities)
            rows.append(
                {
                    "image_id": sample["image_id"],
                    "sample_id": sample["sample_id"],
                    "video_id": sample["video_id"],
                    "sequence_id": sample["sequence_id"],
                    "frame_index": sample["frame_index"],
                    "image_path": f"../{image['file_name']}",
                    "video_path": "",
                    "source_type": "video",
                    "objects": objects,
                }
            )
        splits[split] = Dataset.from_list(rows, features=features)
    DatasetDict(splits).save_to_disk(str(output))
    write_json(
        output / "asset_paths.json",
        {"version": 1, "relative_to": "dataset_directory"},
    )
