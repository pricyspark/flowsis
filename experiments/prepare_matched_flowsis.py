"""Restore a benchmark snapshot and attach source temporal metadata, without resplitting."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from datasets import ClassLabel, Dataset, DatasetDict
from PIL import Image

from flowsis.benchmarks.data import BenchmarkDataset, decode_mask
from flowsis.benchmarks.storage import digest_file
from flowsis.data.loaders import load_local_dataset, load_object_image
from flowsis.data.masks import load_mask_bundle, save_mask_bundle
from flowsis.data.object_records import get_object_feature_schema


def prepare(
    source: Path, bundle: Path, data_root: Path, output: Path, *, resume: bool = False
) -> None:
    if output.exists() and not resume:
        raise FileExistsError(f"Use a fresh output directory: {output}")
    reference = BenchmarkDataset(bundle / "dataset", verify=False)
    original = load_local_dataset(source)
    if not isinstance(original, DatasetDict):
        raise TypeError("Source must contain a DatasetDict with existing splits.")
    rows = {row["image_id"]: row for split in original.values() for row in split}
    features = original["train"].features
    category = get_object_feature_schema(features["objects"])["category"]
    if not isinstance(category, ClassLabel):
        raise TypeError("Source categories must use ClassLabel.")
    names = tuple(category.names)
    if names != reference.label_names:
        raise ValueError("Source vocabulary/order differs from the benchmark.")
    with (data_root / "image_manifest.csv").open(newline="") as stream:
        stills = {row["Image ID"]: row for row in csv.DictReader(stream)}
    missing = [
        r["image_id"]
        for r in reference.manifest["samples"]
        if r["image_id"] not in rows and (r["video_id"] or r["image_id"] not in stills)
    ]
    if missing:
        raise ValueError(f"Cannot recover source images/temporal metadata: {missing}")

    output.mkdir(parents=True, exist_ok=resume)
    snapshot = output / "snapshot"
    snapshot.mkdir(exist_ok=resume)
    for name in ["manifest.json", *reference.manifest["splits"].values()]:
        shutil.copy2(reference.root / name, snapshot / name)
    (snapshot / "images").mkdir(exist_ok=resume)
    reconstructed = {}
    matched_tracks = 0
    for split_name in reference.manifest["splits"]:
        truth = reference.split(split_name)
        images = {image["id"]: image for image in truth["images"]}
        annotations = defaultdict(list)
        for ann in truth["annotations"]:
            annotations[ann["image_id"]].append(ann)
        restored = []
        for meta in reference.manifest["samples"]:
            if meta["split"] != split_name:
                continue
            record = images[meta["id"]]
            row = copy.deepcopy(rows.get(meta["image_id"]))
            image_path = snapshot / record["file_name"]
            expected = reference.manifest["files"][record["file_name"]]
            source_image = (
                Path(row["image_path"]) if row and row.get("image_path") else None
            )
            if image_path.is_file() and digest_file(image_path) == expected:
                pass
            elif (
                source_image
                and source_image.is_file()
                and digest_file(source_image) == expected
            ):
                shutil.copy2(source_image, image_path)
            elif row is not None:
                image = load_object_image(copy.deepcopy(row))["image"].convert("RGB")
                image.save(image_path)
            else:
                with Image.open(
                    data_root / stills[meta["image_id"]]["Filepath"]
                ) as raw:
                    image = raw.convert("RGB")
                image.save(image_path)
            if row is None:
                row = copy.deepcopy(original["train"][0])
                row["objects"] = []
                row["tool_ids"] = [
                    value.strip()
                    for value in stills[meta["image_id"]].get("Tool IDs", "").split(";")
                    if value.strip()
                ]
            if digest_file(image_path) != expected:
                raise ValueError(
                    f"Image differs from trained benchmark: {meta['image_id']}"
                )

            masks, objects, identities = [], [], []
            used = set()
            source_objects = row["objects"]
            for ann in annotations[meta["id"]]:
                mask = decode_mask(ann["segmentation"])
                obj = None
                # Preserve real track identities only when class and bitmap agree exactly.
                for index, candidate in enumerate(source_objects):
                    if index in used or candidate["category"] != ann["category_id"]:
                        continue
                    source_mask = load_mask_bundle(candidate["mask_path"]).masks[
                        int(candidate["mask_index"])
                    ]
                    if np.array_equal(mask, source_mask):
                        obj = copy.deepcopy(candidate)
                        used.add(index)
                        break
                if meta["video_id"] and obj is None:
                    raise ValueError(
                        f"Cannot match exact temporal mask/track: {meta['image_id']}"
                    )
                if obj is None:
                    obj = copy.deepcopy(original["train"][0]["objects"][0])
                    obj.update(
                        track_id=f"{meta['image_id']}:{ann['id']}",
                        instance_id=str(ann["id"]),
                        tool_id="",
                        tool_name="",
                        tool_class="",
                        preferred_track=False,
                    )
                else:
                    matched_tracks += bool(meta["video_id"])
                x, y, width, height = ann["bbox"]
                obj.update(
                    category=ann["category_id"],
                    bbox=[x, y, width, height],
                    area=ann["area"],
                    mask_valid=True,
                    class_valid=True,
                    base_valid=True,
                    visible=True,
                    visibility="visible",
                    annotation_confidence=1.0,
                    mask_index=len(masks),
                )
                masks.append(mask)
                identities.append(str(obj["instance_id"]))
                objects.append(obj)
            mask_path = output / "masks" / f"{meta['id']:08d}.npz"
            save_mask_bundle(
                mask_path,
                (
                    np.stack(masks)
                    if masks
                    else np.zeros((0, record["height"], record["width"]), bool)
                ),
                identities,
            )
            for obj in objects:
                obj["mask_path"] = str(mask_path)
            row.update(
                image_id=meta["image_id"],
                sample_id=meta["sample_id"] or "",
                capture_session_id=meta["capture_session_id"] or "",
                video_id=meta["video_id"] or "",
                sequence_id=meta["sequence_id"] or "",
                frame_index=meta["frame_index"],
                timestamp_seconds=meta["timestamp_seconds"],
                source_type="video" if meta["video_id"] else "image",
                image_path=str(image_path),
                video_path="",
                mask_bundle_path=str(mask_path),
                height=record["height"],
                width=record["width"],
                base_eligible=True,
                objects=objects,
            )
            restored.append(row)
            if len(restored) % 100 == 0:
                print(
                    f"Restored/verified {split_name}: {len(restored)}/{len(images)}",
                    flush=True,
                )
        reconstructed[split_name] = Dataset.from_list(restored, features=features)
    DatasetDict(reconstructed).save_to_disk(str(output / "training-data"))
    BenchmarkDataset(
        snapshot
    )  # Verify every image and annotation hash before training.
    report = {
        "dataset_id": reference.dataset_id,
        "source": str(source),
        "rows": {name: len(split) for name, split in reconstructed.items()},
        "exact_matched_video_tracks": matched_tracks,
        "image_hashes_verified": True,
        "masks": "exact benchmark RLE bitmaps; source track IDs matched by class and bitmap",
    }
    (output / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reverify/rebuild an incomplete preparation directory.",
    )
    args = parser.parse_args()
    prepare(
        *(
            path.resolve()
            for path in (args.source, args.bundle, args.data_root, args.output)
        ),
        resume=args.resume,
    )
