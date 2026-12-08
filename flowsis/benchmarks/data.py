from __future__ import annotations

import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from .storage import digest_file, digest_json, write_json


def encode_mask(mask: np.ndarray) -> dict:
    encoded = mask_utils.encode(np.asfortranarray(mask, dtype=np.uint8))
    return {"size": encoded["size"], "counts": encoded["counts"].decode("ascii")}


def decode_mask(encoded: dict) -> np.ndarray:
    return mask_utils.decode(encoded).astype(np.bool_)


def prepare_dataset(
    source: Path,
    destination: Path,
    dataset_version: str,
    *,
    split_by: Literal["sample", "session", "section"] = "session",
) -> None:
    """Freeze full images, exact RLE masks, existing splits, and their content hashes."""
    from datasets import ClassLabel, DatasetDict

    from flowsis.data.loaders import (
        base_dataset_view,
        load_local_dataset,
        load_object_image,
        load_object_masks,
    )
    from flowsis.data.masks import load_mask_bundle
    from flowsis.data.object_records import get_object_feature_schema

    if split_by not in {"sample", "session", "section"}:
        raise ValueError("split_by must be sample, session or section.")
    if destination.exists():
        raise FileExistsError(f"Prepared dataset already exists: {destination}")
    loaded = load_local_dataset(source)
    if not isinstance(loaded, DatasetDict):
        raise TypeError("The source must contain a DatasetDict with existing splits.")
    vocabularies = []
    for split in loaded.values():
        feature = get_object_feature_schema(split.features["objects"])["category"]
        if not isinstance(feature, ClassLabel):
            raise TypeError("objects.category must be a ClassLabel.")
        vocabularies.append(tuple(feature.names))
    if not vocabularies or any(names != vocabularies[0] for names in vocabularies):
        raise ValueError("All source splits must have the same class vocabulary.")
    names = vocabularies[0]
    if not names or len(set(names)) != len(names) or any(not name for name in names):
        raise ValueError("Class names must be nonempty and unique.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".prepare-", dir=destination.parent))
    try:
        (stage / "images").mkdir()
        samples, splits, hashes = [], {}, {}
        identities: set[str] = set()
        groups: dict[tuple[str, str], str] = {}
        video_frames: set[tuple[str, str, int]] = set()
        group_fields = ["sample_id", "video_id", "video_path"]
        if split_by == "session":
            group_fields.append("capture_session_id")
        pixels_seen: dict[str, str] = {}
        categories = [{"id": index, "name": name} for index, name in enumerate(names)]
        for split_name, raw_split in loaded.items():
            images, annotations = [], []
            split = base_dataset_view(raw_split)
            if not len(split):
                raise ValueError(f"Eligible split {split_name!r} is empty.")
            for row in split:
                # image_id identifies a frame; sample_id groups capture images.
                identity = str(row.get("image_id") or row.get("sample_id") or "")
                if not identity or identity in identities:
                    raise ValueError(
                        f"Missing or duplicate image identity: {identity!r}"
                    )
                identities.add(identity)
                fields = group_fields
                if split_by == "section":
                    recording_fields = [
                        field for field in ("video_id", "video_path") if row.get(field)
                    ]
                    if recording_fields or row.get("sequence_id"):
                        frame_index = row.get("frame_index")
                        if (
                            not recording_fields
                            or not row.get("sequence_id")
                            or type(frame_index) is not int
                            or frame_index < 0
                        ):
                            raise ValueError(
                                f"Section frame {identity!r} needs a recording identity, "
                                "sequence_id and nonnegative integer frame_index."
                            )
                        for field in recording_fields:
                            frame = (field, str(row[field]), frame_index)
                            if frame in video_frames:
                                raise ValueError(f"Duplicate video frame: {frame!r}.")
                            video_frames.add(frame)
                        fields = ["sequence_id"]
                    else:
                        fields = ["sample_id"]
                for field in fields:
                    value = str(row.get(field) or "")
                    if value:
                        previous = groups.setdefault((field, value), split_name)
                        if previous != split_name:
                            raise ValueError(
                                f"{field} {value!r} crosses dataset splits."
                            )
                for field in ("annotation_complete", "annotated"):
                    if row.get(field) is False:
                        raise ValueError(
                            f"Sample {identity} is not exhaustively annotated."
                        )
                # Ignore regions are not interchangeable with COCO crowd instances.
                bundles = {
                    obj["mask_path"] for obj in row["objects"] if obj.get("mask_path")
                }
                if row.get("mask_bundle_path"):
                    bundles.add(row["mask_bundle_path"])
                for bundle_path in bundles:
                    ignore = load_mask_bundle(bundle_path).ignore
                    if ignore is not None and ignore.any():
                        raise ValueError(
                            f"Sample {identity} has unsupported ignored pixels."
                        )
                row = load_object_masks(load_object_image(row))
                image = row["image"].convert("RGB")
                width, height = image.size
                image_id = len(samples) + 1
                filename = f"images/{image_id:08d}.png"
                image.save(stage / filename)
                pixel_hash = digest_file(stage / filename)
                previous = pixels_seen.setdefault(pixel_hash, split_name)
                if previous != split_name:
                    raise ValueError(
                        f"Identical image pixels cross splits at {identity}."
                    )
                hashes[filename] = pixel_hash
                images.append(
                    {
                        "id": image_id,
                        "file_name": filename,
                        "height": height,
                        "width": width,
                    }
                )
                samples.append(
                    {
                        "id": image_id,
                        "image_id": identity,
                        "sample_id": str(row.get("sample_id") or identity),
                        "split": split_name,
                        "capture_session_id": row.get("capture_session_id") or None,
                        "video_id": row.get("video_id")
                        or row.get("video_path")
                        or None,
                        "sequence_id": row.get("sequence_id") or None,
                        "frame_index": row.get("frame_index"),
                        "timestamp_seconds": row.get("timestamp_seconds"),
                    }
                )
                for obj in row["objects"]:
                    if "mask" not in obj:
                        raise ValueError(
                            f"Instance in {identity} has no segmentation mask."
                        )
                    mask = np.asarray(obj["mask"], dtype=np.bool_)
                    label = int(obj["category"])
                    if mask.shape != (height, width) or not mask.any():
                        raise ValueError(
                            f"Invalid or empty instance mask in {identity}."
                        )
                    if not 0 <= label < len(names):
                        raise ValueError(f"Unknown class {label} in {identity}.")
                    rle = encode_mask(mask)
                    annotations.append(
                        {
                            "id": len(annotations) + 1,
                            "image_id": image_id,
                            "category_id": label,
                            "segmentation": rle,
                            "area": int(mask.sum()),
                            "bbox": mask_utils.toBbox(rle).tolist(),
                            "iscrowd": 0,
                        }
                    )
            filename = f"{split_name}.json"
            # Split names come from external data; they must not escape the export root.
            if Path(filename).name != filename:
                raise ValueError(f"Invalid split name {split_name!r}.")
            write_json(
                stage / filename,
                {
                    "images": images,
                    "annotations": annotations,
                    "categories": categories,
                },
            )
            hashes[filename] = digest_file(stage / filename)
            splits[split_name] = filename
        manifest = {
            "format_version": 1,
            "dataset_version": dataset_version,
            "classes": list(names),
            "geometry": "full-image",
            "eligibility": "base_eligible",
            "split_grouping": split_by,
            "splits": splits,
            "samples": samples,
            "files": hashes,
        }
        if split_by == "section":
            manifest["evaluation_scope"] = "within_recording_sections"
        manifest["dataset_id"] = digest_json(manifest)
        write_json(stage / "manifest.json", manifest)
        stage.rename(destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


class BenchmarkDataset:
    def __init__(self, root: Path, *, verify: bool = True) -> None:
        self.root = root.resolve()
        self.manifest = json.loads((root / "manifest.json").read_text())
        manifest = dict(self.manifest)
        identity = manifest.pop("dataset_id")
        if manifest.get("format_version") != 1 or digest_json(manifest) != identity:
            raise ValueError("Invalid benchmark manifest or dataset identity.")
        self.dataset_id = identity
        self.label_names = tuple(manifest["classes"])
        if verify:
            for filename, expected in manifest["files"].items():
                path = (self.root / filename).resolve()
                if not path.is_relative_to(self.root) or digest_file(path) != expected:
                    raise ValueError(f"Prepared dataset changed: {filename}")

    def split(self, name: str) -> dict:
        if name not in self.manifest["splits"]:
            raise KeyError(f"No prepared split {name!r}.")
        return json.loads((self.root / self.manifest["splits"][name]).read_text())

    def image(self, record: dict) -> Image.Image:
        with Image.open(self.root / record["file_name"]) as image:
            return image.convert("RGB")


def export_yolo(
    dataset: BenchmarkDataset,
    destination: Path,
    train: str,
    validation: str,
    max_pixel_error: float = 0.0,
) -> None:
    """Export native YOLO polygons and audit the rasterization loss per instance."""
    import cv2

    if not 0 <= max_pixel_error <= 1:
        raise ValueError("max_pixel_error must be between zero and one.")
    if train == validation:
        raise ValueError("Training and validation splits must differ.")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".yolo-", dir=destination.parent))
    audit = []
    try:
        for role, split_name in (("train", train), ("val", validation)):
            split = dataset.split(split_name)
            objects = defaultdict(list)
            for annotation in split["annotations"]:
                objects[annotation["image_id"]].append(annotation)
            (stage / "images" / role).mkdir(parents=True)
            (stage / "labels" / role).mkdir(parents=True)
            for image in split["images"]:
                image_id, height, width = image["id"], image["height"], image["width"]
                filename = f"{image_id:08d}"
                shutil.copyfile(
                    dataset.root / image["file_name"],
                    stage / "images" / role / f"{filename}.png",
                )
                lines = []
                for annotation in objects[image_id]:
                    mask = decode_mask(annotation["segmentation"])
                    contours, _ = cv2.findContours(
                        mask.astype(np.uint8),
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE,
                    )
                    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
                    if len(contour) < 3:
                        raise ValueError(
                            f"Instance {annotation['id']} cannot be represented as a YOLO polygon."
                        )
                    restored = np.zeros(mask.shape, np.uint8)
                    cv2.fillPoly(restored, [contour], 1)
                    error = float(np.count_nonzero(mask != restored) / mask.sum())
                    audit.append(
                        {
                            "split": split_name,
                            "annotation_id": annotation["id"],
                            "pixel_error": error,
                        }
                    )
                    if error > max_pixel_error:
                        raise ValueError(
                            f"YOLO polygon changes instance {annotation['id']} in {split_name} by {error:.3%}; allowed {max_pixel_error:.3%}."
                        )
                    points = contour / np.array([width, height])
                    lines.append(
                        str(annotation["category_id"])
                        + " "
                        + " ".join(f"{v:.12g}" for v in points.ravel())
                    )
                (stage / "labels" / role / f"{filename}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else "")
                )
        # JSON is valid YAML and avoids another mandatory dependency.
        write_json(
            stage / "data.yaml",
            {
                "path": str(destination.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": list(dataset.label_names),
            },
        )
        write_json(
            stage / "conversion.json",
            {
                "dataset_id": dataset.dataset_id,
                "max_pixel_error": max_pixel_error,
                "instances": audit,
            },
        )
        stage.rename(destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
