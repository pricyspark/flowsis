"""Prepare labeled YouTube-VIS 2021 splits for the benchmark trainers."""

from __future__ import annotations

import errno
import json
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

from PIL import Image
from pycocotools import mask as mask_utils
from typing_extensions import NotRequired

from .storage import digest_file, digest_json, write_json


class Video(TypedDict):
    id: int
    length: int
    width: int
    height: int
    file_names: list[str]


class Category(TypedDict):
    id: int
    name: str


class RLE(TypedDict):
    size: list[int]
    counts: str | list[int]


class TrackAnnotation(TypedDict):
    id: int
    video_id: int
    category_id: int
    iscrowd: NotRequired[int]
    segmentations: list[RLE | list[list[float]] | None]


class VISAnnotations(TypedDict):
    categories: list[Category]
    videos: list[Video]
    annotations: NotRequired[list[TrackAnnotation]]


def _frame_rle(
    segmentation: RLE | list[list[float]], height: int, width: int
) -> dict[str, str | list[int]]:
    if isinstance(segmentation, list):
        rle = mask_utils.merge(mask_utils.frPyObjects(segmentation, height, width))
    else:
        if segmentation["size"] != [height, width]:
            raise ValueError("RLE dimensions disagree with the video dimensions.")
        rle = segmentation
        if isinstance(segmentation["counts"], list):
            counts = segmentation["counts"]
            if any(count < 0 for count in counts) or sum(counts) != height * width:
                raise ValueError("Uncompressed RLE must cover exactly one frame.")
            rle = mask_utils.frPyObjects(segmentation, height, width)
    counts = rle["counts"]
    return {
        "size": [height, width],
        "counts": counts.decode("ascii") if isinstance(counts, bytes) else counts,
    }


def prepare_youtube_vis(
    destination: Path,
    train: tuple[Path, Path],
    validation: tuple[Path, Path],
    test: tuple[Path, Path] | None = None,
    *,
    include_flowsis: bool = False,
    copy_frames: bool = False,
) -> None:
    """Freeze official splits, pairing each annotation JSON with its frame root."""
    if destination.exists():
        raise FileExistsError(f"Prepared dataset already exists: {destination}")
    sources = {"train": train, "validation": validation}
    if test is not None:
        sources["test"] = test
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".prepare-youtube-vis-", dir=destination.parent
    ) as temp:
        stage = Path(temp) / "dataset"
        (stage / "images").mkdir(parents=True)
        hashes: dict[str, str] = {}
        split_files: dict[str, str] = {}
        source_files: dict[str, str] = {}
        samples: list[dict] = []
        video_ids: set[int] = set()
        frame_paths: set[str] = set()
        category_ids: dict[int, int] = {}
        names: list[str] = []

        for split, (annotation_path, frame_root) in sources.items():
            source_name = f"youtube-vis-{split}.json"
            shutil.copyfile(annotation_path, stage / source_name)
            source_files[split] = source_name
            hashes[source_name] = digest_file(stage / source_name)
            data: VISAnnotations = json.loads((stage / source_name).read_text())
            videos = {video["id"]: video for video in data["videos"]}
            vocabulary = sorted(data["categories"], key=lambda category: category["id"])
            ids = {category["id"]: i for i, category in enumerate(vocabulary)}
            labels = [category["name"] for category in vocabulary]
            if (
                not labels
                or not all(labels)
                or len(ids) != len(labels)
                or len(set(labels)) != len(labels)
            ):
                raise ValueError(f"{split}: expected unique category IDs and names.")
            if split == "train":
                category_ids, names = ids, labels
            if ids != category_ids or labels != names:
                raise ValueError(
                    f"{split}: category IDs and names differ from training."
                )
            if (
                not videos
                or len(videos) != len(data["videos"])
                or video_ids & videos.keys()
            ):
                raise ValueError(
                    f"{split}: video IDs must be unique across all splits."
                )
            video_ids.update(videos)

            if not data.get("annotations"):
                raise ValueError(
                    f"{split}: supply labeled YouTube-VIS ground truth with instance masks."
                )
            tracks: dict[int, list[TrackAnnotation]] = defaultdict(list)
            track_ids: set[int] = set()
            for track in data.get("annotations", []):
                video = videos.get(track["video_id"])
                if video is None or track["category_id"] not in category_ids:
                    raise ValueError(
                        f"{split}: track {track['id']} refers to an unknown video or category."
                    )
                if track.get("iscrowd", 0):
                    raise ValueError(
                        f"{split}: track {track['id']} is marked as a crowd region."
                    )
                if (
                    track["id"] in track_ids
                    or len(track["segmentations"]) != video["length"]
                ):
                    raise ValueError(
                        f"{split}: duplicate track ID or incorrect mask count for track {track['id']}."
                    )
                track_ids.add(track["id"])
                tracks[video["id"]].append(track)

            images, annotations = [], []
            frame_root = frame_root.resolve()
            for video_id, video in sorted(videos.items()):
                width, height = video["width"], video["height"]
                if (
                    min(width, height, video["length"]) <= 0
                    or len(video["file_names"]) != video["length"]
                ):
                    raise ValueError(
                        f"{split}: invalid dimensions or frame count for video {video_id}."
                    )
                for frame_index, source_frame in enumerate(video["file_names"]):
                    relative_path = Path(source_frame)
                    source_path = (frame_root / relative_path).resolve()
                    frame_key = relative_path.as_posix()
                    if (
                        relative_path.is_absolute()
                        or ".." in relative_path.parts
                        or not source_path.is_relative_to(frame_root)
                        or frame_key in frame_paths
                    ):
                        raise ValueError(
                            f"{split}: unsafe or duplicate frame path {source_frame!r}."
                        )
                    frame_paths.add(frame_key)
                    with Image.open(source_path) as image:
                        if image.size != (width, height):
                            raise ValueError(
                                f"{source_path}: image dimensions disagree with annotations."
                            )
                    image_id = len(samples) + 1
                    filename = f"images/{image_id:08d}{source_path.suffix.lower()}"
                    target = stage / filename
                    if copy_frames:
                        shutil.copyfile(source_path, target)
                    else:
                        try:
                            target.hardlink_to(source_path)
                        except OSError as error:
                            if error.errno != errno.EXDEV:
                                raise
                            raise ValueError(
                                "YouTube-VIS frames and the output must be on the "
                                "same filesystem to share image storage. Place the "
                                "output beside the extracted data or use --copy-frames."
                            ) from error
                    hashes[filename] = digest_file(target)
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
                            "image_id": f"{video_id}:{frame_index}",
                            "sample_id": str(video_id),
                            "split": split,
                            "capture_session_id": None,
                            "video_id": str(video_id),
                            "sequence_id": str(video_id),
                            "frame_index": frame_index,
                            "timestamp_seconds": None,
                            "source_file_name": source_frame,
                        }
                    )
                    for track in tracks[video_id]:
                        segmentation = track["segmentations"][frame_index]
                        if not segmentation:
                            continue
                        rle = _frame_rle(segmentation, height, width)
                        area = int(mask_utils.area(rle))
                        if area:
                            annotations.append(
                                {
                                    "id": len(annotations) + 1,
                                    "image_id": image_id,
                                    "category_id": category_ids[track["category_id"]],
                                    "segmentation": rle,
                                    "area": area,
                                    "bbox": mask_utils.toBbox(rle).tolist(),
                                    "iscrowd": 0,
                                    "track_id": track["id"],
                                }
                            )
            if not annotations:
                raise ValueError(
                    f"{split}: supply labeled YouTube-VIS ground truth with instance masks."
                )
            filename = f"{split}.json"
            write_json(
                stage / filename,
                {
                    "images": images,
                    "annotations": annotations,
                    "categories": [
                        {"id": i, "name": name} for i, name in enumerate(names)
                    ],
                },
            )
            hashes[filename] = digest_file(stage / filename)
            split_files[split] = filename

        manifest = {
            "format_version": 1,
            "dataset_version": "youtube-vis-2021",
            "classes": names,
            "geometry": "full-image",
            "eligibility": "official_annotated_frames",
            "split_grouping": "video",
            "splits": split_files,
            "samples": samples,
            "files": hashes,
            "source_annotations": source_files,
            "source_category_ids": list(category_ids),
        }
        manifest["dataset_id"] = digest_json(manifest)
        write_json(stage / "manifest.json", manifest)
        if include_flowsis:
            from .youtube_vis_flowsis import write_flowsis_dataset

            write_flowsis_dataset(stage)
        stage.rename(destination)
