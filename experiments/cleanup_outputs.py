"""Preview or prune completed FlowSIS runs. Run with python -m experiments.cleanup_outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from flowsis.benchmarks.storage import digest_file

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = re.compile(r"checkpoint-[0-9]+")
CHECKPOINT_REFERENCE = re.compile(
    r"""(?<![\w-])outputs/(?:[^/\s"'\\]+/)*checkpoint-[0-9]+(?![\w-])"""
)
CHECKPOINT_FILES = {
    "base.pt",
    "config.json",
    "flowsis_detector.json",
    "model.safetensors",
    "preprocessor_config.json",
    "training_state.pt",
}
# Historical runs that share a directory, or used an extra scored checkpoint.
HISTORICAL_CHECKPOINTS = (
    "detectors/dfine/checkpoint-000312",
    "detectors/dfine/checkpoint-000390",
    "detectors/coarse-sections-v1/checkpoint-005040",
)


def best_detector_checkpoint(run: Path) -> Path | None:
    log = run / "training_log.jsonl"
    if not log.is_file() or not (run / "final/model.safetensors").is_file():
        return None
    scores: list[tuple[float, int]] = []
    for line in log.read_text().replace("\x00", "\n").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if row["event"] == "validation_epoch":
                scores.append((float(row["loss"]), int(row["global_step"])))
        except (KeyError, TypeError, ValueError):
            return None
    if not scores or any(not math.isfinite(loss) for loss, _ in scores):
        return None
    _, step = min(scores)
    return run / f"checkpoint-{step:06d}"


def checkpoint_candidates(outputs: Path, protected: set[Path]) -> list[Path]:
    candidates = []
    for marker in sorted(outputs.rglob("last_checkpoint")):
        name = marker.read_text().strip()
        last = marker.parent / name
        if not CHECKPOINT.fullmatch(name) or not (last / "training_state.pt").is_file():
            continue
        if (marker.parent / "best/base.pt").is_file():
            keep = {last}
        else:
            best = best_detector_checkpoint(marker.parent)
            if best is None or not (best / "model.safetensors").is_file():
                continue
            keep = {last, best}
        for path in sorted(marker.parent.glob("checkpoint-*")):
            if not CHECKPOINT.fullmatch(path.name) or path in protected or path in keep:
                continue
            if path.is_symlink() or not path.is_dir() or path.is_mount():
                continue
            files = {child.name for child in path.iterdir()}
            if {
                "model.safetensors",
                "training_state.pt",
            } <= files <= CHECKPOINT_FILES and all(
                child.is_file() and not child.is_symlink() for child in path.iterdir()
            ):
                candidates.append(path)
    return candidates


def image_duplicates(outputs: Path, tracked: set[Path]) -> list[tuple[Path, Path, str]]:
    benchmarks = outputs / "benchmarks"
    manifests = sorted(benchmarks.glob("maskrcnn-*/dataset/manifest.json"))
    manifests += sorted(benchmarks.glob("matched-flowsis-*/snapshot/manifest.json"))
    groups: dict[tuple[int, str], list[Path]] = defaultdict(list)
    for manifest in manifests:
        for name, digest in json.loads(manifest.read_text())["files"].items():
            relative = Path(name)
            if relative.parent != Path("images"):
                continue
            path = manifest.parent / relative
            if path in tracked or path.resolve() != path or not path.is_file():
                continue
            groups[path.stat().st_dev, digest].append(path)
    duplicates = []
    for (_, digest), paths in groups.items():
        if len(paths) < 2:
            continue
        source = max(paths, key=lambda path: path.stat().st_nlink)
        duplicates.extend(
            (source, target, digest) for target in paths if not source.samefile(target)
        )
    return duplicates


def replace_with_link(source: Path, target: Path) -> None:
    with tempfile.TemporaryDirectory(prefix=".cleanup-", dir=target.parent) as temp:
        link = Path(temp) / target.name
        os.link(source, link)
        os.replace(link, target)


def verify_presentation(archive: Path) -> None:
    with ZipFile(archive) as bundle:
        for entry in bundle.infolist():
            if entry.is_dir():
                continue
            relative = Path(entry.filename)
            path = archive.parent / relative
            if (
                not relative.parts
                or relative.parts[0] != "presentation"
                or ".." in relative.parts
                or path.resolve() != path
                or not path.is_file()
            ):
                raise ValueError(
                    f"Missing unpacked presentation file: {entry.filename}"
                )
            digest = hashlib.sha256()
            with bundle.open(entry) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest_file(path) != digest.hexdigest():
                raise ValueError(f"Presentation file differs from the ZIP: {path}")


def allocated_bytes(path: Path) -> int:
    stat = path.stat()
    return stat.st_blocks * 512 if path.is_dir() or stat.st_nlink == 1 else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply", action="store_true", help="Apply the cleanup to idle runs."
    )
    parser.add_argument(
        "--keep",
        action="append",
        type=Path,
        default=[],
        help="Extra checkpoint path to retain, relative to the repo or absolute. Repeat as needed.",
    )
    parser.add_argument(
        "--deduplicate-images",
        action="store_true",
        help="Hard-link matching frozen benchmark images. Treat linked images as read-only.",
    )
    parser.add_argument(
        "--remove-presentation-zip",
        action="store_true",
        help="Remove the ZIP after verifying its unpacked files.",
    )
    args = parser.parse_args()

    outputs = ROOT / "outputs"
    if outputs.resolve() != outputs or not outputs.is_dir():
        parser.error("Expected a local outputs directory in the repository.")
    tracked_files = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "outputs"], cwd=ROOT
    )
    tracked = {ROOT / os.fsdecode(name) for name in tracked_files.split(b"\0") if name}
    protected = {parent for path in tracked for parent in path.parents}
    protected.update(outputs / path for path in HISTORICAL_CHECKPOINTS)
    protected.update((ROOT / path).resolve() for path in args.keep)
    for name in ("MODEL_MANIFEST.json", "run_config.json", "commands.jsonl"):
        for path in outputs.rglob(name):
            protected.update(
                ROOT / match for match in CHECKPOINT_REFERENCE.findall(path.read_text())
            )
    checkpoints = checkpoint_candidates(outputs, protected)
    images = image_duplicates(outputs, tracked) if args.deduplicate_images else []
    archive = outputs / "presentation.zip"
    remove_archive = (
        args.remove_presentation_zip
        and archive.is_file()
        and archive not in tracked
        and not archive.is_symlink()
    )

    for path in checkpoints:
        print(f"Remove {path.relative_to(ROOT)}")
    checkpoint_bytes = sum(
        allocated_bytes(child)
        for path in checkpoints
        for child in [path, *path.iterdir()]
    )
    image_bytes = sum(allocated_bytes(target) for _, target, _ in images)
    archive_bytes = allocated_bytes(archive) if remove_archive else 0
    print(
        f"Checkpoint directories: {len(checkpoints)} ({checkpoint_bytes / 2**30:.2f} GiB)"
    )
    print(
        f"Benchmark images to hard-link: {len(images)} ({image_bytes / 2**30:.2f} GiB)"
    )
    if remove_archive:
        print(f"Remove outputs/presentation.zip ({archive_bytes / 2**30:.2f} GiB)")
    print(
        f"Estimated space reclaimed: {(checkpoint_bytes + image_bytes + archive_bytes) / 2**30:.2f} GiB"
    )
    if not args.apply:
        print("Preview only. Run with --apply after all affected runs have finished.")
        return

    if remove_archive:
        verify_presentation(archive)
    if images:
        print("Verifying benchmark image hashes before making changes.", flush=True)
        expected = {
            path: digest
            for source, target, digest in images
            for path in (source, target)
        }
        for path, digest in expected.items():
            if digest_file(path) != digest:
                raise SystemExit(f"Benchmark image hash mismatch: {path}")
    for source, target, _ in images:
        replace_with_link(source, target)
    for path in checkpoints:
        shutil.rmtree(path)
    if remove_archive:
        archive.unlink()
    print("Cleanup complete.")


if __name__ == "__main__":
    main()
