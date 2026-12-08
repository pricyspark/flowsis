from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".benchmark-")
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def environment() -> dict:
    import torch

    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=Path(__file__).parent, text=True
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_revision": revision,
        "git_dirty": dirty,
        "benchmark_source": {
            path.name: digest_file(path)
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "packages": {
            package.metadata["Name"]: package.version
            for package in importlib.metadata.distributions()
            if package.metadata["Name"]
        },
    }


class BoundedLog:
    """Keep two bounded log segments, including output from noisy native trainers."""

    def __init__(self, path: Path, max_bytes: int = 2 * 1024 * 1024) -> None:
        if max_bytes < 1024:
            raise ValueError("Log limit must be at least 1024 bytes.")
        self.path, self.max_bytes = path, max_bytes

    def write(self, value: str) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = value.encode("utf-8")[-self.max_bytes :]
        if (
            self.path.exists()
            and self.path.stat().st_size + len(payload) > self.max_bytes
        ):
            self.path.replace(self.path.with_suffix(self.path.suffix + ".1"))
        with self.path.open("ab") as stream:
            stream.write(payload)
        return len(value)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


def append_record(path: Path, value: object) -> None:
    # Called once per epoch or completed stage, never once per query or pixel.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")
