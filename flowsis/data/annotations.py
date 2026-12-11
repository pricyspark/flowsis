"""Read legacy annotation manifests for dataset import."""

from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path

IMAGE_ID_FIELD = "Image ID"
CAPTURE_SESSION_FIELD = "Capture Session ID"


def parse_bool(value: object, *, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value {value!r}.")


def normalize_tool_name(value: str, aliases: Mapping[str, str]) -> str:
    normalized = " ".join(value.strip().split())
    return aliases.get(normalized.casefold(), normalized)


def canonical_tool_label(
    tool_name: str,
    tool_class: str,
    aliases: Mapping[str, str],
) -> str:
    """Combine a descriptive tool name and its class into one model label."""
    name = normalize_tool_name(tool_name, aliases)
    coarse = " ".join(tool_class.strip().split())
    if not name:
        return coarse
    if not coarse or name.casefold() == coarse.casefold():
        return name
    if name.casefold().endswith(f" {coarse.casefold()}"):
        return name
    return f"{name} {coarse}"


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as file:
        return [dict(row) for row in csv.DictReader(file)]


def validate_visibility(record: Mapping[str, object]) -> None:
    visibility = str(record.get("Visibility", ""))
    if visibility not in {"clear", "partial", "severe", "occluded"}:
        raise ValueError(f"Invalid visibility {visibility!r}.")
    visible = parse_bool(record.get("Visible"))
    if visibility == "occluded" and visible:
        raise ValueError("Occluded records cannot contain a visible mask.")
    if visibility != "occluded" and not visible:
        raise ValueError(f"{visibility} records must be visible.")
    if visibility == "severe" and parse_bool(record.get("Class Valid")):
        raise ValueError("Severe records cannot provide frame-level class supervision.")
