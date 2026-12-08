from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .storage import write_json


def compare(runs: list[Path], split: str, output: Path) -> dict:
    """Reject incompatible protocols and summarize independent seeds by model name."""
    rows, protocol = [], None
    for run in runs:
        manifest = json.loads((run / "run.json").read_text())
        identity = manifest["identity"]
        metrics = json.loads((run / f"metrics-{split}.json").read_text())
        current_protocol = {
            "dataset_id": identity["dataset_id"],
            "evaluation": identity["evaluation"],
            "split": split,
            "splits": identity["splits"],
            "evaluation_source_sha256": metrics["evaluation_source_sha256"],
        }
        if protocol is not None and current_protocol != protocol:
            raise ValueError(
                "Cannot compare runs with different datasets, splits or evaluation protocols."
            )
        if metrics["run_id"] != identity["run_id"]:
            raise ValueError("Metrics do not belong to this run.")
        protocol = current_protocol
        model = identity["model"]
        name = model.get("name", model["checkpoint"])
        rows.append(
            {
                "name": name,
                "backend": model["backend"],
                "run_dir": str(run),
                "checkpoint": model["checkpoint"],
                "run_id": identity["run_id"],
                "seed": (manifest.get("training") or {}).get("seed"),
                "mask_ap": metrics["coco"]["mask"]["ap"],
                "mask_ap50": metrics["coco"]["mask"]["ap50"],
                "mask_ap75": metrics["coco"]["mask"]["ap75"],
                "union_dice": metrics["operating"]["union_dice"],
                "union_iou": metrics["operating"]["union_iou"],
                "mask_f1_50": metrics["operating"]["mask_f1_50"],
            }
        )
    if not rows or len({row["run_id"] for row in rows}) != len(rows):
        raise ValueError("Supply distinct completed runs.")
    summaries = []
    for name in sorted({row["name"] for row in rows}):
        group = [row for row in rows if row["name"] == name]
        seeds = [row["seed"] for row in group]
        if len(group) > 1 and (None in seeds or len(set(seeds)) != len(seeds)):
            raise ValueError(
                f"Model {name!r} needs distinct recorded training seeds before averaging."
            )
        summaries.append(
            {
                "name": name,
                "runs": len(group),
                "metrics": {
                    metric: {
                        "mean": float(np.mean([row[metric] for row in group])),
                        "std": (
                            float(np.std([row[metric] for row in group], ddof=1))
                            if len(group) > 1
                            else None
                        ),
                    }
                    for metric in (
                        "mask_ap",
                        "mask_ap50",
                        "mask_ap75",
                        "union_dice",
                        "union_iou",
                        "mask_f1_50",
                    )
                    if all(row[metric] is not None for row in group)
                },
            }
        )
    result = {"protocol": protocol, "runs": rows, "summary": summaries}
    write_json(output, result)
    return result
