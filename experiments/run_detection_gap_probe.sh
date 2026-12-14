#!/usr/bin/env bash
# Compare current-only and recurrent masks under paired observation drops.
set -euo pipefail

if [[ $# -ne 5 ]]; then
    echo "Usage: bash experiments/run_detection_gap_probe.sh DATASET BASE CURRENT RECURRENT NEW_OUTPUT_DIR" >&2
    exit 2
fi

dataset=$1
base=$2
current=$3
recurrent=$4
out=$5
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"

python_bin=${PYTHON:-python}
common=(--dataset-path "$dataset" --base-model "$base" --temporal-model "$recurrent"
        --probe-current-frame-model "$current" --device "${DEVICE:-cuda:0}"
        --image-size "${IMAGE_SIZE:-640}" --flow-model raft_small
        --flow-checkpoint "${FLOW_CHECKPOINT:-things}" --split validation
        --all-frames --clip-length 24 --state-reset-probe drop --probe-window-gap 10)
if [[ -n ${EVAL_MAX_VIDEOS:-} ]]; then common+=(--max-videos "$EVAL_MAX_VIDEOS"); fi
if [[ -n ${EVAL_MAX_FRAMES_PER_VIDEO:-} ]]; then
    common+=(--max-frames-per-video "$EVAL_MAX_FRAMES_PER_VIDEO")
fi

for gap in 2 5 10; do
    command=("$python_bin" -u -m flowsis.cli.eval.evaluate_temporal
             "${common[@]}" --probe-gap "$gap" --output-dir "$out/gap-$gap")
    printf '%q ' "${command[@]}" | tee "$out/gap-$gap.log"
    printf '\n' | tee -a "$out/gap-$gap.log"
    "${command[@]}" 2>&1 | tee -a "$out/gap-$gap.log"
done

"$python_bin" - "$out" <<'PY'
import csv
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
reports = {}
cohort = None
for gap in (2, 5, 10):
    directory = out / f"gap-{gap}"
    with (directory / "probe_frames.csv").open(newline="") as handle:
        starts = {
            (row["video_id"], row["clip_start"], row["track_id"], row["frame_index"])
            for row in csv.DictReader(handle)
            if row["phase"] == "corruption" and row["offset"] == "0"
        }
    if cohort is not None and starts != cohort:
        raise ValueError(f"The {gap}-frame probe used a different cohort.")
    cohort = starts
    report = json.loads((directory / "probe_summary.json").read_text())
    reports[gap] = {
        "events": report["events"],
        "videos": report["videos"],
        "during_gap": report["corruption"],
        "first_recovery_frame": report["recovery_by_offset"].get("0"),
        "first_five_recovery_frames": report["recovery"],
    }
text = json.dumps(reports, indent=2) + "\n"
(out / "comparison.json").write_text(text)
print(text, end="")
PY
