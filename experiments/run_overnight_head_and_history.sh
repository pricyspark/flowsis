#!/usr/bin/env bash
# Run the detection-gap diagnostic and two seed replications on one GPU.
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: bash experiments/run_overnight_head_and_history.sh NEW_OUTPUT_DIR" >&2
    exit 2
fi

out=$1
dataset=${DATASET:-outputs/benchmarks/matched-flowsis-data-f5ff0cb24f2a/training-data}
base=${BASE_CHECKPOINT:-outputs/overnight/matched-flowsis-20261212-143833-cIyd5u/training/base/overlap25/best}
history=${HISTORY_RUN:-outputs/experiments/current-frame-refiner-seed42}
current="$history/current/temporal-best.pt"
recurrent="$history/recurrent/temporal-best.pt"
capacity_seed42=${CAPACITY_SEED42_RUN:-"$out/base-head-capacity-seed42"}
if [[ -n ${CAPACITY_SEED42_RUN:-} && ! -f "$capacity_seed42/comparison.json" ]]; then
    echo "CAPACITY_SEED42_RUN must contain a completed comparison.json." >&2
    exit 2
fi
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"

bash experiments/run_detection_gap_probe.sh "${EVAL_DATASET:-$dataset}" \
    "$base" "$current" "$recurrent" "$out/detection-gaps-seed42"

if [[ -z ${CAPACITY_SEED42_RUN:-} ]]; then
    SEED=42 EPOCHS="${CAPACITY_EPOCHS:-4}" bash experiments/run_base_head_capacity.sh \
        "$dataset" "$base" "$current" "$capacity_seed42"
fi

SEED=43 EPOCHS="${CAPACITY_EPOCHS:-4}" bash experiments/run_base_head_capacity.sh \
    "$dataset" "$base" "$current" "$out/base-head-capacity-seed43"
SEED=43 EPOCHS="${TEMPORAL_EPOCHS:-8}" bash experiments/run_current_frame_refiner.sh \
    "$dataset" "$base" "$out/current-frame-refiner-seed43"

printf '%s\n' "Detection gaps: $out/detection-gaps-seed42/comparison.json" \
    "Capacity seed 42: $capacity_seed42/comparison.json" \
    "Capacity seed 43: $out/base-head-capacity-seed43/comparison.json" \
    "History seed 43: $out/current-frame-refiner-seed43/comparison.json" \
    | tee "$out/RESULTS.txt"
