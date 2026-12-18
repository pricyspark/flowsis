#!/usr/bin/env bash
# Two-seed separation study, including the two interaction arms at seed 42.
set -euo pipefail
if [[ $# -ne 2 ]]; then
    echo "Usage: bash experiments/run_instance_separation_suite.sh DATASET EXPERIMENT_ROOT" >&2
    exit 2
fi

dataset=$1
root=$2
runner=$(dirname -- "$0")/run_instance_separation.sh
base=$root/foundation/base/overlap25/best

SEED=42 bash "$runner" "$dataset" "$base" "$root/capacity-seed42/continued" \
    "$root/separation-seed42" continued repulsion relative competitor
SEED=43 bash "$runner" "$dataset" "$base" "$root/capacity-seed43/continued" \
    "$root/separation-seed43" relative competitor
SEED=42 bash "$runner" "$dataset" "$base" "$root/capacity-seed42/continued" \
    "$root/separation-seed42" continued repulsion relative competitor relative-repulsion competitor-repulsion
