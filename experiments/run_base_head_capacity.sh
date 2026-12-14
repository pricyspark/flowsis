#!/usr/bin/env bash
# Compare an integrated mask correction with a widened head and continued training.
set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "Usage: bash experiments/run_base_head_capacity.sh DATASET BASE_CHECKPOINT CURRENT_FRAME_CHECKPOINT NEW_OUTPUT_DIR" >&2
    exit 2
fi

dataset=$1
base=$2
current=$3
out=$4
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"

python_bin=${PYTHON:-python}
common=(--device "${DEVICE:-cuda:0}" --seed "${SEED:-42}" --num-workers "${NUM_WORKERS:-4}"
        --no-detector-amp --detection-threshold 0.5 --mask-threshold 0.5)
train=(--dataset-path "$dataset" --init-base "$base" --train-stages "head:${EPOCHS:-4}"
       --batch-size "${BATCH_SIZE:-2}" --head-lr 5e-5 --predicted-text-only
       --scheduler-type constant_with_warmup --warmup-ratio 0.05
       --overlap-p 0.25 --video-fraction 0.5)
evaluation=(--dataset-path "${EVAL_DATASET:-$dataset}" --split validation --batch-size 1 --no-amp
            --by-capture --measure-latency --instance-diagnostics --accepted-ap-only)
if [[ ${AMP:-1} == 0 ]]; then train+=(--no-amp); fi
if [[ -n ${MAX_STEPS:-} ]]; then train+=(--max-steps "$MAX_STEPS"); fi
if [[ -n ${MAX_VALIDATION_IMAGES:-} ]]; then
    train+=(--max-validation-images "$MAX_VALIDATION_IMAGES")
fi
if [[ -n ${EVAL_MAX_IMAGES:-} ]]; then evaluation+=(--max-images "$EVAL_MAX_IMAGES"); fi

run() {
    local log=$1
    shift
    printf '%q ' "$@" | tee "$log"
    printf '\n' | tee -a "$log"
    "$@" 2>&1 | tee -a "$log"
}

for arm in continued residual wide; do
    flags=()
    if [[ $arm != continued ]]; then flags+=(--head-expansion "$arm"); fi
    run "$out/train-$arm.log" "$python_bin" -u -m flowsis.cli.train.train_base \
        "${common[@]}" "${train[@]}" "${flags[@]}" --output-dir "$out/$arm"
done

for arm in original continued residual wide current; do
    model="$base"
    flags=()
    case "$arm" in
        current) flags+=(--current-frame-refiner "$current") ;;
        continued|residual|wide) model="$out/$arm/best" ;;
    esac
    run "$out/eval-$arm.log" "$python_bin" -u -m flowsis.cli.eval.evaluate_base \
        "${common[@]}" "${evaluation[@]}" "${flags[@]}" \
        --model-path "$model" --output-path "$out/$arm.json"
done

"$python_bin" -m experiments.base_head_capacity_report "$out"
