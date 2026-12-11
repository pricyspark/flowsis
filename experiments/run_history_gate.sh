#!/usr/bin/env bash
# Paired scalar history gate comparison.
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: bash experiments/run_history_gate.sh DATASET BASE_CHECKPOINT NEW_OUTPUT_DIR" >&2
    exit 2
fi
dataset=$1
base=$2
out=$3
mkdir -p "$(dirname -- "$out")"
mkdir -- "$out"

python_bin=${PYTHON:-python}
device=${DEVICE:-cuda}
seed=${SEED:-42}
flow_model=${FLOW_MODEL:-raft_small}
flow_checkpoint=${FLOW_CHECKPOINT:-things}
image_size=${IMAGE_SIZE:-640}
common=(--dataset-path "$dataset" --base-model "$base" --device "$device"
        --flow-model "$flow_model" --flow-checkpoint "$flow_checkpoint"
        --image-size "$image_size")
train=(--seed "$seed" --epochs "${EPOCHS:-8}"
       --batches-per-epoch "${BATCHES_PER_EPOCH:-75}"
       --validation-batches "${VALIDATION_BATCHES:-40}"
       --batch-size "${BATCH_SIZE:-1}" --num-workers "${NUM_WORKERS:-4}"
       --min-clip-length 4 --max-clip-length 8 --runtime-observation-scores
       --observation-drop-probability "${DROP_PROBABILITY:-0.10}"
       --observation-swap-probability "${SWAP_PROBABILITY:-0.10}"
       --warp-corruption-probability "${WARP_PROBABILITY:-0.10}"
       --stress-validation)
eval_args=(--split validation --all-frames --clip-length 0)
if [[ -n ${EVAL_MAX_VIDEOS:-} ]]; then eval_args+=(--max-videos "$EVAL_MAX_VIDEOS"); fi
if [[ -n ${EVAL_MAX_FRAMES_PER_VIDEO:-} ]]; then
    eval_args+=(--max-frames-per-video "$EVAL_MAX_FRAMES_PER_VIDEO")
fi
if [[ ${AMP:-0} == 1 ]]; then train+=(--amp); fi

run() {
    local log=$1
    shift
    printf '%q ' "$@" | tee "$log"
    printf '\n' | tee -a "$log"
    "$@" 2>&1 | tee -a "$log"
}

evaluate() {
    local name=$1 variant=$2 mode=$3
    shift 3
    run "$out/eval-$name.log" "$python_bin" -m flowsis.cli.eval.evaluate_temporal \
        "${common[@]}" "${eval_args[@]}" --mode "$mode" \
        --temporal-model "$out/$variant/temporal-best.pt" --output-dir "$out/eval-$name" "$@"
}

for variant in baseline gated; do
    model_flags=()
    if [[ $variant == gated ]]; then model_flags+=(--history-gate); fi
    run "$out/train-$variant.log" "$python_bin" -m flowsis.cli.train.train_temporal \
        "${common[@]}" "${train[@]}" "${model_flags[@]}" --output-dir "$out/$variant"
done
evaluate baseline baseline both
evaluate gated gated both
evaluate bypass gated both --bypass-history-gate
evaluate identity gated runtime --identity-refinement
evaluate fallback baseline runtime --base-fallback --stale-base-fallback

"$python_bin" -m experiments.history_gate_report "$out"
