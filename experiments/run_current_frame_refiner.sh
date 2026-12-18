#!/usr/bin/env bash
# Paired history ablation with a frozen base and shared runtime selection.
set -euo pipefail

eval_only=0
if [[ ${1:-} == --eval-only ]]; then
    eval_only=1
    shift
fi
if [[ $# -ne 3 ]]; then
    echo "Usage: bash experiments/run_current_frame_refiner.sh [--eval-only] DATASET BASE_CHECKPOINT OUTPUT_DIR" >&2
    exit 2
fi
dataset=$1
base=$2
out=$3
if [[ $eval_only == 1 ]]; then
    for arm in current recurrent; do
        if [[ ! -f "$out/$arm/temporal-best.pt" ]]; then
            echo "Missing trained checkpoint: $out/$arm/temporal-best.pt" >&2
            exit 2
        fi
    done
else
    mkdir -p -- "$(dirname -- "$out")"
    mkdir -- "$out"
fi

python_bin=${PYTHON:-python}
common=(--base-model "$base" --device "${DEVICE:-cuda:0}" --image-size "${IMAGE_SIZE:-640}"
        --flow-model raft_small --flow-checkpoint "${FLOW_CHECKPOINT:-things}")
train=(--dataset-path "$dataset" --epochs "${EPOCHS:-8}"
       --batches-per-epoch "${BATCHES_PER_EPOCH:-75}" --validation-batches "${VALIDATION_BATCHES:-40}"
       --batch-size 1 --num-workers "${NUM_WORKERS:-4}" --seed "${SEED:-42}"
       --min-clip-length "${MIN_CLIP_LENGTH:-4}" --max-clip-length "${MAX_CLIP_LENGTH:-8}"
       --strides 1 2 3 --stride-weights 0.7 0.2 0.1 --runtime-observation-scores
       --observation-drop-probability 0.10 --observation-swap-probability 0.10
       --warp-corruption-probability 0.10 --stress-validation)
evaluation=(--dataset-path "${EVAL_DATASET:-$dataset}" --split validation
            --all-frames --clip-length 0 --base-fallback --stale-base-fallback
            --fallback-mask refined --oracle-observed-only --measure-latency)
if [[ -n ${EVAL_MAX_VIDEOS:-} ]]; then evaluation+=(--max-videos "$EVAL_MAX_VIDEOS"); fi
if [[ -n ${EVAL_MAX_FRAMES_PER_VIDEO:-} ]]; then
    evaluation+=(--max-frames-per-video "$EVAL_MAX_FRAMES_PER_VIDEO")
fi

run() {
    local log=$1
    shift
    printf '%q ' "$@" | tee -a "$log"
    printf '\n' | tee -a "$log"
    "$@" 2>&1 | tee -a "$log"
}

if [[ $eval_only == 0 ]]; then
    for arm in current recurrent; do
        flags=()
        if [[ $arm == current ]]; then flags+=(--current-frame-only); fi
        run "$out/train-$arm.log" "$python_bin" -u -m flowsis.cli.train.train_temporal \
            "${common[@]}" "${train[@]}" "${flags[@]}" --output-dir "$out/$arm"
    done
fi

for arm in identity current recurrent; do
    mode=both
    checkpoint="$out/$arm/temporal-best.pt"
    flags=()
    if [[ $arm == identity ]]; then
        mode=runtime
        checkpoint="$out/recurrent/temporal-best.pt"
        flags+=(--identity-refinement)
    fi
    run "$out/eval-$arm.log" "$python_bin" -u -m flowsis.cli.eval.evaluate_temporal \
        "${common[@]}" "${evaluation[@]}" "${flags[@]}" --mode "$mode" \
        --temporal-model "$checkpoint" --output-dir "$out/eval-$arm"
done

"$python_bin" -m experiments.current_frame_report "$out"
