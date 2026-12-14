#!/usr/bin/env bash
# Train paired mask heads on a shared frozen detector and score both controls.
set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "Usage: bash experiments/run_query_local_masks.sh DATASET DETECTOR TEXT_EMBEDDINGS NEW_OUTPUT_DIR" >&2
    exit 2
fi

dataset=$1
detector=$2
embeddings=$3
out=$4
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"

python_bin=${PYTHON:-python}
common=(--device "${DEVICE:-cuda}" --seed "${SEED:-42}"
        --batch-size "${BATCH_SIZE:-2}" --num-workers "${NUM_WORKERS:-4}"
        --no-detector-amp --detection-threshold 0.5 --mask-threshold 0.5)
if [[ ${AMP:-1} == 0 ]]; then common+=(--no-amp); fi
train=(--dataset-path "$dataset" --detector-model "$detector"
       --text-embeddings-dir "$embeddings" --image-size "${IMAGE_SIZE:-640}"
       --train-stages "head:${EPOCHS:-10}" --head-lr 1e-4
       --scheduler-type constant_with_warmup --warmup-ratio 0.05
       --overlap-p 0.25 --video-fraction 0.5)
if [[ -n ${MAX_STEPS:-} ]]; then train+=(--max-steps "$MAX_STEPS"); fi
if [[ -n ${MAX_VALIDATION_IMAGES:-} ]]; then
    train+=(--max-validation-images "$MAX_VALIDATION_IMAGES")
fi

run() {
    local log=$1
    shift
    printf '%q ' "$@" | tee "$log"
    printf '\n' | tee -a "$log"
    "$@" 2>&1 | tee -a "$log"
}

for variant in baseline query-local; do
    model_flags=()
    if [[ $variant == query-local ]]; then model_flags+=(--query-local-features); fi
    run "$out/train-$variant.log" "$python_bin" -m flowsis.cli.train.train_base \
        "${common[@]}" "${train[@]}" "${model_flags[@]}" --output-dir "$out/$variant"
done

evaluation=(--dataset-path "${EVAL_DATASET:-$dataset}" --split validation
            --model-path "$out/baseline/best" --query-local-model-path "$out/query-local/best"
            --conditions baseline stronger_box_prior)
if [[ -n ${EVAL_MAX_IMAGES:-} ]]; then evaluation+=(--max-images "$EVAL_MAX_IMAGES"); fi
for cohort in multi single; do
    run "$out/eval-$cohort.log" "$python_bin" -m flowsis.cli.eval.ablate_base \
        "${common[@]}" "${evaluation[@]}" "--$cohort-tool-only" \
        --output-path "$out/$cohort-tool.json"
done

if [[ -n ${PROFILE_VIDEO:-} ]]; then
    profile=(--video-source "$PROFILE_VIDEO" --device "${DEVICE:-cuda}"
             --detection-threshold 0.5 --no-detector-amp)
    if [[ ${AMP:-1} == 0 ]]; then profile+=(--no-amp); fi
    for variant in baseline query-local; do
        run "$out/profile-$variant.log" "$python_bin" -m flowsis.cli.eval.profile_base \
            "${profile[@]}" --model-path "$out/$variant/best" \
            --output-json "$out/profile-$variant.json"
    done
fi
