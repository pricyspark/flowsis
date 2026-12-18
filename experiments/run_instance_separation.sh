#!/usr/bin/env bash
# Matched four-epoch controls for neighbor repulsion and spatial mask decoding.
set -euo pipefail

if [[ $# -lt 4 ]]; then
    echo "Usage: bash experiments/run_instance_separation.sh DATASET BASE_CHECKPOINT CONTINUED_RUN OUTPUT_DIR [ARM ...]" >&2
    exit 2
fi

dataset=$1
base=$2
continued=$3
out=$4
shift 4
arms=("$@")
if [[ ${#arms[@]} -eq 0 ]]; then arms=(repulsion relative); fi
for arm in "${arms[@]}"; do
    case "$arm" in
        continued|repulsion|relative|competitor|relative-repulsion|competitor-repulsion) ;;
        *) echo "Unknown separation arm: $arm" >&2; exit 2 ;;
    esac
done
if [[ " ${arms[*]} " == *" continued "* && ${arms[0]} != continued ]]; then
    echo "Train the seeded continuation as the first arm when requested." >&2
    exit 2
fi
python_bin=${PYTHON:-python}
common=(--device "${DEVICE:-cuda:0}" --seed "${SEED:-42}" --num-workers "${NUM_WORKERS:-4}"
        --no-detector-amp --detection-threshold 0.5 --mask-threshold 0.5)
train=(--dataset-path "$dataset" --init-base "$base" --train-stages head:4
       --batch-size 2 --head-lr 5e-5 --predicted-text-only
       --scheduler-type constant_with_warmup --warmup-ratio 0.05
       --overlap-p 0.25 --video-fraction 0.5)
evaluation=(--dataset-path "$dataset" --split validation --batch-size 1 --no-amp
            --by-capture --measure-latency --instance-diagnostics --accepted-ap-only)

# Compare all training args against the saved manifest, including parser defaults.
validate_completed() {
    local directory=$1
    shift
    "$python_bin" - "$directory" "$continued" "$@" <<'PY'
import json
import sys
from pathlib import Path
from flowsis.base_checkpoint import load_base_checkpoint
from flowsis.cli.train.train_base import parse_args

directory = Path(sys.argv[1])
reference = Path(sys.argv[2])
sys.argv = [sys.argv[0], *sys.argv[3:]]
expected = vars(parse_args())
manifest = json.loads((directory / "run_config.json").read_text())
reference_manifest = json.loads((reference / "run_config.json").read_text())
actual = manifest["training_args"]
actual.setdefault("neighbor_repulsion_weight", 0.0)
actual.setdefault("seeded_augmentations", False)
for key in ("dataset_path", "init_base"):
    actual[key] = Path(actual[key]).resolve()
    expected[key] = Path(expected[key]).resolve()
for key, value in expected.items():
    if key != "output_dir" and actual.get(key) != value:
        raise SystemExit(f"{directory}: mismatched {key}: {actual.get(key)!r} != {value!r}")
epochs = [
    entry for line in (directory / "training_log.jsonl").read_text().splitlines()
    if (entry := json.loads(line)).get("event") == "epoch"
]
if (
    [entry["epoch"] for entry in epochs] != [1, 2, 3, 4]
    or epochs[-1]["global_step"] != manifest["resolved"]["total_steps"]
    or manifest["resolved"]["total_steps"] != reference_manifest["resolved"]["total_steps"]
    or not all((directory / tag / "base.pt").is_file() for tag in ("best", "final"))
):
    raise SystemExit(f"Incomplete four-epoch control: {directory}")
if expected["head_expansion"] in ("relative", "competitor"):
    config = load_base_checkpoint(directory / "best")[0].head_config
    context = "own" if expected["head_expansion"] == "relative" else "competitor"
    if config.get("relative_mask_context") != context:
        raise SystemExit(f"{directory}: checkpoint has different spatial context.")
PY
}

validate_completed "$continued" "${common[@]}" "${train[@]}"
if ! cmp -s "$base/model.safetensors" "$continued/best/model.safetensors"; then
    echo "The continuation and foundation detector weights differ." >&2
    exit 1
fi
if [[ $(realpath -m "$out") == "$(realpath -m "$(dirname "$continued")")" || 
      $(realpath -m "$out") == "$(realpath -m "$continued")" ]]; then
    echo "Choose a separate experiment output directory." >&2
    exit 2
fi
mkdir -p -- "$out"

run() {
    local log=$1
    shift
    printf '%q ' "$@" | tee "$log"
    printf '\n' | tee -a "$log"
    "$@" 2>&1 | tee -a "$log"
}

evaluate() {
    local arm=$1 model=$2
    run "$out/eval-$arm.log" "$python_bin" -u -m flowsis.cli.eval.evaluate_base \
        "${common[@]}" "${evaluation[@]}" \
        --model-path "$model" --output-path "$out/$arm.json"
}

evaluate original "$base"
reference_arm=continued
if [[ ${arms[0]} == continued ]]; then reference_arm=historical-continued; fi
evaluate "$reference_arm" "$continued/best"
if [[ -f "$(dirname "$continued")/continued.json" ]]; then
    "$python_bin" - "$(dirname "$continued")/continued.json" "$out/$reference_arm.json" <<'PY'
import json
import sys
from pathlib import Path

previous, current = (json.loads(Path(path).read_text()) for path in sys.argv[1:])
if previous["evaluation"]["dataset_fingerprint"] != current["evaluation"]["dataset_fingerprint"]:
    raise SystemExit("The validation split differs from the original continuation evaluation.")
PY
fi

completed=(original "$reference_arm")
for arm in "${arms[@]}"; do
    flags=(--seeded-augmentations)
    case "$arm" in
        relative|relative-repulsion) flags+=(--head-expansion relative) ;;
        competitor|competitor-repulsion) flags+=(--head-expansion competitor) ;;
    esac
    if [[ $arm == repulsion || $arm == *-repulsion ]]; then
        flags+=(--neighbor-repulsion-weight 0.25)
    fi
    if [[ -d "$out/$arm" ]]; then
        # Reuse only a verified completed arm. Preserve partial runs for inspection.
        validate_completed "$out/$arm" "${common[@]}" "${train[@]}" "${flags[@]}"
    else
        run "$out/train-$arm.log" "$python_bin" -u -m flowsis.cli.train.train_base \
            "${common[@]}" "${train[@]}" "${flags[@]}" --output-dir "$out/$arm"
        validate_completed "$out/$arm" "${common[@]}" "${train[@]}" "${flags[@]}"
    fi
    if ! cmp -s "$base/model.safetensors" "$out/$arm/best/model.safetensors"; then
        echo "$arm changed the frozen detector weights." >&2
        exit 1
    fi
    evaluate "$arm" "$out/$arm/best"
    completed+=("$arm")
    "$python_bin" -m experiments.base_head_capacity_report "$out" \
        --arms "${completed[@]}"
done
