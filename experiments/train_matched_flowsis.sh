#!/usr/bin/env bash
# Sequential development comparison against the copied Wednesday benchmark models.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export NO_ALBUMENTATIONS_UPDATE=1
python_bin=${PYTHON_BIN:-/home/pricyspark/miniforge3/envs/flowsis/bin/python}
source=${SOURCE_DATASET:-../flowsis-data/exports/combined-sections}
data_root=${SOURCE_DATA_ROOT:-../flowsis-data/data}
yolo_bundle=outputs/benchmarks/full-shared-20261209-182859-akPDEa-share
dfine_bundle=outputs/benchmarks/full-shared-20261209-182859-akPDEa-dfine-share
prepared=$PWD/outputs/benchmarks/matched-flowsis-data-f5ff0cb24f2a
mkdir -p outputs/overnight
run_dir=$(mktemp -d "$PWD/outputs/overnight/matched-flowsis-$(date +%Y%m%d-%H%M%S)-XXXXXX")
echo "Run directory: $run_dir"
echo "$run_dir" > outputs/overnight/latest-matched-flowsis.txt
exec > >(tee -a "$run_dir/launch.log") 2>&1
trap 'status=$?; echo "Stopped (exit $status) at line $LINENO. Logs: $run_dir"; exit "$status"' ERR
export MPLCONFIGDIR="$run_dir/matplotlib"
export YOLO_CONFIG_DIR="$run_dir/yolo-settings"

"$python_bin" - "$yolo_bundle" "$dfine_bundle" <<'PY'
import sys
from pathlib import Path
import torch

yolo, dfine = map(Path, sys.argv[1:])
for filename in ('manifest.json', 'train.json', 'validation.json', 'test.json'):
    if (yolo / 'dataset' / filename).read_bytes() != (dfine / 'dataset' / filename).read_bytes():
        raise ValueError(f'Copied baseline datasets disagree: {filename}')
for bundle, backend in ((yolo, 'yolo'), (dfine, 'dfine-seg')):
    if not (bundle / backend / 'training/best.pt').is_file():
        raise FileNotFoundError(f'Missing {backend} best checkpoint')
if not torch.cuda.is_available():
    raise RuntimeError('CUDA unavailable in the FlowSIS environment.')
print('GPU:', torch.cuda.get_device_name(0), flush=True)
PY

if [[ ! -f "$prepared/preparation.json" ]]; then
    resume=()
    if [[ -d "$prepared" ]]; then resume=(--resume); fi
    "$python_bin" -m experiments.prepare_matched_flowsis \
        --source "$source" --bundle "$yolo_bundle" --data-root "$data_root" \
        --output "$prepared" "${resume[@]}"
fi
ln -s "$prepared" "$run_dir/data"
"$python_bin" - "$prepared" "$yolo_bundle" <<'PY'
import json
import sys
from pathlib import Path
from flowsis.benchmarks.data import BenchmarkDataset

root = Path(sys.argv[1])
dataset = BenchmarkDataset(root / 'snapshot')
reference = BenchmarkDataset(Path(sys.argv[2]) / 'dataset', verify=False)
report = json.loads((root / 'preparation.json').read_text())
if report['dataset_id'] != dataset.dataset_id or dataset.dataset_id != reference.dataset_id:
    raise ValueError('Prepared training data and benchmark snapshot disagree.')
print('Verified exact benchmark snapshot:', dataset.dataset_id, flush=True)
PY

echo 'Preparing isolated inference environment for both copied baseline checkpoints.'
baseline_env="$PWD/outputs/benchmarks/matched-baseline-env"
if [[ ! -f "$baseline_env/pyvenv.cfg" ]]; then
    "$python_bin" -m venv "$baseline_env"
fi
baseline_python="$baseline_env/bin/python"
"$baseline_python" - <<'PY'
import site
import sys
from pathlib import Path

config = Path(sys.prefix) / 'pyvenv.cfg'
settings = dict(line.split('=', 1) for line in config.read_text().splitlines() if '=' in line)
settings = {key.strip(): value.strip().lower() for key, value in settings.items()}
if settings.get('include-system-site-packages') != 'false' or site.ENABLE_USER_SITE:
    raise RuntimeError(f'Baseline environment must not inherit FlowSIS packages: {sys.prefix}')
print('Verified standalone baseline environment:', sys.prefix, flush=True)
PY
"$baseline_python" -m pip install --disable-pip-version-check \
    -r experiments/matched-baseline-requirements.txt
"$baseline_python" -m pip check
"$baseline_python" -m pip freeze > "$run_dir/baseline-packages.txt"
for backend in yolo dfine-seg; do
    bundle=$yolo_bundle
    if [[ $backend == dfine-seg ]]; then bundle=$dfine_bundle; fi
    "$baseline_python" -u -m experiments.compare_matched_flowsis \
        --root "$run_dir" --backend "$backend" \
        --checkpoint "$bundle/$backend/training/best.pt" --preflight
done

echo 'Checking fresh FlowSIS detector/base training recipe.'
"$python_bin" -m experiments.run_overnight \
    --dataset-path "$prepared/training-data" --require-temporal --dry-run \
    > "$run_dir/preflight.log" 2>&1
"$python_bin" -m experiments.run_overnight \
    --dataset-path "$prepared/training-data" --require-temporal --data-smoke-only \
    > "$run_dir/data-smoke.log" 2>&1

if [[ ${PREFLIGHT_ONLY:-0} == 1 ]]; then
    echo "All startup checks passed. No training requested. Logs: $run_dir"
    exit 0
fi

echo 'Training fresh medium D-FINE detector, then FlowSIS base mask head.'
"$python_bin" -u -m experiments.run_overnight \
    --dataset-path "$prepared/training-data" --output-dir "$run_dir/training" \
    --skip-temporal --skip-control \
    --detector dfine --detector-epochs "${DETECTOR_EPOCHS:-20}" \
    --base-epochs "${BASE_EPOCHS:-10}" --image-size 640 \
    --device cuda:0 --seed 42 --num-workers "${NUM_WORKERS:-4}" \
    > "$run_dir/base-training.log" 2>&1

base="$run_dir/training/base/overlap25/best"
echo 'Training fresh ungated temporal refiner with the base frozen.'
"$python_bin" -u -m flowsis.cli.train.train_temporal \
    --dataset-path "$prepared/training-data" --base-model "$base" \
    --output-dir "$run_dir/temporal" --device cuda:0 --image-size 640 \
    --flow-model raft_small --flow-checkpoint things \
    --epochs "${TEMPORAL_EPOCHS:-8}" --batches-per-epoch 75 --validation-batches 40 \
    --batch-size 1 --num-workers "${NUM_WORKERS:-4}" \
    --min-clip-length 4 --max-clip-length 8 \
    --strides 1 2 3 --stride-weights 0.7 0.2 0.1 \
    --runtime-observation-scores \
    --observation-drop-probability 0.10 --observation-swap-probability 0.10 \
    --warp-corruption-probability 0.10 --stress-validation --seed 42 \
    > "$run_dir/temporal-training.log" 2>&1

echo 'Evaluating refined-mask fallback on every validation video interval.'
"$python_bin" -u -m flowsis.cli.eval.evaluate_temporal \
    --dataset-path "$prepared/training-data" --base-model "$base" \
    --temporal-model "$run_dir/temporal/temporal-best.pt" \
    --output-dir "$run_dir/temporal-validation" --device cuda:0 --image-size 640 \
    --flow-model raft_small --flow-checkpoint things \
    --split validation --all-frames --clip-length 0 --mode runtime \
    --base-fallback --stale-base-fallback --fallback-mask refined \
    > "$run_dir/temporal-evaluation.log" 2>&1

echo 'Scoring FlowSIS base, YOLO and D-FINE with the shared COCO evaluator.'
"$python_bin" -u -m experiments.compare_matched_flowsis \
    --root "$run_dir" --backend flowsis --checkpoint "$base" \
    > "$run_dir/flowsis-score.log" 2>&1
for backend in yolo dfine-seg; do
    bundle=$yolo_bundle
    if [[ $backend == dfine-seg ]]; then bundle=$dfine_bundle; fi
    echo "Scoring $backend: shared COCO metrics and paired video Dice."
    "$baseline_python" -u -m experiments.compare_matched_flowsis \
        --root "$run_dir" --backend "$backend" \
        --checkpoint "$bundle/$backend/training/best.pt" \
        > "$run_dir/$backend-score.log" 2>&1
done
"$python_bin" -m experiments.compare_matched_flowsis --root "$run_dir" --report
touch "$run_dir/COMPLETED"
echo "Completed. Comparison: $run_dir/COMPARISON.md"
