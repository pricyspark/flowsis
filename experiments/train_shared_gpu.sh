#!/usr/bin/env bash
# Full-dataset medium-model training, prepared with Codex assistance.
# Run from the repository root in the benchmark environment.
set -euo pipefail

dataset=${1:?Usage: bash experiments/train_shared_gpu.sh DATASET YOLO_MEDIUM_WEIGHTS DFINE_MEDIUM_WEIGHTS [GPU_INDEX] [EPOCHS]}
yolo_weights=${2:?Provide yolo26m-seg.pt}
dfine_weights=${3:?Provide dfine_seg_m_coco.pt}
gpu=${4:-1}
epochs=${5:-100}
python_bin=${PYTHON_BIN:-python}
# Reserve a unique directory before imports create Matplotlib/Ultralytics settings.
mkdir -p "$PWD/outputs/benchmarks"
output=$(mktemp -d "$PWD/outputs/benchmarks/full-shared-$(date +%Y%m%d-%H%M%S)-XXXXXX")
echo "Preparing full training run. Results: $output"
export CUDA_VISIBLE_DEVICES="$gpu"
export NO_ALBUMENTATIONS_UPDATE=1
export MPLCONFIGDIR="$output/matplotlib"
export YOLO_CONFIG_DIR="$output/yolo-settings"

"$python_bin" - "$dataset" "$yolo_weights" "$dfine_weights" "$output" "$epochs" <<'PY'
import json
import sys
from pathlib import Path

import torch
from ultralytics import YOLO
from dfine_seg.api.ckpt import load_and_describe
from experiments.benchmark_preflight import write_config
from flowsis.benchmarks.data import BenchmarkDataset

source, yolo, dfine, output = [Path(value).resolve() for value in sys.argv[1:5]]
epochs = int(sys.argv[5])
if epochs < 1:
    raise ValueError('Epochs must be positive.')
if not torch.cuda.is_available():
    raise RuntimeError('CUDA is unavailable on the selected GPU.')
if not yolo.is_file() or not dfine.is_file():
    raise FileNotFoundError('Provide the original local medium pretrained weights.')
dataset = BenchmarkDataset(source)
if dataset.manifest['dataset_version'] == 'preflight-small-set-s42':
    raise ValueError('Use the full prepared snapshot, not a small-set/colocation subset.')
model = YOLO(str(yolo), task='segment')
if model.model.yaml.get('scale') != 'm':
    raise ValueError('Expected medium YOLO segmentation weights.')
del model
state, info = load_and_describe(dfine)
if info['model_name'] != 'm' or info['task'] != 'segment':
    raise ValueError('Expected medium D-FINE instance segmentation weights.')
del state
for backend, weights, name in (
    ('yolo', yolo, 'YOLO26m-seg'), ('dfine-seg', dfine, 'D-FINE-seg-M'),
):
    path = write_config(source, output / backend, backend, weights, small=False)
    config = json.loads(path.read_text())
    config['model']['name'] = name
    config['training']['epochs'] = epochs
    config['training'].pop('max_minutes', None)
    path.write_text(json.dumps(config, indent=2) + '\n')
print('GPU:', torch.cuda.get_device_name(0), flush=True)
print('Full dataset:', source, flush=True)
print('Split policy:', dataset.manifest['split_grouping'], flush=True)
print('Results:', output, flush=True)
print('Epoch target:', epochs, '; no wall-clock limit', flush=True)
PY

echo "Starting both medium training jobs on physical GPU $gpu."
"$python_bin" -u -m flowsis.benchmarks train \
  --config "$output/yolo/train.json" > "$output/yolo.log" 2>&1 &
yolo_pid=$!
"$python_bin" -u -m flowsis.benchmarks train \
  --config "$output/dfine-seg/train.json" > "$output/dfine-seg.log" 2>&1 &
dfine_pid=$!
echo "YOLO PID: $yolo_pid; D-FINE PID: $dfine_pid"
echo "Training progress: $output/{yolo,dfine-seg}/training/native.log"

# Wait for both, even if one fails. Keep inference profiling free of competing jobs.
yolo_status=0
dfine_status=0
wait "$yolo_pid" || yolo_status=$?
wait "$dfine_pid" || dfine_status=$?
printf 'YOLO training exit: %s\nD-FINE training exit: %s\n' "$yolo_status" "$dfine_status"
failed=0
for backend in yolo dfine-seg; do
  status=$yolo_status
  if [[ "$backend" == dfine-seg ]]; then status=$dfine_status; fi
  if [[ "$status" != 0 ]]; then
    echo "$backend training failed; inspect $output/$backend.log and training logs."
    failed=1
    continue
  fi
  echo "Scoring and profiling $backend on validation."
  if ! "$python_bin" -u -m experiments.benchmark_preflight --stage score \
    --config "$output/$backend/train.json" --output "$output" \
    > "$output/$backend-score.log" 2>&1; then
    echo "$backend scoring failed; inspect $output/$backend-score.log."
    failed=1
  fi
done
echo "Finished. Results: $output/{yolo,dfine-seg}/summary.json"
echo "Test evaluation was not run."
exit "$failed"
