#!/usr/bin/env bash
# GPU sharing diagnostic prepared with Codex assistance. Run from the repo root.
# Experimental development utility for hardware/model sizing; not part of the
# final accuracy benchmark. Generated artifacts stay under ignored outputs/.
set -euo pipefail

dataset=${1:?Usage: bash experiments/test_gpu_colocation.sh DATASET YOLO_MEDIUM_WEIGHTS DFINE_MEDIUM_WEIGHTS [GPU_INDEX]}
yolo_weights=${2:?Provide yolo26m-seg.pt}
dfine_weights=${3:?Provide dfine_seg_m_coco.pt}
gpu=${4:-1}
python_bin=${PYTHON_BIN:-python}
output="$PWD/outputs/benchmarks/colocation-$(date +%Y%m%d-%H%M%S)"

command -v nvidia-smi >/dev/null
command -v timeout >/dev/null
test -x /usr/bin/time

"$python_bin" - "$dataset" "$yolo_weights" "$dfine_weights" "$output" "$gpu" <<'PY'
import json
import os
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[5]
import torch
from ultralytics import YOLO
from dfine_seg.api.ckpt import load_and_describe
from experiments.benchmark_preflight import prepare_subset, write_config

if not torch.cuda.is_available():
    raise RuntimeError('CUDA is unavailable on the selected GPU.')
source, yolo, dfine, output = [Path(value).resolve() for value in sys.argv[1:5]]
if not yolo.is_file() or not dfine.is_file():
    raise FileNotFoundError('Provide local medium checkpoints; weights are not downloaded by this test.')
model = YOLO(str(yolo), task='segment')
if model.model.yaml.get('scale') != 'm':
    raise ValueError('The YOLO checkpoint must be the medium segmentation model.')
del model
state, info = load_and_describe(dfine)
if info['model_name'] != 'm' or info['task'] != 'segment':
    raise ValueError('The D-FINE checkpoint must be medium instance segmentation.')
del state
output.mkdir(parents=True, exist_ok=False)
prepare_subset(source, output / 'dataset', train_count=128, validation_count=64, stress=True)
for name, backend, weights in (
    ('yolo-alone', 'yolo', yolo), ('dfine-alone', 'dfine-seg', dfine),
    ('yolo-shared', 'yolo', yolo), ('dfine-shared', 'dfine-seg', dfine),
):
    path = write_config(output / 'dataset', output / name, backend, weights, small=False)
    config = json.loads(path.read_text())
    config['training']['epochs'] = 3
    config['training'].pop('max_minutes', None)
    path.write_text(json.dumps(config, indent=2) + '\n')
print('GPU:', torch.cuda.get_device_name(0))
print('Results:', output)
PY

export NO_ALBUMENTATIONS_UPDATE=1
export MPLCONFIGDIR="$output/matplotlib"
export YOLO_CONFIG_DIR="$output/yolo-settings"

monitor_pid=
cleanup() {
  if [[ -n "$monitor_pid" ]]; then
    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

start_monitor() {
  nvidia-smi -i "$gpu" \
    --query-gpu=timestamp,memory.used,memory.total,utilization.gpu \
    --format=csv,nounits -l 1 > "$output/$1-gpu.csv" &
  monitor_pid=$!
}

run_job() {
  CUDA_VISIBLE_DEVICES="$gpu" timeout --signal=TERM --kill-after=30s 45m \
    /usr/bin/time -f 'elapsed_seconds=%e\nmax_rss_kib=%M\nexit_status=%x' \
    -o "$output/$1-resources.txt" \
    "$python_bin" -u -m flowsis.benchmarks train \
      --config "$output/$1/train.json" > "$output/$1.log" 2>&1
}

echo "Testing YOLO alone on GPU $gpu..."
start_monitor yolo-alone
run_job yolo-alone || echo "YOLO-alone failed; inspect its log."
cleanup
monitor_pid=

echo "Testing D-FINE-seg alone on GPU $gpu..."
start_monitor dfine-alone
run_job dfine-alone || echo "D-FINE-alone failed; inspect its log."
cleanup
monitor_pid=

echo "Testing both models together on GPU $gpu..."
start_monitor shared
run_job yolo-shared &
yolo_pid=$!
run_job dfine-shared &
dfine_pid=$!
wait "$yolo_pid" || echo "Shared YOLO failed; inspect its log."
wait "$dfine_pid" || echo "Shared D-FINE failed; inspect its log."
cleanup
monitor_pid=

"$python_bin" - "$output" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
report = {'note': 'Short subset diagnostic; no accuracy conclusions or final speed benchmarking.'}
for name in ('yolo-alone', 'dfine-alone', 'yolo-shared', 'dfine-shared'):
    resources = {}
    path = root / f'{name}-resources.txt'
    if path.exists():
        for line in path.read_text().splitlines():
            if '=' in line:
                key, value = line.split('=', 1)
                resources[key] = float(value)
    epochs = root / name / 'training/epochs.jsonl'
    resources['completed_epochs'] = len(epochs.read_text().splitlines()) if epochs.exists() else 0
    resources['completed'] = ((root / name / 'training/result.json').exists()
                              and resources.get('exit_status') == 0
                              and resources['completed_epochs'] == 3)
    report[name] = resources
for phase in ('yolo-alone', 'dfine-alone', 'shared'):
    with (root / f'{phase}-gpu.csv').open() as stream:
        rows = [{key.split(' [')[0].strip(): value for key, value in row.items()}
                for row in csv.DictReader(stream, skipinitialspace=True)]
    if rows:
        report[phase + '-gpu'] = {
            'peak_used_mib': max(float(row['memory.used']) for row in rows),
            'total_mib': float(rows[0]['memory.total']),
        }
if all(report[name]['completed'] for name in ('yolo-alone', 'dfine-alone', 'yolo-shared', 'dfine-shared')):
    serial = report['yolo-alone']['elapsed_seconds'] + report['dfine-alone']['elapsed_seconds']
    shared = max(report['yolo-shared']['elapsed_seconds'], report['dfine-shared']['elapsed_seconds'])
    report['pair_wall_clock_speedup'] = serial / shared
    report['note'] += ' Speedup > 1 favors concurrent completion; includes setup and validation.'
(root / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
print('Results:', root)
PY
