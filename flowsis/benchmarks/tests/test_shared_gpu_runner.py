"""Shared-GPU shell orchestration checks, prepared with Codex assistance."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest


@pytest.mark.parametrize("dfine_fails", [False, True])
def test_shared_runner_waits_for_both_before_scoring(tmp_path, dfine_fails):
    """Mock GPU commands, but execute the actual shell launcher."""
    worker = tmp_path / "worker.py"
    worker.write_text("""
import json, os, sys, time
from pathlib import Path

assert os.environ['CUDA_VISIBLE_DEVICES'] == '1'
log = Path(os.environ['SHARED_RUNNER_TEST_EVENTS'])
def event(kind, backend):
    with log.open('a') as stream:
        stream.write(json.dumps([kind, backend]) + '\\n')

if sys.argv[1] == '-':
    output = Path(sys.argv[5])
    for backend in ('yolo', 'dfine-seg'):
        path = output / backend / 'train.json'
        path.parent.mkdir(parents=True)
        path.write_text('{}')
else:
    config = Path(sys.argv[sys.argv.index('--config') + 1])
    backend = config.parent.name
    if 'train' in sys.argv:
        event('start', backend)
        time.sleep(0.3 if backend == 'yolo' else 0.05)
        event('end', backend)
        if backend == 'dfine-seg' and os.environ['SHARED_RUNNER_TEST_FAIL'] == '1':
            raise SystemExit(3)
    else:
        events = [json.loads(line) for line in log.read_text().splitlines()]
        assert ['end', 'yolo'] in events and ['end', 'dfine-seg'] in events
        event('score', backend)
""")
    wrapper = tmp_path / "python-wrapper"
    wrapper.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(worker))} "$@"\n'
    )
    wrapper.chmod(0o755)
    events = tmp_path / "events.jsonl"
    env = {
        **os.environ,
        "PYTHON_BIN": str(wrapper),
        "SHARED_RUNNER_TEST_EVENTS": str(events),
        "SHARED_RUNNER_TEST_FAIL": "1" if dfine_fails else "0",
    }
    script = Path(__file__).resolve().parents[3] / "experiments/train_shared_gpu.sh"
    result = subprocess.run(
        ["bash", str(script), "dataset", "yolo.pt", "dfine.pt", "1", "100"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == int(dfine_fails), result.stdout + result.stderr
    records = [json.loads(line) for line in events.read_text().splitlines()]
    assert {tuple(row) for row in records[:2]} == {
        ("start", "yolo"),
        ("start", "dfine-seg"),
    }
    assert ["score", "yolo"] in records
    assert (["score", "dfine-seg"] in records) != dfine_fails
