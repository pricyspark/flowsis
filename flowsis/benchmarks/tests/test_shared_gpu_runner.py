"""Shared-GPU shell orchestration checks, prepared with Codex assistance."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import ModuleType, SimpleNamespace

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
    assert output.is_dir(), 'Reserve the output before backend imports'
    Path(os.environ['YOLO_CONFIG_DIR']).mkdir(parents=True)
    Path(os.environ['MPLCONFIGDIR']).mkdir(parents=True)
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


def test_shared_setup_accepts_settings_created_by_backend_imports(
    tmp_path, monkeypatch
):
    """Execute the real setup code with GPU dependencies stubbed, not its logic."""
    from flowsis.benchmarks import data

    script = Path(__file__).resolve().parents[3] / "experiments/train_shared_gpu.sh"
    setup = script.read_text().split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    output = tmp_path / "reserved-run"
    # These directories reproduce import side effects that previously caused failure.
    for name in ("yolo-settings", "matplotlib"):
        (output / name).mkdir(parents=True)
    yolo, dfine = tmp_path / "yolo.pt", tmp_path / "dfine.pt"
    yolo.touch()
    dfine.touch()
    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(
        is_available=lambda: True, get_device_name=lambda _: "Test GPU"
    )
    ultralytics = ModuleType("ultralytics")
    ultralytics.YOLO = lambda *args, **kwargs: SimpleNamespace(
        model=SimpleNamespace(yaml={"scale": "m"})
    )
    ckpt = ModuleType("dfine_seg.api.ckpt")
    ckpt.load_and_describe = lambda _: ({}, {"model_name": "m", "task": "segment"})
    for name, module in (
        ("torch", torch),
        ("ultralytics", ultralytics),
        ("dfine_seg", ModuleType("dfine_seg")),
        ("dfine_seg.api", ModuleType("dfine_seg.api")),
        ("dfine_seg.api.ckpt", ckpt),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(
        data,
        "BenchmarkDataset",
        lambda _: SimpleNamespace(
            manifest={
                "dataset_version": "full",
                "split_grouping": "section",
            }
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["-", str(tmp_path / "dataset"), str(yolo), str(dfine), str(output), "100"],
    )
    exec(compile(setup, str(script), "exec"), {"__name__": "__main__"})
    for backend in ("yolo", "dfine-seg"):
        config = json.loads((output / backend / "train.json").read_text())
        assert config["training"]["epochs"] == 100
        assert "max_minutes" not in config["training"]
        assert config["model"]["device"] == "cuda:0"
    assert (output / "yolo-settings").is_dir()
    assert (output / "matplotlib").is_dir()
