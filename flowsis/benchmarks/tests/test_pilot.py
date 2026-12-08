"""Pilot orchestration regression checks, with Codex assistance."""

import json
from pathlib import Path

import pytest

from experiments import pilot_benchmark
from flowsis.benchmarks import runner, training


def test_pilot_times_training_and_uses_selected_weights(
    tmp_path, source_dataset, monkeypatch
):
    source = source_dataset(tmp_path / "source")
    initial = tmp_path / "initial.pt"
    initial.write_bytes(b"initial")
    output = tmp_path / "pilot"
    output.mkdir()  # A failed preparation can leave an empty output directory.
    calls = []

    def train(config, resume):
        assert config["model"]["checkpoint"] == str(initial)
        assert not resume
        root = Path(config["training"]["output_dir"])
        root.mkdir()
        (root / "epochs.jsonl").write_text('{"epoch": 1, "mask_ap": 0.3}\n')
        return {"checkpoint": str(root / "best.pt")}

    def predict(config, split):
        calls.append(split)
        assert config["model"]["checkpoint"].endswith("training/best.pt")

    monkeypatch.setattr(training, "train", train)
    monkeypatch.setattr(runner, "predict", predict)
    monkeypatch.setattr(runner, "calibrate", lambda _: None)
    monkeypatch.setattr(
        runner, "evaluate", lambda *args: {"coco": {"mask": {"ap": 0.3}}}
    )
    monkeypatch.setattr(
        runner,
        "profile",
        lambda *args, **kwargs: {
            "images_per_second": 2.0,
            "peak_cuda_allocated_bytes": None,
        },
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "pilot",
            "--source",
            str(source),
            "--output",
            str(output),
            "--checkpoint",
            str(initial),
            "--device",
            "cpu",
            "--split-by",
            "sample",
        ],
    )
    pilot_benchmark.main()
    report = json.loads((output / "pilot.json").read_text())
    assert calls == ["validation"]
    assert report["validation_mask_ap"] == 0.3
    assert report["timings"]["train_and_epoch_validation_seconds"] >= 0
    manifest = json.loads((output / "dataset/manifest.json").read_text())
    assert manifest["split_grouping"] == "sample"


def test_pilot_rejects_train_only_export_before_writing(
    tmp_path, source_dataset, monkeypatch
):
    from datasets import DatasetDict, load_from_disk

    source = source_dataset(tmp_path / "source")
    DatasetDict(train=load_from_disk(source)["train"]).save_to_disk(
        tmp_path / "train-only"
    )
    output = tmp_path / "pilot"
    monkeypatch.setattr(
        "sys.argv",
        ["pilot", "--source", str(tmp_path / "train-only"), "--output", str(output)],
    )
    with pytest.raises(ValueError, match="nonempty train, validation, and test"):
        pilot_benchmark.main()
    assert not output.exists()
