from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from test_benchmarks import benchmark_config
from torch import nn

from flowsis.benchmarks.training import train


def tiny_maskrcnn(**kwargs):
    from torchvision.models.detection import MaskRCNN
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    from torchvision.ops import MultiScaleRoIAlign

    backbone = nn.Sequential(nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.ReLU())
    backbone.out_channels = 8
    return MaskRCNN(
        backbone,
        num_classes=91,
        min_size=24,
        max_size=48,
        rpn_anchor_generator=AnchorGenerator(((4, 8, 16),), ((0.5, 1.0, 2.0),)),
        box_roi_pool=MultiScaleRoIAlign(["0"], 3, 2),
        mask_roi_pool=MultiScaleRoIAlign(["0"], 7, 2),
        rpn_pre_nms_top_n_train=20,
        rpn_post_nms_top_n_train=10,
        rpn_pre_nms_top_n_test=10,
        rpn_post_nms_top_n_test=5,
        box_batch_size_per_image=16,
        box_detections_per_img=5,
    )


def test_maskrcnn_training_resume_restores_optimizer_and_rng(
    tmp_path, prepared, monkeypatch
):
    import torchvision.models.detection

    monkeypatch.setattr(
        torchvision.models.detection, "maskrcnn_resnet50_fpn_v2", tiny_maskrcnn
    )
    torch.set_num_threads(1)
    torch.manual_seed(5)
    checkpoint = tmp_path / "initial.pt"
    torch.save(tiny_maskrcnn().state_dict(), checkpoint)
    config = benchmark_config(tmp_path, prepared)
    config["model"] = {
        "backend": "maskrcnn",
        "checkpoint": str(checkpoint),
        "device": "cpu",
    }
    config["training"] = {
        "output_dir": str(tmp_path / "training"),
        "epochs": 2,
        "batch_size": 2,
        "num_workers": 0,
        "max_minutes": 0.000001,
    }
    result = train(config, resume=False)
    assert Path(result["checkpoint"]).exists()
    first = torch.load(tmp_path / "training/latest.pt", weights_only=True)
    assert first["epoch"] == 1
    assert first["optimizer"]["state"]
    train(config, resume=True)
    resumed = torch.load(tmp_path / "training/latest.pt", weights_only=True)
    assert resumed["epoch"] == 2
    uninterrupted = deepcopy(config)
    uninterrupted["training"]["output_dir"] = str(tmp_path / "uninterrupted")
    uninterrupted["training"].pop("max_minutes")
    train(uninterrupted, resume=False)
    expected = torch.load(tmp_path / "uninterrupted/latest.pt", weights_only=True)
    for key in expected["model"]:
        torch.testing.assert_close(
            resumed["model"][key], expected["model"][key], rtol=0, atol=0
        )
    config["training"]["seed"] = 999
    with pytest.raises(ValueError, match="configuration changed"):
        train(config, resume=True)


def test_dfine_resume_is_rejected_before_starting_training(tmp_path, prepared):
    config = benchmark_config(tmp_path, prepared)
    config["model"]["backend"] = "dfine-seg"
    config["training"] = {"output_dir": str(tmp_path / "training")}
    with pytest.raises(ValueError, match="does not support"):
        train(config, resume=True)


def test_transformers_training_and_full_image_adapter(tmp_path, prepared):
    from transformers import (
        Mask2FormerConfig,
        Mask2FormerForUniversalSegmentation,
        Mask2FormerImageProcessor,
        SwinConfig,
    )

    from flowsis.benchmarks.adapters import load_adapter
    from flowsis.benchmarks.runner import collect_predictions, profile

    torch.set_num_threads(1)
    source = tmp_path / "initial-hf"
    backbone = SwinConfig(
        embed_dim=8,
        depths=[1, 1, 1, 1],
        num_heads=[1, 2, 4, 8],
        window_size=2,
        out_features=["stage1", "stage2", "stage3", "stage4"],
    )
    model_config = Mask2FormerConfig(
        backbone_config=backbone.to_dict(),
        feature_size=32,
        mask_feature_size=32,
        hidden_dim=32,
        encoder_feedforward_dim=64,
        dim_feedforward=64,
        num_attention_heads=4,
        encoder_layers=1,
        decoder_layers=2,
        num_queries=4,
        train_num_points=16,
        num_labels=2,
        id2label={0: "tool", 1: "other"},
        label2id={"tool": 0, "other": 1},
    )
    Mask2FormerForUniversalSegmentation(model_config).save_pretrained(source)
    Mask2FormerImageProcessor(
        size={"shortest_edge": 64, "longest_edge": 128}
    ).save_pretrained(source)
    config = benchmark_config(tmp_path, prepared)
    config["model"] = {
        "backend": "mask2former",
        "checkpoint": str(source),
        "device": "cpu",
    }
    config["training"] = {
        "output_dir": str(tmp_path / "training-hf"),
        "epochs": 1,
        "batch_size": 2,
        "horizontal_flip": 0.0,
    }
    result = train(config, resume=False)
    assert (Path(result["checkpoint"]) / "model.safetensors").exists()
    config["model"]["checkpoint"] = result["checkpoint"]
    adapter = load_adapter(config["model"], prepared.label_names, 0.001, 100, 0.5)
    records = collect_predictions(adapter, prepared, "test", config["evaluation"])
    assert all(record["segmentation"]["size"] == [12, 24] for record in records)
    timing = profile(config, "validation", warmup=1, iterations=2)
    assert timing["model_forward_ms"]["calls"] == 2
    assert timing["batch_latency_ms"]["mean"] > 0


def test_native_yolo_training_keeps_resumable_checkpoint(
    tmp_path, bitmap_prepared, monkeypatch
):
    prepared = bitmap_prepared
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "settings"))
    pytest.importorskip("ultralytics")
    from ultralytics.data import utils
    from ultralytics.nn.tasks import SegmentationModel

    monkeypatch.setattr(utils, "check_font", lambda *args, **kwargs: None)
    torch.set_num_threads(1)
    architecture = {
        "nc": 2,
        "end2end": True,
        "reg_max": 1,
        "backbone": [
            [-1, 1, "Conv", [channels, 3, 2]] for channels in (8, 16, 32, 64, 128)
        ],
        "head": [[[2, 3, 4], 1, "Segment26", ["nc", 8, 16]]],
    }
    model = SegmentationModel(architecture, verbose=False)
    model.names = {0: "tool", 1: "other"}
    checkpoint = tmp_path / "initial-yolo.pt"
    torch.save(
        {"model": model, "train_args": {"task": "segment", "imgsz": 64}}, checkpoint
    )
    config = benchmark_config(tmp_path, prepared)
    config["model"] = {
        "backend": "yolo",
        "checkpoint": str(checkpoint),
        "device": "cpu",
        "options": {"imgsz": 64},
    }
    config["training"] = {
        "output_dir": str(tmp_path / "training-yolo"),
        "epochs": 1,
        "batch_size": 1,
        "native": {
            "imgsz": 64,
            "amp": False,
            "mosaic": 0.0,
            "workers": 0,
            "nbs": 1,
            "optimizer": "AdamW",
            "warmup_epochs": 0.0,
        },
    }
    config["training"]["native"].pop("workers")
    result = train(config, resume=False)
    assert Path(result["checkpoint"]).exists()
    saved = torch.load(tmp_path / "training-yolo/latest.pt", weights_only=False)
    assert saved["optimizer"] is not None
    assert saved["updates"] == 2  # one update for each image, including the empty image
    assert result["mask_ap"] is not None


def test_rf_detr_training_and_adapter(tmp_path, prepared):
    from transformers import (
        RfDetrConfig,
        RfDetrForInstanceSegmentation,
        RfDetrImageProcessor,
    )
    from transformers.models.rf_detr.configuration_rf_detr import RfDetrDinov2Config

    from flowsis.benchmarks.adapters import load_adapter

    torch.set_num_threads(1)
    source = tmp_path / "initial-rf"
    backbone = RfDetrDinov2Config(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        image_size=64,
        patch_size=8,
        num_windows=2,
        out_features=["stage1", "stage2", "stage3", "stage4"],
    )
    model_config = RfDetrConfig(
        backbone_config=backbone.to_dict(),
        d_model=32,
        c2f_num_blocks=1,
        decoder_ffn_dim=64,
        decoder_layers=1,
        decoder_self_attention_heads=4,
        decoder_cross_attention_heads=4,
        num_queries=4,
        group_detr=1,
        num_labels=2,
        id2label={0: "tool", 1: "other"},
        label2id={"tool": 0, "other": 1},
    )
    RfDetrForInstanceSegmentation(model_config).save_pretrained(source)
    RfDetrImageProcessor(size={"height": 64, "width": 64}).save_pretrained(source)
    config = benchmark_config(tmp_path, prepared)
    config["model"] = {"backend": "rf-detr", "checkpoint": str(source), "device": "cpu"}
    config["training"] = {
        "output_dir": str(tmp_path / "training-rf"),
        "epochs": 1,
        "batch_size": 2,
        "horizontal_flip": 0.0,
    }
    result = train(config, resume=False)
    config["model"]["checkpoint"] = result["checkpoint"]
    adapter = load_adapter(config["model"], prepared.label_names, 0.001, 100, 0.5)
    prediction = adapter.predict([prepared.image(prepared.split("test")["images"][0])])[
        0
    ]
    prediction.validate((12, 24), 2)


def test_dfine_bitmap_training_and_checkpoint_reload(tmp_path, bitmap_prepared):
    """Exercise native loss, exact-mask loading and selection, with Codex assistance."""
    pytest.importorskip("dfine_seg")
    from dfine_seg.model.dfine import build_model
    from dfine_seg.model.utils import save_checkpoint
    from flowsis.benchmarks.adapters import load_adapter

    torch.set_num_threads(1)
    checkpoint = tmp_path / "initial-dfine.pt"
    model = build_model("n", 2, True, "cpu", img_size=(320, 320))
    save_checkpoint(
        checkpoint,
        model.state_dict(),
        {
            "model_name": "n",
            "task": "segment",
            "num_classes": 2,
            "label_to_name": {0: "tool", 1: "other"},
            "img_size": [320, 320],
            "in_channels": 3,
            "keep_ratio": False,
        },
    )
    del model
    config = benchmark_config(tmp_path, bitmap_prepared)
    config["model"] = {
        "backend": "dfine-seg",
        "checkpoint": str(checkpoint),
        "device": "cpu",
    }
    config["training"] = {
        "output_dir": str(tmp_path / "training-dfine"),
        "epochs": 1,
        "batch_size": 2,
        "num_workers": 0,
        "native": {
            "train": {
                "img_size": [320, 320],
                "use_muon": False,
                "aux_optimizer": "adamw",
                "use_scheduler": False,
                "use_ema": False,
            }
        },
    }
    result = train(config, resume=False)
    assert Path(result["checkpoint"]).exists()
    assert result["mask_ap"] is not None
    config["model"]["checkpoint"] = result["checkpoint"]
    adapter = load_adapter(
        config["model"], bitmap_prepared.label_names, 0.001, 100, 0.5
    )
    adapter.predict(
        [bitmap_prepared.image(bitmap_prepared.split("validation")["images"][0])]
    )[0].validate((12, 24), 2)
