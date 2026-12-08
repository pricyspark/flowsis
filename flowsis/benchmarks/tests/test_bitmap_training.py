"""Bitmap training regression checks, added with Codex assistance."""

from importlib.resources import files

import numpy as np
import pytest
import torch

from flowsis.benchmarks.data import decode_mask
from flowsis.benchmarks.storage import write_json


@pytest.mark.parametrize("horizontal,vertical", [(0, 0), (1, 0), (0, 1), (1, 1)])
@pytest.mark.parametrize("size", [24, 48])
def test_yolo_bitmap_topology_instances_and_empty_batch(
    bitmap_prepared, horizontal, vertical, size
):
    pytest.importorskip("ultralytics")
    from flowsis.benchmarks.yolo_bitmap import YoloBitmapDataset

    data = YoloBitmapDataset(bitmap_prepared, "train", size, horizontal, vertical)
    row = data[0]
    truth = torch.from_numpy(
        np.stack(
            [
                decode_mask(a["segmentation"])
                for a in bitmap_prepared.split("train")["annotations"]
            ]
        )
    )
    if horizontal:
        truth = truth.flip(-1)
    scale = size // 24
    truth = truth.repeat_interleave(scale, 1).repeat_interleave(scale, 2)
    truth = torch.nn.functional.pad(truth, (0, 0, 6 * scale, 6 * scale))
    if vertical:
        truth = truth.flip(-2)
    torch.testing.assert_close(row["masks"].bool(), truth)
    assert row["cls"].flatten().tolist() == [0, 1]
    if size == 24:
        expected = torch.zeros((3, 24, 24), dtype=torch.uint8)
        expected[0] = 30
        expected[1] = truth[0] * 100
        expected[2] = truth[1] * 200
        expected[:, :6] = expected[:, -6:] = 114
        torch.testing.assert_close(row["img"], expected)
    assert data[1]["masks"].shape == (0, size, size)
    batch = data.collate_fn([data[1], row])
    assert batch["batch_idx"].tolist() == [1, 1]
    assert batch["img"].shape == (2, 3, size, size)
    assert batch["sem_masks"].shape == (2, size, size)
    torch.testing.assert_close(batch["sem_masks"][1], truth[1].long())
    assert data.collate_fn([data[1], data[1]])["masks"].shape == (0, size, size)


def test_yolo_bitmap_rejects_unsupported_augmentation():
    pytest.importorskip("ultralytics")
    from flowsis.benchmarks.yolo_bitmap import bitmap_yolo_options

    with pytest.raises(ValueError, match="mosaic"):
        bitmap_yolo_options({"mosaic": 1.0})
    with pytest.raises(ValueError, match="mask_ratio"):
        bitmap_yolo_options({"mask_ratio": 4})
    assert bitmap_yolo_options({})["overlap_mask"] is False


@pytest.mark.parametrize("flip", [0, 1])
@pytest.mark.parametrize("keep_ratio", [False, True])
@pytest.mark.parametrize("size", [(12, 24), (24, 24)])
def test_dfine_bitmap_native_loader_preserves_masks(
    tmp_path, bitmap_prepared, flip, keep_ratio, size
):
    pytest.importorskip("dfine_seg")
    from omegaconf import OmegaConf
    from flowsis.benchmarks.dfine_bitmap import BitmapLoader

    cfg = OmegaConf.load(str(files("dfine_seg").joinpath("config/default.yaml")))
    cfg.task = "segment"
    cfg.train.label_to_name = dict(enumerate(bitmap_prepared.label_names))
    cfg.train.keep_ratio = keep_ratio
    cfg.train.mosaic_augs.mosaic_prob = 0.0
    for key in cfg.train.augs:
        if key not in {"scale_jitter", "rotation_degree"}:
            cfg.train.augs[key] = 0.0
    cfg.train.augs.left_right_flip = flip
    write_json(
        tmp_path / "bitmap.json",
        {
            "source": str(bitmap_prepared.root),
            "train": "train",
            "val": "validation",
        },
    )
    loader = BitmapLoader(tmp_path, size, 2, 0, cfg)
    train, val, test = loader.build_dataloaders()
    assert test is None
    row = train.dataset[0]
    truth = torch.from_numpy(
        np.stack(
            [
                decode_mask(a["segmentation"])
                for a in bitmap_prepared.split("train")["annotations"]
            ]
        )
    )
    if size == (24, 24):
        truth = (
            torch.nn.functional.pad(truth, (0, 0, 6, 6))
            if keep_ratio
            else truth.repeat_interleave(2, 1)
        )
    torch.testing.assert_close(row[3].bool(), truth.flip(-1) if flip else truth)
    assert row[1].tolist() == [0, 1]
    assert train.dataset[1][3].shape == (0, *size)
    images, targets, paths = next(iter(val))
    assert images.shape == (2, 3, *size)
    assert len(targets) == len(paths) == 2
    torch.testing.assert_close(targets[0]["masks"].bool(), truth)
