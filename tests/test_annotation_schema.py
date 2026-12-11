from pathlib import Path

import numpy as np
import pytest

from flowsis.data.annotations import canonical_tool_label
from flowsis.data.masks import load_mask_bundle, save_mask_bundle


def test_canonical_tool_label_combines_descriptor_and_class_once() -> None:
    assert canonical_tool_label("iris", "scissors", {}) == "iris scissors"
    assert canonical_tool_label("mayo scissors", "scissors", {}) == "mayo scissors"
    assert canonical_tool_label("mallet", "mallet", {}) == "mallet"


def test_multi_instance_bundle_round_trip_and_ignore(tmp_path: Path) -> None:
    masks = np.zeros((2, 9, 11), dtype=np.bool_)
    masks[0, 1:4, 2:8] = True
    masks[1, 5:8, 1:5] = True
    ignore = np.zeros((9, 11), dtype=np.bool_)
    ignore[0, :3] = True
    path = tmp_path / "frame.npz"

    save_mask_bundle(path, masks, ["left", "right"], ignore=ignore)
    loaded = load_mask_bundle(path)

    np.testing.assert_array_equal(loaded.masks, masks)
    np.testing.assert_array_equal(loaded.ignore, ignore)
    assert loaded.identities == ("left", "right")


def test_unversioned_mask_archive_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "unversioned.npz"
    np.savez_compressed(path, packed=np.array([1], dtype=np.uint8), shape=(1, 1))

    with pytest.raises(ValueError, match="Unversioned"):
        load_mask_bundle(path)
