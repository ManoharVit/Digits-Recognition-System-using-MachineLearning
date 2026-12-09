import json

import numpy as np
import pytest

from digitlab.data.loader import load_mnist
from digitlab.data.splits import DevelopmentSplit, stratified_split


def test_rejects_wrong_archive_hash(tmp_path) -> None:
    path = tmp_path / "mnist.npz"
    path.write_bytes(b"not mnist")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_mnist(path)


def test_split_exact_stratified_reproducible(tmp_path) -> None:
    labels = np.tile(np.arange(10, dtype=np.uint8), 100)
    before = labels.copy()
    split = stratified_split(labels, (800, 100, 100))
    again = stratified_split(labels, (800, 100, 100))
    changed = stratified_split(labels, (800, 100, 100), seed=43)
    split.validate(len(labels))
    for group, other, size, per_class in zip(
        (split.train, split.validation, split.calibration),
        (again.train, again.validation, again.calibration),
        (800, 100, 100),
        (80, 10, 10),
        strict=True,
    ):
        assert len(group) == size
        np.testing.assert_array_equal(group, other)
        counts = np.bincount(labels[group], minlength=10)
        np.testing.assert_array_equal(counts, np.full(10, per_class))
        assert not group.flags.writeable
    assert not np.array_equal(split.train, changed.train)
    np.testing.assert_array_equal(labels, before)
    path = tmp_path / "split.json"
    split.write_manifest(path, "a" * 64)
    manifest = json.loads(path.read_text())
    assert manifest["dataset_sha256"] == "a" * 64
    np.testing.assert_array_equal(manifest["train"], split.train)
    np.testing.assert_array_equal(manifest["validation"], split.validation)
    np.testing.assert_array_equal(manifest["calibration"], split.calibration)


def test_split_uneven_classes_exact_sizes() -> None:
    labels = np.repeat(np.arange(10), [11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
    split = stratified_split(labels, (101, 27, 27), seed=7)
    assert [len(split.train), len(split.validation), len(split.calibration)] == [101, 27, 27]
    split.validate(len(labels))
    for group in (split.train, split.validation, split.calibration):
        assert len(np.unique(labels[group])) == 10


@pytest.mark.parametrize("sizes", [(8, 1, 0), (8, 1, 2), (-1, 5, 6)])
def test_rejects_invalid_split(sizes) -> None:
    with pytest.raises(ValueError):
        stratified_split(np.arange(10), sizes)


def test_rejects_overlap_and_out_of_range() -> None:
    for wrong in (0, 8):
        split = DevelopmentSplit(np.array([0, 1]), np.array([2]), np.array([wrong]), 42)
        with pytest.raises(ValueError, match="cover"):
            split.validate(4)
