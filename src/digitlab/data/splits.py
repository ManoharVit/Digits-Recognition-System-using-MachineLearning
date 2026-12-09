"""Exact-size stratified splits with explicit reproducibility manifests."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from digitlab.contracts import Int64Array, validate_labels


@dataclass(frozen=True)
class DevelopmentSplit:
    train: Int64Array
    validation: Int64Array
    calibration: Int64Array
    seed: int

    def validate(self, count: int) -> None:
        groups = (self.train, self.validation, self.calibration)
        if any(a.ndim != 1 or a.dtype != np.int64 or len(a) == 0 for a in groups):
            raise ValueError("Split indices must be nonempty one-dimensional int64 arrays")
        joined = np.concatenate(groups)
        if len(joined) != count or not np.array_equal(np.sort(joined), np.arange(count)):
            raise ValueError("Split indices must cover each development row exactly once")

    def write_manifest(self, path: Path, dataset_sha256: str) -> None:
        """Persist actual split indices for replay, independent of RNG changes."""
        self.validate(sum(map(len, (self.train, self.validation, self.calibration))))
        if len(dataset_sha256) != 64 or any(c not in "0123456789abcdef" for c in dataset_sha256):
            raise ValueError("Expected lowercase SHA-256")
        payload = {
            "schema": 1,
            "algorithm": "stratified-largest-remainder-v1",
            "seed": self.seed,
            "numpy_version": np.__version__,
            "dataset_sha256": dataset_sha256,
            "train": self.train.tolist(),
            "validation": self.validation.tolist(),
            "calibration": self.calibration.tolist(),
            "official_test": "separate archive partition; excluded from development indices",
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _quotas(counts: Int64Array, target: int) -> Int64Array:
    total = int(counts.sum())
    products = counts * target
    quotas = products // total
    remaining = target - int(quotas.sum())
    order = np.argsort(-(products % total), kind="stable")
    quotas[order[:remaining]] += 1
    return quotas


def stratified_split(
    labels: NDArray[np.generic],
    sizes: tuple[int, int, int] = (48000, 6000, 6000),
    seed: int = 42,
) -> DevelopmentSplit:
    """Use only development labels; equal remainders favor lower class IDs."""
    if (
        not isinstance(labels, np.ndarray)
        or labels.ndim != 1
        or len(sizes) != 3
        or any(type(size) is not int or size <= 0 for size in sizes)
        or sum(sizes) != len(labels)
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError("Invalid development labels, split sizes or seed")
    labels64 = validate_labels(labels, len(labels))
    rng = np.random.default_rng(seed)
    counts = np.bincount(labels64, minlength=10).astype(np.int64)
    fit = _quotas(counts, sizes[0])
    val = _quotas(counts - fit, sizes[1])
    parts: list[list[Int64Array]] = [[], [], []]
    for label in range(10):
        indices = np.flatnonzero(labels64 == label).astype(np.int64)
        rng.shuffle(indices)
        a = int(fit[label])
        b = a + int(val[label])
        parts[0].append(indices[:a])
        parts[1].append(indices[a:b])
        parts[2].append(indices[b:])
    result = [np.concatenate(part) for part in parts]
    for array in result:
        rng.shuffle(array)
        array.setflags(write=False)
    split = DevelopmentSplit(result[0], result[1], result[2], seed)
    split.validate(len(labels))
    return split
