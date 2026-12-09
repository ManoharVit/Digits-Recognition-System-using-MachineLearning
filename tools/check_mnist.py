"""Official-data smoke test; never fit or score a model."""

import argparse
from pathlib import Path

import numpy as np

from digitlab.data.loader import load_mnist
from digitlab.data.splits import stratified_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    data = load_mnist(args.archive)
    split = stratified_split(data.train_labels)
    split.validate(60000)
    assert [len(split.train), len(split.validation), len(split.calibration)] == [48000, 6000, 6000]
    assert len(data.test_images) == 10000
    repeat = stratified_split(data.train_labels)
    for group, other in zip(
        (split.train, split.validation, split.calibration),
        (repeat.train, repeat.validation, repeat.calibration),
        strict=True,
    ):
        np.testing.assert_array_equal(group, other)
        counts = np.bincount(data.train_labels[group], minlength=10)
        assert len(counts) == 10 and np.all(counts > 0)
        print(f"Split size {len(group)}; class counts {counts.tolist()}")
    split.write_manifest(args.manifest, data.sha256)
    print(f"Official archive SHA-256: {data.sha256}")
    print("Official MNIST data validation and split checks passed; no training performed.")


if __name__ == "__main__":
    main()
