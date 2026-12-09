"""Read the checksum-pinned official Keras MNIST archive, without TensorFlow."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from digitlab.contracts import Int64Array, UInt8Array, canonical_batch, validate_labels

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


@dataclass(frozen=True)
class MNIST:
    train_images: UInt8Array
    train_labels: Int64Array
    test_images: UInt8Array
    test_labels: Int64Array
    sha256: str


def _validate(images: UInt8Array, labels: Int64Array, count: int) -> Int64Array:
    if images.shape != (count, 28, 28):
        raise ValueError("Unexpected MNIST image shape")
    canonical_batch(images)
    result = validate_labels(labels, count)
    if len(np.unique(result)) != 10:
        raise ValueError("MNIST partition must contain all ten classes")
    return result


def load_mnist(path: Path) -> MNIST:
    """Hash and decode the same open file; reject untrusted archives."""
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if checksum != MNIST_SHA256:
            raise ValueError("MNIST archive SHA-256 mismatch")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            if set(data.files) != {"x_train", "y_train", "x_test", "y_test"}:
                raise ValueError("Unexpected MNIST archive members")
            train = data["x_train"]
            test = data["x_test"]
            train_labels = _validate(train, data["y_train"], 60000)
            test_labels = _validate(test, data["y_test"], 10000)
    for array in (train, train_labels, test, test_labels):
        array.setflags(write=False)
    return MNIST(train, train_labels, test, test_labels, checksum)
