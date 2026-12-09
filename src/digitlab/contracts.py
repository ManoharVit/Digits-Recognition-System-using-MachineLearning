"""Canonical arrays and model input adapters (no model dependencies)."""

from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

PIXELS = 28
FEATURES = PIXELS * PIXELS
PREPROCESSING_VERSION = "1.0"
UInt8Array = NDArray[np.uint8]
Float32Array = NDArray[np.float32]
Int64Array = NDArray[np.int64]


def canonical_batch(images: UInt8Array) -> UInt8Array:
    """Validate a single canonical image or a nonempty canonical batch."""
    if not isinstance(images, np.ndarray) or images.dtype != np.uint8:
        raise ValueError("Canonical images must be uint8 arrays")
    batch = images[None, ...] if images.ndim == 2 else images
    if batch.ndim != 3 or batch.shape[1:] != (PIXELS, PIXELS) or len(batch) == 0:
        raise ValueError("Expected (28, 28) or nonempty (N, 28, 28)")
    return batch


def validate_labels(labels: NDArray[np.generic], count: int) -> Int64Array:
    """Validate labels without silently converting floating-point values."""
    if (
        not isinstance(labels, np.ndarray)
        or labels.shape != (count,)
        or count <= 0
        or not np.issubdtype(labels.dtype, np.integer)
    ):
        raise ValueError("Expected one integer label 0–9 per image")
    integer_labels = cast(NDArray[np.integer[Any]], labels)
    if np.any(integer_labels < 0) or np.any(integer_labels > 9):
        raise ValueError("Expected one integer label 0–9 per image")
    return integer_labels.astype(np.int64, copy=True)


def raw_features(images: UInt8Array) -> UInt8Array:
    """Independent compact feature matrix for exact raw-pixel KNN."""
    return canonical_batch(images).reshape(-1, FEATURES).copy()


def normalized_features(images: UInt8Array) -> Float32Array:
    """Independent normalized feature matrix for classical models."""
    values = raw_features(images).astype(np.float32)
    values /= np.float32(255)
    return values


def cnn_inputs(images: UInt8Array) -> Float32Array:
    """Independent normalized NHWC tensor for CNN training and inference."""
    return normalized_features(images).reshape(-1, PIXELS, PIXELS, 1)
