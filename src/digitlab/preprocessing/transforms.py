"""Foreground geometry and shared external-image canonicalization."""

import importlib
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from digitlab.contracts import PIXELS, UInt8Array, canonical_batch
from digitlab.preprocessing.decoder import MAX_PIXELS, ImageInputError, ImageSizeError, decode_image

FOREGROUND_THRESHOLD = 24
CONTENT_SIZE = 20
MIN_FOREGROUND_PIXELS = 4
BoundingBox = tuple[int, int, int, int]


@dataclass(frozen=True)
class Preprocessed:
    image: UInt8Array
    background: int
    bounds: BoundingBox
    components: int
    shift: tuple[int, int]


def _bounds(mask: NDArray[np.bool_]) -> BoundingBox:
    rows = np.flatnonzero(mask.any(axis=1))
    columns = np.flatnonzero(mask.any(axis=0))
    if not len(rows) or not len(columns):
        raise ImageInputError("No digit foreground detected")
    return int(rows[0]), int(columns[0]), int(rows[-1]) + 1, int(columns[-1]) + 1


def _background(image: UInt8Array) -> int:
    border = np.concatenate((image[0], image[-1], image[1:-1, 0], image[1:-1, -1]))
    histogram = np.bincount(border, minlength=256)
    return int(np.searchsorted(histogram.cumsum(), (len(border) + 1) // 2))


def _center(canvas: UInt8Array) -> tuple[UInt8Array, tuple[int, int]]:
    weights = canvas.astype(np.float64)
    total = float(weights.sum())
    if total == 0:
        raise ImageInputError("Foreground vanished during resizing")
    coords = np.arange(PIXELS, dtype=np.float64)
    cy = float(weights.sum(axis=1) @ coords) / total
    cx = float(weights.sum(axis=0) @ coords) / total
    y0, x0, y1, x1 = _bounds(canvas > 0)
    dy = min(max(round((PIXELS - 1) / 2 - cy), -y0), PIXELS - y1)
    dx = min(max(round((PIXELS - 1) / 2 - cx), -x0), PIXELS - x1)
    result = np.zeros_like(canvas)
    result[y0 + dy : y1 + dy, x0 + dx : x1 + dx] = canvas[y0:y1, x0:x1]
    return result, (dy, dx)


def preprocess_gray(image: UInt8Array) -> Preprocessed:
    """Normalize an external grayscale image without modifying the source."""
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 2
        or image.dtype != np.uint8
        or min(image.shape) < 2
    ):
        raise ImageInputError("Expected a grayscale uint8 image with both dimensions >= 2")
    if image.size > MAX_PIXELS:
        raise ImageSizeError("Decoded image exceeds pixel limit")
    background = _background(image)
    signed = image.astype(np.int16)
    contrast = signed - background if background < 128 else background - signed
    mask = contrast >= FOREGROUND_THRESHOLD
    count = int(np.count_nonzero(mask))
    if count < MIN_FOREGROUND_PIXELS or count * 100 > image.size * 85:
        raise ImageInputError("Blank, low-contrast or near-solid image")
    y0, x0, y1, x1 = _bounds(mask)
    # Library implementation uses 8-connectivity; keep every component.
    cv2 = importlib.import_module("cv2")
    component_count, component_labels = cv2.connectedComponents(
        mask.astype(np.uint8), connectivity=8
    )
    del component_labels
    crop = np.where(mask[y0:y1, x0:x1], contrast[y0:y1, x0:x1], 0).astype(np.uint8)
    height, width = crop.shape
    scale = CONTENT_SIZE / max(height, width)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    resized = np.array(
        Image.fromarray(crop).resize((new_width, new_height), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    canvas = np.zeros((PIXELS, PIXELS), dtype=np.uint8)
    top = (PIXELS - new_height) // 2
    left = (PIXELS - new_width) // 2
    canvas[top : top + new_height, left : left + new_width] = resized
    centered, shift = _center(canvas)
    canonical_batch(centered)
    centered.setflags(write=False)
    return Preprocessed(centered, background, (y0, x0, y1, x1), int(component_count) - 1, shift)


def preprocess_image(data: bytes) -> Preprocessed:
    """Shared external-image entry point for future CLI and API adapters."""
    return preprocess_gray(decode_image(data))
