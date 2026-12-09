"""Decode bounded PNG/JPEG input; no filesystem or model operations."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from digitlab.contracts import UInt8Array

MAX_ENCODED_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 4_000_000


class ImageInputError(ValueError):
    """Invalid, unsupported or unusable external image."""


class ImageSizeError(ImageInputError):
    """Encoded or decoded image exceeds the configured limit."""


class UnsupportedImageError(ImageInputError):
    """Image format or frame count is unsupported."""


def _check_header(image: Image.Image) -> None:
    if image.width <= 0 or image.height <= 0 or image.width * image.height > MAX_PIXELS:
        raise ImageSizeError("Decoded image exceeds pixel limit")
    if getattr(image, "n_frames", 1) != 1:
        raise UnsupportedImageError("Animated or multi-frame images are unsupported")


def decode_image(data: bytes) -> UInt8Array:
    """Validate headers before decoding, orient, composite on white, grayscale."""
    if not isinstance(data, bytes) or not data:
        raise ImageInputError("Expected nonempty image bytes")
    if len(data) > MAX_ENCODED_BYTES:
        raise ImageSizeError("Encoded image exceeds byte limit")
    if not data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
        raise UnsupportedImageError("Only PNG and JPEG images are supported")
    try:
        with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as image:
            _check_header(image)
            image.verify()
        with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as image:
            _check_header(image)
            oriented = ImageOps.exif_transpose(image)
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                rgba = oriented.convert("RGBA")
                white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                oriented = Image.alpha_composite(white, rgba)
            return np.array(oriented.convert("L"), dtype=np.uint8)
    except ImageInputError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageSizeError("Decoded image exceeds pixel limit") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageInputError("Image could not be decoded") from exc
