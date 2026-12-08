from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw

from digitlab.contracts import cnn_inputs
from digitlab.preprocessing.decoder import (
    MAX_ENCODED_BYTES,
    ImageInputError,
    ImageSizeError,
    UnsupportedImageError,
    decode_image,
)
from digitlab.preprocessing.transforms import preprocess_gray, preprocess_image


def encode(image: Image.Image, format_name: str = "PNG", **kwargs) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format=format_name, **kwargs)
    return buffer.getvalue()


def stroke() -> np.ndarray:
    image = np.zeros((80, 120), dtype=np.uint8)
    image[12:65, 14:24] = 255
    image[12:22, 24:34] = 180
    return image


def test_polarity_geometry_center_and_no_mutation() -> None:
    image = stroke()
    before = image.copy()
    light = preprocess_gray(image)
    dark = preprocess_gray(255 - image)
    np.testing.assert_array_equal(light.image, dark.image)
    np.testing.assert_array_equal(image, before)
    assert light.bounds == (12, 14, 65, 34)
    assert light.background == 0 and dark.background == 255
    assert light.components == 1
    assert light.image.shape == (28, 28) and light.image.dtype == np.uint8
    y, x = np.nonzero(light.image)
    assert y.max() - y.min() + 1 == 20
    assert x.max() - x.min() + 1 == 8
    weights = light.image.astype(np.float64)
    center = np.arange(28)
    assert abs(weights.sum(axis=0) @ center / weights.sum() - 13.5) <= 0.5
    assert abs(weights.sum(axis=1) @ center / weights.sum() - 13.5) <= 0.5
    assert not light.image.flags.writeable
    assert cnn_inputs(light.image).shape == (1, 28, 28, 1)


def test_disconnected_strokes_preserved() -> None:
    image = stroke()
    image[45:55, 55:65] = 255
    result = preprocess_gray(image)
    assert result.components == 2
    assert result.bounds == (12, 14, 65, 65)


@pytest.mark.parametrize("level", [0, 128, 255])
def test_blank_image(level: int) -> None:
    with pytest.raises(ImageInputError):
        preprocess_gray(np.full((30, 30), level, dtype=np.uint8))


def test_low_contrast_and_near_solid() -> None:
    low = np.full((30, 30), 255, dtype=np.uint8)
    low[8:20, 8:20] = 240
    solid = np.zeros((100, 100), dtype=np.uint8)
    solid[1:-1, 1:-1] = 255
    for image in (low, solid):
        with pytest.raises(ImageInputError):
            preprocess_gray(image)


@pytest.mark.parametrize("format_name", ["PNG", "JPEG"])
def test_decode_supported_formats(format_name: str) -> None:
    image = Image.fromarray(stroke()).convert("RGB")
    encoded = encode(image, format_name)
    decoded = decode_image(encoded)
    assert decoded.shape == (80, 120) and decoded.dtype == np.uint8
    result = preprocess_image(encoded)
    assert result.image.shape == (28, 28)
    np.testing.assert_array_equal(result.image, preprocess_image(encoded).image)


def test_transparent_png_composited_on_white() -> None:
    image = Image.new("RGBA", (80, 80), (0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle((20, 10, 29, 65), fill=(0, 0, 0, 255))
    decoded = decode_image(encode(image))
    assert decoded[0, 0] == 255 and decoded[30, 22] == 0
    assert preprocess_gray(decoded).components == 1


def test_exif_orientation() -> None:
    image = Image.fromarray(stroke())
    exif = image.getexif()
    exif[274] = 6
    decoded = decode_image(encode(image, "JPEG", exif=exif))
    assert decoded.shape == (120, 80)


def test_rejects_corrupt_and_unsupported_images() -> None:
    with pytest.raises(ImageInputError):
        decode_image(b"\x89PNG\r\n\x1a\ncorrupt")
    with pytest.raises(UnsupportedImageError):
        decode_image(encode(Image.new("L", (10, 10)), "GIF"))
    with pytest.raises(ImageInputError):
        decode_image(b"")


def test_size_limits() -> None:
    with pytest.raises(ImageSizeError):
        decode_image(b"x" * (MAX_ENCODED_BYTES + 1))
    with pytest.raises(ImageSizeError):
        decode_image(encode(Image.new("L", (2001, 2000))))


def test_rejects_animation() -> None:
    first = Image.new("RGB", (10, 10), "black")
    second = Image.new("RGB", (10, 10), "white")
    data = encode(first, save_all=True, append_images=[second], duration=100)
    with pytest.raises(UnsupportedImageError):
        decode_image(data)
