import numpy as np
import pytest

from digitlab.contracts import (
    canonical_batch,
    cnn_inputs,
    normalized_features,
    raw_features,
    validate_labels,
)


def test_canonical_model_adapter_parity() -> None:
    image = np.arange(784, dtype=np.int64).reshape(28, 28).astype(np.uint8)
    original = image.copy()
    raw = raw_features(image)
    linear = normalized_features(image)
    cnn = cnn_inputs(image)
    assert raw.dtype == np.uint8 and raw.shape == (1, 784)
    assert linear.dtype == np.float32 and linear.shape == (1, 784)
    assert cnn.dtype == np.float32 and cnn.shape == (1, 28, 28, 1)
    np.testing.assert_array_equal(raw, original.reshape(1, 784))
    np.testing.assert_array_equal(cnn.reshape(1, 784), linear)
    np.testing.assert_allclose(linear, raw.astype(np.float32) / 255)
    raw[0, 0] = 99
    linear[0, 0] = 1
    cnn[0, 0, 0, 0] = 1
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("shape", [(27, 28), (0, 28, 28), (1, 28, 28, 1), (784,)])
def test_rejects_wrong_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        canonical_batch(np.zeros(shape, dtype=np.uint8))


def test_rejects_already_normalized_input() -> None:
    with pytest.raises(ValueError):
        canonical_batch(np.zeros((28, 28), dtype=np.float32))


def test_labels_preserve_values_and_reject_invalid() -> None:
    labels = np.arange(10, dtype=np.uint8)
    result = validate_labels(labels, 10)
    assert result.dtype == np.int64
    np.testing.assert_array_equal(labels, result)
    result[0] = 9
    assert labels[0] == 0
    for invalid in (
        np.array([-1, 1]),
        np.array([1, 10]),
        np.array([0, np.iinfo(np.uint64).max], dtype=np.uint64),
        np.array([False, True]),
        np.array([0.0, 1.0]),
        np.array([[0, 1]]),
    ):
        with pytest.raises(ValueError):
            validate_labels(invalid, 2)
