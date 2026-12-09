import hashlib

import numpy as np
import pytest

from digitlab.inference.lite import LiteModel, decode, encode, tensor_contract


def detail(dtype, scale=1.0 / 255, zero=-128):
    return {
        "shape": np.array([1, 28, 28, 1]),
        "dtype": dtype,
        "quantization_parameters": {
            "scales": np.array([scale]),
            "zero_points": np.array([zero]),
        },
    }


def test_int8_quantization_clips_before_cast() -> None:
    contract = tensor_contract(detail(np.int8), (1, 28, 28, 1))
    values = np.array([-1, 0, 0.5, 1, 2], dtype=np.float32)
    encoded = encode(values, contract)
    assert encoded.dtype == np.int8
    np.testing.assert_array_equal(encoded, [-128, -128, 0, 127, 127])
    np.testing.assert_allclose(decode(encoded, contract), [0, 0, 128 / 255, 1, 1], atol=1e-6)


def test_float32_passthrough() -> None:
    contract = tensor_contract(detail(np.float32), (1, 28, 28, 1))
    values = np.array([0, 0.5, 1], dtype=np.float32)
    np.testing.assert_array_equal(decode(encode(values, contract), contract), values)


@pytest.mark.parametrize("scale", [0, -1, float("nan"), float("inf")])
def test_bad_scale(scale) -> None:
    with pytest.raises(ValueError):
        tensor_contract(detail(np.int8, scale), (1, 28, 28, 1))


def test_invalid_tensor_contracts() -> None:
    with pytest.raises(ValueError):
        tensor_contract(detail(np.int8), (1, 10))
    with pytest.raises(ValueError):
        tensor_contract(detail(np.int16), (1, 28, 28, 1))
    with pytest.raises(ValueError):
        tensor_contract(detail(np.int8, zero=300), (1, 28, 28, 1))
    bad = detail(np.int8)
    bad["quantization_parameters"]["scales"] = np.array([0.1, 0.2])
    with pytest.raises(ValueError):
        tensor_contract(bad, (1, 28, 28, 1))


def test_hash_checked_before_runtime_import(tmp_path) -> None:
    path = tmp_path / "model.tflite"
    path.write_bytes(b"not a model")
    expected = hashlib.sha256(b"other").hexdigest()
    with pytest.raises(ValueError, match="SHA-256"):
        LiteModel(path, expected)


def test_decode_rejects_nonfinite() -> None:
    with pytest.raises(ValueError, match="Nonfinite"):
        decode(np.array([np.nan], dtype=np.float32), {"dtype": "float32"})
