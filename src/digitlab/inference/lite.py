"""Hash-verified fixed-shape LiteRT digit inference without TensorFlow."""

import hashlib
import importlib
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from digitlab.contracts import Float32Array, Int64Array, UInt8Array, cnn_inputs

Array = NDArray[Any]


def tensor_contract(detail: dict[str, Any], shape: tuple[int, ...]) -> dict[str, Any]:
    if tuple(detail["shape"]) != shape:
        raise ValueError("Unexpected tensor shape")
    dtype = np.dtype(detail["dtype"])
    if dtype == np.dtype(np.float32):
        return {"dtype": "float32", "scale": None, "zero_point": None}
    if dtype not in (np.dtype(np.int8), np.dtype(np.uint8)):
        raise ValueError("Unsupported tensor dtype")
    params = detail["quantization_parameters"]
    scales, zeros = params["scales"], params["zero_points"]
    if len(scales) != 1 or len(zeros) != 1:
        raise ValueError("Expected per-tensor quantization")
    scale, zero = float(scales[0]), int(zeros[0])
    bounds = np.iinfo(dtype)
    if not np.isfinite(scale) or scale <= 0 or not bounds.min <= zero <= bounds.max:
        raise ValueError("Invalid quantization parameters")
    return {"dtype": dtype.name, "scale": scale, "zero_point": zero}


def encode(values: Float32Array, contract: dict[str, Any]) -> Array:
    dtype = np.dtype(contract["dtype"])
    if dtype == np.dtype(np.float32):
        return values.astype(np.float32, copy=False)
    limits = np.iinfo(dtype)
    scaled = np.rint(values.astype(np.float64) / contract["scale"]) + contract["zero_point"]
    return cast(Array, np.clip(scaled, limits.min, limits.max).astype(dtype))


def decode(values: Array, contract: dict[str, Any]) -> Float32Array:
    result = values.astype(np.float32)
    if contract["dtype"] != "float32":
        result -= np.float32(contract["zero_point"])
        result *= np.float32(contract["scale"])
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite model scores")
    return result


class LiteModel:
    """One interpreter, fixed single-image tensors, sequential ownership."""

    def __init__(self, path: Path, expected_sha256: str, threads: int = 2) -> None:
        if type(threads) is not int or not 1 <= threads <= 8:
            raise ValueError("Invalid interpreter thread count")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ValueError("Model SHA-256 mismatch")
        runtime = importlib.import_module("ai_edge_litert.interpreter")
        self._interpreter = runtime.Interpreter(model_content=data, num_threads=threads)
        self._interpreter.allocate_tensors()
        inputs = self._interpreter.get_input_details()
        outputs = self._interpreter.get_output_details()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Expected exactly one input and output")
        self.input = tensor_contract(inputs[0], (1, 28, 28, 1))
        self.output = tensor_contract(outputs[0], (1, 10))
        self._input_index = int(inputs[0]["index"])
        self._output_index = int(outputs[0]["index"])

    def scores_normalized(self, values: Float32Array) -> Float32Array:
        if (
            values.dtype != np.float32
            or values.ndim != 4
            or values.shape[1:] != (28, 28, 1)
            or not len(values)
            or not np.isfinite(values).all()
            or np.any(values < 0)
            or np.any(values > 1)
        ):
            raise ValueError("Expected normalized float32 NHWC digit batch")
        scores = np.empty((len(values), 10), dtype=np.float32)
        for i in range(len(values)):
            self._interpreter.set_tensor(self._input_index, encode(values[i : i + 1], self.input))
            self._interpreter.invoke()
            raw = self._interpreter.get_tensor(self._output_index)
            scores[i] = decode(raw, self.output)[0]
        return scores

    def scores(self, images: UInt8Array) -> Float32Array:
        return self.scores_normalized(cnn_inputs(images))

    def predict(self, images: UInt8Array) -> Int64Array:
        return cast(Int64Array, self.scores(images).argmax(axis=1).astype(np.int64))
