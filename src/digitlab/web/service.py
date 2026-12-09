"""Shared prediction service and pinned Phase 5 artifact identities."""

import math
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel

from digitlab.contracts import PREPROCESSING_VERSION, Float32Array, UInt8Array
from digitlab.inference.lite import LiteModel
from digitlab.preprocessing.decoder import ImageInputError, decode_image
from digitlab.preprocessing.transforms import preprocess_gray

VERSION = "090c5b6ae924f2c7e12cafe2ae142759b3dfa0b3"
ABSTAIN_BELOW = 0.70


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    filename: str
    sha256: str
    size: int
    dtype: str


SPECS = {
    "int8": ModelSpec(
        "digitlab-cnn02-int8-300",
        "int8_300.tflite",
        "b2d1ebb28f0949bd274bde9c8bf703f70574ac3674b4fbc8431bda7c75e1ac29",
        41024,
        "int8",
    ),
    "fp32": ModelSpec(
        "digitlab-cnn02-fp32",
        "fp32.tflite",
        "c1d7788ff1c41567b95ee5f4b94869bdb08e6f02993317189dacceb73716cffa",
        142240,
        "float32",
    ),
}


class Scorer(Protocol):
    def scores(self, images: UInt8Array) -> Float32Array: ...


class UnusableDigit(ImageInputError):
    """Decoded image lacks usable foreground."""


class Prediction(BaseModel):
    request_id: str
    status: Literal["accepted", "uncertain"]
    digit: int | None
    score: float
    class_scores: list[float]
    model_id: str
    model_version: str
    preprocessing_version: str
    preview: list[list[int]]
    preprocessing_ms: float
    inference_ms: float


@dataclass
class Engine:
    spec: ModelSpec
    model: Scorer
    _lock: Any = field(default_factory=Lock, init=False, repr=False)

    def info(self) -> dict[str, Any]:
        return {
            "model_id": self.spec.model_id,
            "model_version": VERSION,
            "sha256": self.spec.sha256,
            "preprocessing_version": PREPROCESSING_VERSION,
            "model_bytes": self.spec.size,
            "input_dtype": self.spec.dtype,
            "scores_calibrated": False,
            "abstain_below": ABSTAIN_BELOW,
        }

    def predict(self, data: bytes) -> Prediction:
        start = perf_counter()
        image = decode_image(data)
        try:
            prepared = preprocess_gray(image)
        except ImageInputError as exc:
            raise UnusableDigit(str(exc)) from exc
        prep = (perf_counter() - start) * 1000
        start = perf_counter()
        with self._lock:
            scores = self.model.scores(prepared.image)
        inference = (perf_counter() - start) * 1000
        if scores.shape != (1, 10):
            raise RuntimeError("Unexpected score shape")
        values = [float(value) for value in scores[0]]
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
            raise RuntimeError("Invalid model scores")
        digit = max(range(10), key=values.__getitem__)
        score = values[digit]
        accepted = score >= ABSTAIN_BELOW
        return Prediction(
            request_id=str(uuid4()),
            status="accepted" if accepted else "uncertain",
            digit=digit if accepted else None,
            score=score,
            class_scores=values,
            model_id=self.spec.model_id,
            model_version=VERSION,
            preprocessing_version=PREPROCESSING_VERSION,
            preview=prepared.image.tolist(),
            preprocessing_ms=prep,
            inference_ms=inference,
        )


def load_engine(directory: Path, variant: str = "int8") -> Engine:
    spec = SPECS[variant]
    path = directory / spec.filename
    if not path.is_file() or path.stat().st_size != spec.size:
        raise ValueError("Pinned model missing or wrong size")
    model = LiteModel(path, spec.sha256)
    if model.input["dtype"] != spec.dtype or model.output["dtype"] != spec.dtype:
        raise ValueError("Pinned model datatype mismatch")
    if variant == "int8":
        if (
            abs(model.input["scale"] - 0.003921568859368563) > 1e-12
            or model.input["zero_point"] != -128
            or abs(model.output["scale"] - 0.00390625) > 1e-12
            or model.output["zero_point"] != -128
        ):
            raise ValueError("Pinned quantization contract mismatch")
    return Engine(spec, model)
