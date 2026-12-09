from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw

from digitlab.web.service import SPECS, Engine, UnusableDigit, load_engine


class FakeScorer:
    def __init__(self, score: float) -> None:
        self.score = score

    def scores(self, images):
        assert images.shape == (28, 28) and images.dtype == np.uint8
        values = np.zeros((1, 10), dtype=np.float32)
        values[0, 7] = self.score
        return values


def sample(blank=False):
    image = Image.new("L", (100, 100), 255)
    if not blank:
        ImageDraw.Draw(image).line([(25, 20), (75, 20), (45, 80)], fill=0, width=10)
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.parametrize(
    ("score", "status", "digit"), [(0.9, "accepted", 7), (0.4, "uncertain", None)]
)
def test_shared_prediction_contract(score, status, digit) -> None:
    engine = Engine(SPECS["int8"], FakeScorer(score))
    result = engine.predict(sample())
    assert result.status == status and result.digit == digit
    assert len(result.class_scores) == 10
    assert np.asarray(result.preview).shape == (28, 28)
    assert result.model_id == SPECS["int8"].model_id
    assert result.preprocessing_ms >= 0 and result.inference_ms >= 0
    assert engine.info()["scores_calibrated"] is False


def test_blank_and_nonfinite() -> None:
    engine = Engine(SPECS["int8"], FakeScorer(0.9))
    with pytest.raises(UnusableDigit):
        engine.predict(sample(blank=True))
    with pytest.raises(RuntimeError):
        Engine(SPECS["int8"], FakeScorer(float("nan"))).predict(sample())


def test_missing_and_tampered_model(tmp_path) -> None:
    with pytest.raises(ValueError, match="missing"):
        load_engine(tmp_path)
    path = tmp_path / SPECS["int8"].filename
    path.write_bytes(b"x" * SPECS["int8"].size)
    with pytest.raises(ValueError, match="SHA-256"):
        load_engine(tmp_path)
