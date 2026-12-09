import importlib

import numpy as np
import pytest

from digitlab.algorithms.baselines import build_cnn, build_knn, build_svc
from digitlab.contracts import cnn_inputs, normalized_features


@pytest.mark.parametrize("factory", [build_knn, build_svc])
def test_classical_factory_fit(factory) -> None:
    pytest.importorskip("sklearn")
    images = np.zeros((6, 28, 28), dtype=np.uint8)
    images[3:] = 255
    x = normalized_features(images)
    labels = np.array([0, 0, 0, 1, 1, 1])
    model = factory()
    model.fit(x, labels)
    np.testing.assert_array_equal(model.predict(x), labels)


def test_cnn_architecture_and_reload(tmp_path) -> None:
    pytest.importorskip("tensorflow")
    keras = importlib.import_module("keras")
    model = build_cnn(42)
    assert model.count_params() == 34826
    x = cnn_inputs(np.zeros((2, 28, 28), dtype=np.uint8))
    before = np.asarray(model(x, training=False))
    assert before.shape == (2, 10)
    np.testing.assert_allclose(before.sum(axis=1), 1, atol=1e-6)
    path = tmp_path / "model.keras"
    model.save(path)
    restored = keras.models.load_model(path, compile=False, safe_mode=True)
    np.testing.assert_allclose(np.asarray(restored(x, training=False)), before, atol=1e-6)
