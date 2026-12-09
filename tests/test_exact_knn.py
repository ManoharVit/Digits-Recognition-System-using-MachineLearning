import numpy as np
import pytest

from digitlab.algorithms.classical_features import build_linear_svc, hog_features
from digitlab.algorithms.exact_knn import BUDGET, ExactKNN, select_top
from digitlab.algorithms.naive_knn import NaiveKNN


@pytest.mark.parametrize("method", ["sort", "heap", "partition", "blocked"])
def test_reference_parity(method) -> None:
    rng = np.random.default_rng(42)
    x = rng.integers(0, 256, (37, 28, 28), dtype=np.uint8)
    y = rng.integers(0, 10, 37, dtype=np.int64)
    q = x[:9].copy()
    reference = NaiveKNN(5)
    reference.fit(x, y)
    model = ExactKNN(5, method, batch=3, block=7)
    model.fit(x, y)
    np.testing.assert_array_equal(model.predict(q), reference.predict(q))
    x[:] = 0
    np.testing.assert_array_equal(model.predict(q), reference.predict(q))


@pytest.mark.parametrize("method", ["sort", "heap", "partition", "blocked"])
def test_boundary_ties_across_blocks(method) -> None:
    x = np.zeros((9, 28, 28), dtype=np.uint8)
    y = np.array([9, 2, 7, 1, 1, 0, 0, 0, 0])
    model = ExactKNN(3, method, batch=2, block=2)
    model.fit(x, y)
    np.testing.assert_array_equal(model.neighbors(x[:1]), [[0, 1, 2]])
    assert model.predict(x[:1]).tolist() == [2]


def test_partition_repairs_unsorted_index_ties() -> None:
    distances = np.array([1.0, 0.0, 1.0, 1.0, 2.0])
    indices = np.array([10, 9, 3, 1, 0])
    for method in ("sort", "heap", "partition"):
        positions = select_top(distances, indices, 3, method)
        np.testing.assert_array_equal(indices[positions], [9, 1, 3])


def test_prefix_reuse_and_extreme_values() -> None:
    x = np.zeros((8, 28, 28), dtype=np.uint8)
    x[4:] = 255
    y = np.arange(8, dtype=np.int64)
    model = ExactKNN(3, batch=2, block=3)
    model.fit(x, y)
    many = model.predict_many(x, (1, 3, 8))
    for k, pred in many.items():
        ref = NaiveKNN(k)
        ref.fit(x, y)
        np.testing.assert_array_equal(pred, ref.predict(x))
    assert model.work_buffer_bytes() < BUDGET


def test_invalid_state_and_config() -> None:
    x = np.zeros((2, 28, 28), dtype=np.uint8)
    with pytest.raises(ValueError):
        ExactKNN(0)
    model = ExactKNN(3)
    with pytest.raises(RuntimeError):
        model.predict(x)
    with pytest.raises(ValueError):
        model.fit(x, np.array([1, 2]))
    model = ExactKNN(1)
    model.fit(x, np.array([1, 2]))
    with pytest.raises(ValueError):
        model.neighbors(x, 3)


def test_hog_and_linear_svc() -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("sklearn")
    x = np.zeros((4, 28, 28), dtype=np.uint8)
    x[:2, 5:23, 10:14] = 255
    x[2:, 10:14, 5:23] = 255
    features = hog_features(x)
    assert features.shape == (4, 1296)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    model = build_linear_svc(1.0)
    labels = np.array([0, 0, 1, 1])
    model.fit(features, labels)
    np.testing.assert_array_equal(model.predict(features), labels)
