import numpy as np
import pytest

from digitlab.algorithms.naive_knn import NaiveKNN
from digitlab.evaluation.metrics import classification_metrics
from digitlab.evaluation.timing import measure_inference


def test_naive_knn_widening_and_copy() -> None:
    images = np.array([np.zeros((28, 28)), np.full((28, 28), 255)], dtype=np.uint8)
    labels = np.array([0, 9], dtype=np.int64)
    model = NaiveKNN(1)
    model.fit(images, labels)
    query = images.copy()
    images[:] = 2
    labels[:] = 5
    np.testing.assert_array_equal(model.predict(query), [0, 9])


def test_naive_knn_boundary_and_vote_ties() -> None:
    images = np.zeros((4, 28, 28), dtype=np.uint8)
    labels = np.array([7, 2, 2, 1], dtype=np.int64)
    model = NaiveKNN(1)
    model.fit(images, labels)
    assert model.predict(images[:1]).tolist() == [7]
    tied = NaiveKNN(2)
    tied.fit(images, labels)
    assert tied.predict(images[:1]).tolist() == [2]


def test_naive_knn_invalid_state() -> None:
    with pytest.raises(ValueError):
        NaiveKNN(0)
    model = NaiveKNN(3)
    images = np.zeros((2, 28, 28), dtype=np.uint8)
    with pytest.raises(RuntimeError):
        model.predict(images)
    with pytest.raises(ValueError):
        model.fit(images, np.array([0, 1]))


def test_metric_fixed_labels_and_zero_support() -> None:
    result = classification_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
    assert result["accuracy"] == 0.75
    assert result["confusion_matrix"][0][:2] == [1, 1]
    assert result["per_class"][2]["f1"] == 0
    assert result["per_class"][0]["recall"] == 0.5
    assert result["per_class"][1]["precision"] == pytest.approx(2 / 3)
    assert result["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 10)


def test_timing_protocol_counts() -> None:
    seen = []

    def predict(x):
        seen.append(len(x))
        return np.zeros(len(x), dtype=np.int64)

    result = measure_inference(predict, np.zeros((3, 28, 28)), calls=3, repetitions=2)
    assert result["single_calls"] == 6
    assert seen == [1] * 26 + [3] * 2
    assert result["p95_ms"] >= result["median_ms"] >= 0
    assert result["batch_throughput_per_second"] > 0
