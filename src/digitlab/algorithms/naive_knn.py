"""Corrected naive KNN: exhaustive Euclidean distance and full stable sort."""

import math

import numpy as np

from digitlab.contracts import Int64Array, UInt8Array, raw_features, validate_labels


class NaiveKNN:
    def __init__(self, k: int = 3) -> None:
        if type(k) is not int or k <= 0:
            raise ValueError("k must be a positive integer")
        self.k = k
        self._features: UInt8Array | None = None
        self._labels: Int64Array | None = None

    def fit(self, images: UInt8Array, labels: Int64Array) -> None:
        features = raw_features(images)
        targets = validate_labels(labels, len(features))
        if self.k > len(features):
            raise ValueError("k exceeds training count")
        self._features, self._labels = features, targets

    def predict(self, images: UInt8Array) -> Int64Array:
        if self._features is None or self._labels is None:
            raise RuntimeError("Fit before prediction")
        queries = raw_features(images)
        result = np.empty(len(queries), dtype=np.int64)
        # Keep the original loop, square root and full sorting as the baseline.
        for i, query in enumerate(queries):
            distances = []
            for row in self._features:
                delta = query.astype(np.float64) - row.astype(np.float64)
                distances.append(math.sqrt(float(np.sum(delta * delta))))
            order = sorted(range(len(distances)), key=distances.__getitem__)
            votes: dict[int, int] = {}
            for index in order[: self.k]:
                label = int(self._labels[index])
                votes[label] = votes.get(label, 0) + 1
            result[i] = min(votes, key=lambda label: (-votes[label], label))
        return result
