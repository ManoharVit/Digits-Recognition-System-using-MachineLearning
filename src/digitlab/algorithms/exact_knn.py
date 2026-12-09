"""Exact raw-pixel KNN with deterministic selection and bounded distance tiles."""

import heapq
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from digitlab.contracts import Int64Array, UInt8Array, raw_features, validate_labels

Method = Literal["sort", "heap", "partition", "blocked"]
Float64Array = NDArray[np.float64]
BUDGET = 64 * 1024 * 1024


def select_top(
    distances: Float64Array, indices: Int64Array, k: int, method: Method = "partition"
) -> Int64Array:
    """Return positions ordered by (distance, index), including boundary ties."""
    if not 0 < k <= len(distances) or distances.shape != indices.shape:
        raise ValueError("Invalid selection inputs")
    if method == "heap":
        heap: list[tuple[float, int, int]] = []
        for pos, (distance, index) in enumerate(zip(distances, indices, strict=True)):
            item = (-float(distance), -int(index), pos)
            if len(heap) < k:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)
        chosen = np.array([item[2] for item in heap], dtype=np.int64)
    elif method == "sort" or k == len(distances):
        return np.lexsort((indices, distances))[:k].astype(np.int64, copy=False)
    else:
        cutoff = np.partition(distances, k - 1)[k - 1]
        lower = np.flatnonzero(distances < cutoff)
        equal = np.flatnonzero(distances == cutoff)
        needed = k - len(lower)
        tie_order = np.argsort(indices[equal], kind="stable")[:needed]
        chosen = np.concatenate((lower, equal[tie_order]))
    return chosen[np.lexsort((indices[chosen], distances[chosen]))].astype(np.int64, copy=False)


def vote(neighbor_labels: Int64Array, k: int) -> Int64Array:
    if neighbor_labels.ndim != 2 or not 0 < k <= neighbor_labels.shape[1]:
        raise ValueError("Invalid vote size")
    result = np.empty(len(neighbor_labels), dtype=np.int64)
    for i, row in enumerate(neighbor_labels):
        result[i] = np.bincount(row[:k], minlength=10).argmax()
    return result


class ExactKNN:
    def __init__(
        self, k: int = 3, method: Method = "blocked", batch: int = 32, block: int = 4096
    ) -> None:
        if any(type(v) is not int or v <= 0 for v in (k, batch, block)):
            raise ValueError("k and block sizes must be positive integers")
        if method not in ("sort", "heap", "partition", "blocked"):
            raise ValueError("Unknown method")
        self.k, self.method, self.batch, self.block = k, method, batch, block
        self.features: UInt8Array | None = None
        self.labels: Int64Array | None = None
        self.norms: Float64Array | None = None

    def fit(self, images: UInt8Array, labels: Int64Array) -> None:
        features = raw_features(images)
        targets = validate_labels(labels, len(features))
        if self.k > len(features):
            raise ValueError("k exceeds training count")
        self.features, self.labels = features, targets
        norms = np.empty(len(features), dtype=np.float64)
        for start in range(0, len(features), 4096):
            rows = features[start : start + 4096].astype(np.float64)
            norms[start : start + len(rows)] = np.einsum("ij,ij->i", rows, rows)
        self.norms = norms

    def work_buffer_bytes(self, k: int | None = None) -> int:
        """Conservative numeric buffer estimate, not process peak RSS."""
        if self.features is None:
            raise RuntimeError("Fit before prediction")
        count, d = map(int, self.features.shape)
        neighbors = self.k if k is None else k
        b, t = self.batch, min(self.block, count)
        if self.method != "blocked":
            # Widened fit matrix and delta, reduction, selection scratch.
            return 8 * (2 * count * d + 16 * count + d)
        return 8 * (2 * b * t + (b + 2 * t) * d + 24 * (t + neighbors) + 4 * b * neighbors)

    def neighbors(self, images: UInt8Array, k: int | None = None) -> Int64Array:
        if self.features is None or self.norms is None:
            raise RuntimeError("Fit before prediction")
        count = len(self.features)
        k = self.k if k is None else k
        if type(k) is not int or not 0 < k <= count:
            raise ValueError("Invalid neighbor count")
        queries = raw_features(images)
        result = np.empty((len(queries), k), dtype=np.int64)
        if self.method != "blocked":
            rows = self.features.astype(np.float64)
            indices = np.arange(count, dtype=np.int64)
            for i, query in enumerate(queries):
                delta = rows - query
                distances = np.einsum("ij,ij->i", delta, delta)
                result[i] = indices[select_top(distances, indices, k, self.method)]
            return result
        if self.work_buffer_bytes(k) > BUDGET:
            raise ValueError("Blocked KNN exceeds numeric buffer budget")
        for start in range(0, len(queries), self.batch):
            q = queries[start : start + self.batch].astype(np.float64)
            qnorm = np.einsum("ij,ij->i", q, q)
            best_d = np.empty((len(q), 0), dtype=np.float64)
            best_i = np.empty((len(q), 0), dtype=np.int64)
            for offset in range(0, count, self.block):
                t = self.features[offset : offset + self.block].astype(np.float64)
                tile = q @ t.T
                tile *= -2
                tile += qnorm[:, None]
                tile += self.norms[offset : offset + len(t)]
                indices = np.arange(offset, offset + len(t), dtype=np.int64)
                width = min(k, best_d.shape[1] + len(t))
                next_d = np.empty((len(q), width), dtype=np.float64)
                next_i = np.empty((len(q), width), dtype=np.int64)
                for j in range(len(q)):
                    d = np.concatenate((best_d[j], tile[j]))
                    ix = np.concatenate((best_i[j], indices))
                    keep = select_top(d, ix, width)
                    next_d[j], next_i[j] = d[keep], ix[keep]
                best_d, best_i = next_d, next_i
            result[start : start + len(q)] = best_i
        return result

    def predict(self, images: UInt8Array) -> Int64Array:
        if self.labels is None:
            raise RuntimeError("Fit before prediction")
        return vote(self.labels[self.neighbors(images)], self.k)

    def predict_many(self, images: UInt8Array, ks: tuple[int, ...]) -> dict[int, Int64Array]:
        if self.labels is None:
            raise RuntimeError("Fit before prediction")
        if not ks or any(type(k) is not int or k <= 0 for k in ks):
            raise ValueError("Invalid neighbor counts")
        labels = self.labels[self.neighbors(images, max(ks))]
        return {k: vote(labels, k) for k in ks}
