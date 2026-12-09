"""Ten-class metrics with fixed label order and zero-division behavior."""

from typing import Any

import numpy as np

from digitlab.contracts import Int64Array, validate_labels


def classification_metrics(y_true: Int64Array, y_pred: Int64Array) -> dict[str, Any]:
    true = validate_labels(y_true, len(y_true))
    pred = validate_labels(y_pred, len(true))
    matrix = np.bincount(10 * true + pred, minlength=100).reshape(10, 10)
    tp = matrix.diagonal().astype(np.float64)
    actual = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros(10), where=predicted != 0)
    recall = np.divide(tp, actual, out=np.zeros(10), where=actual != 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(10),
        where=(precision + recall) != 0,
    )
    return {
        "count": len(true),
        "accuracy": float(tp.sum() / len(true)),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": matrix.tolist(),
        "per_class": [
            {
                "digit": i,
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(actual[i]),
            }
            for i in range(10)
        ],
    }
