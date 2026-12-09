"""Fixed HOG features and scalable linear SVM factory."""

import importlib
from typing import Any

import numpy as np

from digitlab.contracts import Float32Array, UInt8Array, canonical_batch


def hog_features(images: UInt8Array) -> Float32Array:
    cv2 = importlib.import_module("cv2")
    descriptor = cv2.HOGDescriptor((28, 28), (8, 8), (4, 4), (4, 4), 9)
    batch = canonical_batch(images)
    result = np.empty((len(batch), descriptor.getDescriptorSize()), dtype=np.float32)
    for i, image in enumerate(batch):
        result[i] = descriptor.compute(np.ascontiguousarray(image)).reshape(-1)
    return result


def build_linear_svc(c: float) -> Any:
    svm = importlib.import_module("sklearn.svm")
    return svm.LinearSVC(C=c, dual=False, random_state=42, max_iter=5000)
