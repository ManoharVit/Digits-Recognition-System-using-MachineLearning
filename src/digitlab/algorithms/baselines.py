"""Factories for original classical and CNN baselines."""

import importlib
from typing import Any


def build_knn() -> Any:
    neighbors = importlib.import_module("sklearn.neighbors")
    return neighbors.KNeighborsClassifier(n_neighbors=3, n_jobs=1)


def build_svc() -> Any:
    svm = importlib.import_module("sklearn.svm")
    return svm.SVC(kernel="linear", C=1.0)


def build_cnn(seed: int) -> Any:
    keras = importlib.import_module("keras")
    keras.utils.set_random_seed(seed)
    layers = keras.layers
    model = keras.Sequential(
        [
            keras.Input(shape=(28, 28, 1)),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dropout(0.25),
            layers.Dense(10, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    if model.count_params() != 34826:
        raise RuntimeError("Original CNN parameter count changed")
    return model
