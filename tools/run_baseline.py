"""Run one predeclared baseline on the verified MNIST split."""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import resource
import subprocess
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

from digitlab.algorithms.baselines import build_cnn, build_knn, build_svc
from digitlab.algorithms.naive_knn import NaiveKNN
from digitlab.contracts import (
    PREPROCESSING_VERSION,
    Int64Array,
    cnn_inputs,
    normalized_features,
    raw_features,
    validate_labels,
)
from digitlab.data.loader import MNIST, load_mnist
from digitlab.data.splits import DevelopmentSplit, stratified_split
from digitlab.evaluation.metrics import classification_metrics
from digitlab.evaluation.timing import measure_inference

Array = NDArray[Any]
Predict = Callable[[Array], Int64Array]


def metadata() -> dict[str, Any]:
    cpu = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "unknown",
    )
    return {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu,
        "cpu_affinity": len(os.sched_getaffinity(0)),
        "threads": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "TF_NUM_INTRAOP_THREADS",
                "TF_NUM_INTEROP_THREADS",
                "CUDA_VISIBLE_DEVICES",
            )
        },
        "packages": {
            dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()
        },
        "preprocessing_version": PREPROCESSING_VERSION,
    }


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def predict_batches(predict: Predict, data: Array, size: int = 256) -> Int64Array:
    return np.concatenate([predict(data[i : i + size]) for i in range(0, len(data), size)])


def class_predict(model: Any) -> Predict:
    def predict(values: Array) -> Int64Array:
        return validate_labels(np.asarray(model.predict(values)), len(values))

    return predict


def cnn_scores(model: Any, values: Array) -> NDArray[np.float32]:
    return np.asarray(model(values, training=False), dtype=np.float32)


def cnn_predict(model: Any) -> Predict:
    def predict(values: Array) -> Int64Array:
        return validate_labels(cnn_scores(model, values).argmax(axis=1), len(values))

    return predict


def fit_cnn(
    x: Array, y: Int64Array, v: Array, vy: Int64Array, seed: int, out: Path
) -> tuple[Any, dict[str, Any]]:
    tf = importlib.import_module("tensorflow")
    keras = importlib.import_module("keras")
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    model = build_cnn(seed)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 2
    train = (
        tf.data.Dataset.from_tensor_slices((x, keras.utils.to_categorical(y, 10)))
        .shuffle(len(y), seed=seed, reshuffle_each_iteration=True)
        .batch(32)
        .with_options(options)
    )
    validation = (
        tf.data.Dataset.from_tensor_slices((v, keras.utils.to_categorical(vy, 10)))
        .batch(32)
        .with_options(options)
    )
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=5, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            out / "best.keras", monitor="val_accuracy", mode="max", save_best_only=True
        ),
    ]
    start = perf_counter()
    history = model.fit(
        train, validation_data=validation, epochs=50, callbacks=callbacks, verbose=2
    )
    elapsed = perf_counter() - start
    history_data = {key: [float(z) for z in values] for key, values in history.history.items()}
    (out / "history.json").write_text(json.dumps(history_data, indent=2) + "\n")
    return model, {
        "fit_seconds": elapsed,
        "epochs": len(history_data["val_accuracy"]),
        "best_epoch": int(np.argmax(history_data["val_accuracy"])) + 1,
        "parameters": model.count_params(),
    }


def save_classical(model: Any, path: Path) -> Any:
    # Only load the artifact just produced by this process, never external files.
    joblib = importlib.import_module("joblib")
    joblib.dump(model, path, compress=3)
    return joblib.load(path)


def full_run(
    algorithm: str, seed: int, data: MNIST, split: DevelopmentSplit, out: Path
) -> dict[str, Any]:
    adapt = cnn_inputs if algorithm == "cnn" else normalized_features
    start = perf_counter()
    x = adapt(data.train_images[split.train])
    v = adapt(data.train_images[split.validation])
    y = data.train_labels[split.train]
    vy = data.train_labels[split.validation]
    prep_seconds = perf_counter() - start
    if algorithm == "cnn":
        model, fit_info = fit_cnn(x, y, v, vy, seed, out)
        predict = cnn_predict(model)
        path = out / "best.keras"
        start = perf_counter()
        keras = importlib.import_module("keras")
        restored = keras.models.load_model(path, compile=False, safe_mode=True)
        np.testing.assert_allclose(
            cnn_scores(model, v[:64]), cnn_scores(restored, v[:64]), atol=1e-6, rtol=1e-5
        )
        reloaded = cnn_predict(restored)
    else:
        model = build_knn() if algorithm == "knn" else build_svc()
        start = perf_counter()
        model.fit(x, y)
        fit_info = {"fit_seconds": perf_counter() - start}
        predict = class_predict(model)
        path = out / "model.joblib"
        start = perf_counter()
        reloaded = class_predict(save_classical(model, path))
    np.testing.assert_array_equal(predict(v[:64]), reloaded(v[:64]))
    serialization_seconds = perf_counter() - start
    del predict, model, x, y
    start = perf_counter()
    val_pred = predict_batches(reloaded, v)
    val_seconds = perf_counter() - start
    timing = measure_inference(reloaded, v)
    # Test set is consumed only after model fitting, selection and reload.
    start = perf_counter()
    test = adapt(data.test_images)
    test_prep = perf_counter() - start
    start = perf_counter()
    test_pred = predict_batches(reloaded, test)
    test_seconds = perf_counter() - start
    np.save(out / "validation_predictions.npy", val_pred, allow_pickle=False)
    np.save(out / "test_predictions.npy", test_pred, allow_pickle=False)
    return {
        **fit_info,
        "fit_count": len(split.train),
        "preprocessing_seconds": prep_seconds,
        "test_preprocessing_seconds": test_prep,
        "save_reload_check_seconds": serialization_seconds,
        "validation_prediction_seconds": val_seconds,
        "test_prediction_seconds": test_seconds,
        "validation": classification_metrics(vy, val_pred),
        "test": classification_metrics(data.test_labels, test_pred),
        "timing": timing,
        "artifact": {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)},
        "reload_parity": True,
    }


def subset_run(data: MNIST, split: DevelopmentSplit, out: Path) -> dict[str, Any]:
    x = data.train_images[split.train[:2000]]
    y = data.train_labels[split.train[:2000]]
    v = data.train_images[split.validation[:200]]
    vy = data.train_labels[split.validation[:200]]
    model = NaiveKNN(3)
    start = perf_counter()
    model.fit(x, y)
    naive_fit = perf_counter() - start
    start = perf_counter()
    naive = model.predict(v)
    naive_val = perf_counter() - start

    def naive_predict(values: Array) -> Int64Array:
        return model.predict(values)

    naive_timing = measure_inference(naive_predict, v, calls=20)
    # Persist raw input arrays without pickle, then re-fit and verify parity.
    naive_path = out / "naive_training.npz"
    np.savez_compressed(naive_path, images=x, labels=y)
    restored = NaiveKNN(3)
    with np.load(naive_path, allow_pickle=False) as archive:
        restored.fit(archive["images"], archive["labels"])
    np.testing.assert_array_equal(restored.predict(v[:20]), naive[:20])
    library = build_knn()
    # The paired subset uses raw pixels for both algorithms.
    features = raw_features(x)
    queries = raw_features(v)
    start = perf_counter()
    library.fit(features, y)
    library_fit = perf_counter() - start
    library_predict = class_predict(library)
    start = perf_counter()
    lib = library_predict(queries)
    lib_val = perf_counter() - start
    lib_timing = measure_inference(library_predict, queries, calls=20)
    lib_path = out / "subset_knn.joblib"
    reloaded = class_predict(save_classical(library, lib_path))
    np.testing.assert_array_equal(reloaded(queries[:20]), lib[:20])
    np.save(out / "naive_validation_predictions.npy", naive, allow_pickle=False)
    np.save(out / "library_validation_predictions.npy", lib, allow_pickle=False)
    return {
        "fit_count": len(x),
        "validation_count": len(v),
        "naive": {
            "fit_seconds": naive_fit,
            "validation_prediction_seconds": naive_val,
            "validation": classification_metrics(vy, naive),
            "timing": naive_timing,
            "artifact": {"file": naive_path.name, "sha256": sha256(naive_path)},
        },
        "library": {
            "fit_seconds": library_fit,
            "validation_prediction_seconds": lib_val,
            "validation": classification_metrics(vy, lib),
            "timing": lib_timing,
            "artifact": {"file": lib_path.name, "sha256": sha256(lib_path)},
        },
        "prediction_agreement": float(np.mean(naive == lib)),
        "disagreement_indices": np.flatnonzero(naive != lib).tolist(),
        "reload_parity": True,
        "test": None,
    }


def summary(report: dict[str, Any]) -> dict[str, Any]:
    """Small, machine-readable log record; detailed timing is in the artifact."""

    def compact(item: dict[str, Any]) -> dict[str, Any]:
        result = dict(item)
        if "timing" in result:
            result["timing"] = {
                k: v
                for k, v in result["timing"].items()
                if k not in {"single_latency_ms", "batch_seconds"}
            }
        return result

    result = compact(report)
    for name in ("naive", "library"):
        if name in result:
            result[name] = compact(result[name])
    result["environment"] = {k: v for k, v in result["environment"].items() if k != "packages"}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algorithm", choices=["subset", "knn", "svc", "cnn"])
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, choices=[42, 123, 2026], default=42)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    data = load_mnist(args.archive)
    split = stratified_split(data.train_labels)
    split.write_manifest(out / "split.json", data.sha256)
    environment = metadata()
    report = (
        subset_run(data, split, out)
        if args.algorithm == "subset"
        else full_run(args.algorithm, args.seed, data, split, out)
    )
    report.update(
        algorithm=args.algorithm,
        seed=args.seed,
        dataset_sha256=data.sha256,
        split_seed=split.seed,
        split_sha256=sha256(out / "split.json"),
        environment=environment,
        peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("BASELINE_RESULT " + json.dumps(summary(report), allow_nan=False))


if __name__ == "__main__":
    main()
