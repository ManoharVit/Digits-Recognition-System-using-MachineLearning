"""Run frozen CNN screen, then export one validation-selected checkpoint."""

import argparse
import importlib
import json
import resource
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from digitlab.algorithms.baselines import build_cnn
from digitlab.contracts import PREPROCESSING_VERSION, cnn_inputs
from digitlab.data.loader import load_mnist
from digitlab.data.splits import stratified_split
from digitlab.evaluation.metrics import classification_metrics
from tools.run_baseline import metadata, sha256

NAMES = ("cnn00", "cnn01", "cnn02")


def scores(model: Any, values: Any) -> Any:
    return np.concatenate(
        [np.asarray(model(values[i : i + 256], training=False)) for i in range(0, len(values), 256)]
    )


def train_one(
    name: str, x: Any, y: Any, v: Any, vy: Any, out: Path, tf: Any, keras: Any
) -> dict[str, Any]:
    keras.backend.clear_session()
    model = build_cnn(42)
    if name != "cnn00":
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    else:
        y = keras.utils.to_categorical(y, 10)
        vy = keras.utils.to_categorical(vy, 10)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 2
    train = tf.data.Dataset.from_tensor_slices((x, y))
    train = train.shuffle(len(x), seed=42, reshuffle_each_iteration=True).batch(32)
    if name == "cnn02":
        rotate = keras.layers.RandomRotation(
            10 / 360, fill_mode="constant", fill_value=0, seed=42
        )
        translate = keras.layers.RandomTranslation(
            2 / 28, 2 / 28, fill_mode="constant", fill_value=0, seed=43
        )

        def augment(images: Any, labels: Any) -> tuple[Any, Any]:
            return translate(rotate(images, training=True), training=True), labels

        train = train.map(augment, num_parallel_calls=1)
    train = train.with_options(options)
    validation = tf.data.Dataset.from_tensor_slices((v, vy)).batch(32).with_options(options)
    path = out / f"{name}.keras"
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=5, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            path, monitor="val_accuracy", mode="max", save_best_only=True
        ),
    ]
    start = perf_counter()
    history = model.fit(
        train, validation_data=validation, epochs=50, callbacks=callbacks, verbose=2
    )
    elapsed = perf_counter() - start
    h = {key: [float(z) for z in values] for key, values in history.history.items()}
    (out / f"{name}_history.json").write_text(json.dumps(h, indent=2) + "\n")
    restored = keras.models.load_model(path, compile=False, safe_mode=True)
    np.testing.assert_allclose(
        scores(model, v[:64]), scores(restored, v[:64]), rtol=1e-5, atol=1e-6
    )
    pred = scores(restored, v).argmax(axis=1)
    labels = vy.argmax(axis=1) if name == "cnn00" else vy
    return {
        "name": name,
        "seed": 42,
        "parameters": int(model.count_params()),
        "epochs": len(h["val_accuracy"]),
        "best_epoch": int(np.argmax(h["val_accuracy"])) + 1,
        "fit_seconds": elapsed,
        "validation": classification_metrics(labels, pred),
        "artifact": {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)},
        "reload_parity": True,
    }


def export(
    model: Any, x: Any, fit_indices: Any, out: Path, tf: Any
) -> list[dict[str, Any]]:
    saved = out / "saved_model"
    model.export(
        saved, format="tf_saved_model", input_signature=[tf.TensorSpec((1, 28, 28, 1), tf.float32)]
    )
    results = []
    settings = (("fp32", 0), ("fp16", 0), ("int8_100", 100), ("int8_300", 300), ("int8_500", 500))
    for name, count in settings:
        path = out / f"{name}.tflite"
        row: dict[str, Any] = {"name": name, "representative_indices": fit_indices[:count].tolist()}
        start = perf_counter()
        try:
            converter = tf.lite.TFLiteConverter.from_saved_model(str(saved))
            if name != "fp32":
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
            if name == "fp16":
                converter.target_spec.supported_types = [tf.float16]
            if count:

                def representative(n: int = count) -> Any:
                    for i in range(n):
                        yield [x[i : i + 1]]

                converter.representative_dataset = representative
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                converter.inference_input_type = tf.int8
                converter.inference_output_type = tf.int8
            path.write_bytes(converter.convert())
            row.update(
                status="converted",
                file=path.name,
                bytes=path.stat().st_size,
                sha256=sha256(path),
            )
        except (ValueError, RuntimeError, OSError) as exc:
            if name == "fp32":
                raise
            row.update(status="conversion_failed", error=str(exc))
        row["conversion_seconds"] = perf_counter() - start
        results.append(row)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    data = load_mnist(args.archive)
    split = stratified_split(data.train_labels)
    split.write_manifest(out / "split.json", data.sha256)
    x, y = cnn_inputs(data.train_images[split.train]), data.train_labels[split.train]
    v, vy = cnn_inputs(data.train_images[split.validation]), data.train_labels[split.validation]
    tf = importlib.import_module("tensorflow")
    keras = importlib.import_module("keras")
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    candidates = [train_one(name, x, y, v, vy, out, tf, keras) for name in NAMES]
    selected = max(candidates, key=lambda row: row["validation"]["accuracy"])
    chosen = selected["name"]
    # Selection is frozen before any official test prediction.
    test = cnn_inputs(data.test_images)
    for row in candidates:
        keras.backend.clear_session()
        path = out / row["artifact"]["file"]
        model = keras.models.load_model(path, compile=False, safe_mode=True)
        val_scores, test_scores = scores(model, v), scores(model, test)
        row["test"] = classification_metrics(data.test_labels, test_scores.argmax(axis=1))
        if row["name"] == chosen:
            np.save(out / "keras_validation_scores.npy", val_scores, allow_pickle=False)
            np.save(out / "keras_test_scores.npy", test_scores, allow_pickle=False)
    keras.backend.clear_session()
    path = out / selected["artifact"]["file"]
    model = keras.models.load_model(path, compile=False, safe_mode=True)
    exports = export(model, x, split.train, out, tf)
    report = {
        "experiment": "cnn_training_export",
        "dataset_sha256": data.sha256,
        "split_sha256": sha256(out / "split.json"),
        "preprocessing_version": PREPROCESSING_VERSION,
        "environment": metadata(),
        "candidates": candidates,
        "selected": chosen,
        "selected_checkpoint": selected["artifact"],
        "exports": exports,
        "reference_scores": {
            name: sha256(out / name)
            for name in ("keras_validation_scores.npy", "keras_test_scores.npy")
        },
        "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    (out / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("CNN_EXPORT_RESULT " + json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
