"""Evaluate exported models in an independent LiteRT-only process."""

import argparse
import importlib.util
import json
import resource
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from digitlab.contracts import PREPROCESSING_VERSION, cnn_inputs
from digitlab.data.loader import load_mnist
from digitlab.data.splits import stratified_split
from digitlab.evaluation.metrics import classification_metrics
from digitlab.evaluation.timing import measure_inference
from digitlab.inference.lite import LiteModel
from tools.run_baseline import metadata, sha256


def comparison(actual: Any, expected: Any) -> dict[str, float]:
    return {
        "class_agreement": float(np.mean(actual.argmax(axis=1) == expected.argmax(axis=1))),
        "max_absolute_score_error": float(np.max(np.abs(actual - expected))),
        "mean_absolute_score_error": float(np.mean(np.abs(actual - expected))),
    }


def compact(report: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in report.items()
        if key not in ("single_latency_ms", "batch_seconds")
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root, out = args.export_dir, args.output
    out.mkdir(parents=True, exist_ok=False)
    if importlib.util.find_spec("tensorflow") or importlib.util.find_spec("keras"):
        raise RuntimeError("Runtime must not contain TensorFlow or Keras")
    manifest = json.loads((root / "manifest.json").read_text())
    data = load_mnist(args.archive)
    split = stratified_split(data.train_labels)
    split.write_manifest(out / "split.json", data.sha256)
    if (
        manifest["dataset_sha256"] != data.sha256
        or manifest["split_sha256"] != sha256(out / "split.json")
        or manifest["preprocessing_version"] != PREPROCESSING_VERSION
        or manifest["environment"]["git_commit"] != metadata()["git_commit"]
    ):
        raise RuntimeError("Export provenance mismatch")
    reference = {}
    for part in ("validation", "test"):
        name = f"keras_{part}_scores.npy"
        if sha256(root / name) != manifest["reference_scores"][name]:
            raise RuntimeError("Reference score hash mismatch")
        reference[part] = np.load(root / name, allow_pickle=False)
    v = cnn_inputs(data.train_images[split.validation])
    vy = data.train_labels[split.validation]
    test = cnn_inputs(data.test_images)
    rows: dict[str, Any] = {}
    predictions: dict[str, Any] = {}
    for candidate in manifest["exports"]:
        name = candidate["name"]
        if candidate["status"] != "converted":
            rows[name] = candidate
            continue
        try:
            path = root / f"{name}.tflite"
            if path.stat().st_size != candidate["bytes"]:
                raise RuntimeError("Model size mismatch")
            start = perf_counter()
            model = LiteModel(path, candidate["sha256"])
            load_s = perf_counter() - start
            if name.startswith("int8") and (
                model.input["dtype"] != "int8" or model.output["dtype"] != "int8"
            ):
                raise ValueError("Expected full INT8 I/O")
            if name in ("fp32", "fp16") and (
                model.input["dtype"] != "float32" or model.output["dtype"] != "float32"
            ):
                raise ValueError("Expected float32 I/O")
            val_scores = model.scores_normalized(v)
            # Check the public canonical uint8 path against the normalized adapter.
            np.testing.assert_allclose(
                model.scores(data.train_images[split.validation[:8]]), val_scores[:8], atol=1e-7
            )

            def predict(values: Any, current: LiteModel = model) -> Any:
                return current.scores_normalized(values).argmax(axis=1)

            timing = measure_inference(predict, v)
            rows[name] = {
                **candidate,
                "status": "evaluated",
                "load_seconds": load_s,
                "input": model.input,
                "output": model.output,
                "validation": classification_metrics(vy, val_scores.argmax(axis=1)),
                "validation_vs_keras": comparison(val_scores, reference["validation"]),
                "timing": timing,
            }
            predictions[name] = val_scores
        except (ValueError, RuntimeError, OSError, AssertionError) as exc:
            if name == "fp32":
                raise
            rows[name] = {**candidate, "status": "runtime_failed", "error": str(exc)}
    fp32 = rows["fp32"]
    eligible = []
    for name, row in rows.items():
        if row["status"] != "evaluated":
            continue
        row["size_reduction"] = 1 - row["bytes"] / fp32["bytes"]
        row["validation_loss_pp"] = (
            fp32["validation"]["accuracy"] - row["validation"]["accuracy"]
        ) * 100
        row["validation_vs_fp32"] = comparison(predictions[name], predictions["fp32"])
        if name.startswith("int8") and (
            row["validation_loss_pp"] <= 0.3 + 1e-9
            and row["size_reduction"] >= 0.5
            and row["timing"]["p95_ms"] < 50
        ):
            eligible.append(name)
    selected = min(
        eligible,
        key=lambda name: (
            -rows[name]["validation"]["accuracy"],
            rows[name]["bytes"],
            len(rows[name]["representative_indices"]),
        ),
        default="fp32",
    )
    # Validation selection is frozen. Evaluate all predeclared exports for reporting.
    test_scores: dict[str, Any] = {}
    for name, row in rows.items():
        if row["status"] != "evaluated":
            continue
        model = LiteModel(root / f"{name}.tflite", row["sha256"])
        start = perf_counter()
        scores = model.scores_normalized(test)
        row["test_prediction_seconds"] = perf_counter() - start
        row["test"] = classification_metrics(data.test_labels, scores.argmax(axis=1))
        row["test_vs_keras"] = comparison(scores, reference["test"])
        test_scores[name] = scores
        np.save(out / f"{name}_test_scores.npy", scores, allow_pickle=False)
    for name, row in rows.items():
        if row["status"] == "evaluated":
            row["test_loss_pp"] = (fp32["test"]["accuracy"] - row["test"]["accuracy"]) * 100
            row["test_vs_fp32"] = comparison(test_scores[name], test_scores["fp32"])
    fp32_ok = (
        fp32["test"]["accuracy"] >= 0.988
        and fp32["timing"]["p95_ms"] < 50
        and all(
            fp32[f"{part}_vs_keras"]["class_agreement"] >= 0.999
            and fp32[f"{part}_vs_keras"]["max_absolute_score_error"] <= 0.001
            for part in ("validation", "test")
        )
    )
    selected_row = rows[selected]
    int8_ok = selected != "fp32" and (
        selected_row["test_loss_pp"] <= 0.3 + 1e-9 and selected_row["test"]["accuracy"] >= 0.988
    )
    default = selected if int8_ok else "fp32"
    result = {
        "experiment": "lite_runtime",
        "source_manifest_sha256": sha256(root / "manifest.json"),
        "dataset_sha256": data.sha256,
        "split_sha256": sha256(out / "split.json"),
        "environment": metadata(),
        "tensorflow_present": False,
        "keras_present": False,
        "models": rows,
        "validation_selected": selected,
        "default": default if fp32_ok else None,
        "fp32_gate": fp32_ok,
        "int8_gate": int8_ok,
        "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    (out / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    summary = {
        **result,
        "models": {
            name: {**row, "timing": compact(row["timing"])} if "timing" in row else row
            for name, row in rows.items()
        },
    }
    print("LITE_RUNTIME_RESULT " + json.dumps(summary, allow_nan=False))
    if not fp32_ok:
        raise RuntimeError("Mandatory FP32 runtime gate failed")


if __name__ == "__main__":
    main()
