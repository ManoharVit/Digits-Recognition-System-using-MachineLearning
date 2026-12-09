"""Paired classical ML experiments; no CNN training or test-driven tuning."""

import argparse
import importlib
import json
import resource
import warnings
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from digitlab.algorithms.baselines import build_knn, build_svc
from digitlab.algorithms.classical_features import build_linear_svc, hog_features
from digitlab.algorithms.exact_knn import BUDGET, ExactKNN, Method
from digitlab.algorithms.naive_knn import NaiveKNN
from digitlab.contracts import normalized_features, raw_features
from digitlab.data.loader import MNIST, load_mnist
from digitlab.data.splits import DevelopmentSplit, stratified_split
from digitlab.evaluation.metrics import classification_metrics
from digitlab.evaluation.timing import measure_inference
from tools.run_baseline import class_predict, metadata, predict_batches, save_classical, sha256

KS = (3, 5, 7, 9, 15, 19)


def subset(data: MNIST, split: DevelopmentSplit, out: Path) -> dict[str, Any]:
    x = data.train_images[split.train[:2000]]
    y = data.train_labels[split.train[:2000]]
    v = data.train_images[split.validation[:200]]
    vy = data.train_labels[split.validation[:200]]
    methods: tuple[Method, ...] = ("sort", "heap", "partition", "blocked")
    models: dict[str, Any] = {"naive": NaiveKNN(3)}
    models.update({method: ExactKNN(3, method) for method in methods})
    models["library"] = build_knn()
    results: dict[str, Any] = {}
    reference = None
    for name, model in models.items():
        fit_x = raw_features(x) if name == "library" else x
        q = raw_features(v) if name == "library" else v
        start = perf_counter()
        model.fit(fit_x, y)
        fit_s = perf_counter() - start
        predict = class_predict(model)
        times = []
        for _ in range(3):
            start = perf_counter()
            pred = predict(q)
            times.append(perf_counter() - start)
        if reference is None:
            reference = pred.copy()
        agreement = float(np.mean(reference == pred))
        if name != "library":
            np.testing.assert_array_equal(reference, pred)
        timing = measure_inference(predict, q, calls=20)
        results[name] = {
            "fit_seconds": fit_s,
            "validation_seconds": float(np.median(times)),
            "validation_repetitions_seconds": times,
            "validation": classification_metrics(vy, pred),
            "reference_agreement": agreement,
            "timing": timing,
        }
        if isinstance(model, ExactKNN):
            results[name]["numeric_buffer_bytes"] = model.work_buffer_bytes()
        np.save(out / f"{name}_predictions.npy", pred, allow_pickle=False)
    baseline = results["naive"]["validation_seconds"]
    for row in results.values():
        row["speedup_vs_naive"] = baseline / row["validation_seconds"]
    return {"fit_count": len(x), "validation_count": len(v), "methods": results}


def model_report(
    predict: Any, v: Any, vy: Any, test: Any, ty: Any, out: Path, name: str
) -> dict[str, Any]:
    start = perf_counter()
    val_pred = predict_batches(predict, v)
    val_s = perf_counter() - start
    timing = measure_inference(predict, v)
    start = perf_counter()
    test_pred = predict_batches(predict, test)
    test_s = perf_counter() - start
    np.save(out / f"{name}_validation.npy", val_pred, allow_pickle=False)
    np.save(out / f"{name}_test.npy", test_pred, allow_pickle=False)
    return {
        "validation": classification_metrics(vy, val_pred),
        "test": classification_metrics(ty, test_pred),
        "validation_seconds": val_s,
        "test_seconds": test_s,
        "timing": timing,
    }


def full_knn(data: MNIST, split: DevelopmentSplit, out: Path) -> dict[str, Any]:
    x, y = data.train_images[split.train], data.train_labels[split.train]
    v, vy = data.train_images[split.validation], data.train_labels[split.validation]
    start = perf_counter()
    exact = ExactKNN()
    exact.fit(x, y)
    fit_s = perf_counter() - start
    budget = exact.work_buffer_bytes(19)
    assert budget <= BUDGET
    # Reference check uses the identical fit matrix; no test-based selection.
    naive = NaiveKNN()
    naive.fit(x, y)
    np.testing.assert_array_equal(exact.predict(v[:8]), naive.predict(v[:8]))
    del naive
    start = perf_counter()
    repeated = {k: exact.predict_many(v[:200], (k,))[k] for k in KS}
    repeated_s = perf_counter() - start
    start = perf_counter()
    shared = exact.predict_many(v[:200], KS)
    shared_s = perf_counter() - start
    for k in KS:
        np.testing.assert_array_equal(repeated[k], shared[k])
    path = out / "exact_training.npz"
    np.savez_compressed(path, images=x, labels=y)
    restored = ExactKNN()
    with np.load(path, allow_pickle=False) as archive:
        restored.fit(archive["images"], archive["labels"])
    np.testing.assert_array_equal(exact.predict(v[:20]), restored.predict(v[:20]))
    del restored
    a = model_report(exact.predict, v, vy, data.test_images, data.test_labels, out, "exact")
    a.update(
        fit_seconds=fit_s,
        numeric_buffer_bytes=budget,
        artifact={"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)},
        reload_parity=True,
    )
    features, queries, test = (
        normalized_features(x),
        normalized_features(v),
        normalized_features(data.test_images),
    )
    library = build_knn()
    start = perf_counter()
    library.fit(features, y)
    fit_s = perf_counter() - start
    path = out / "library.joblib"
    loaded = save_classical(library, path)
    np.testing.assert_array_equal(loaded.predict(queries[:20]), library.predict(queries[:20]))
    b = model_report(class_predict(loaded), queries, vy, test, data.test_labels, out, "library")
    b.update(
        fit_seconds=fit_s,
        artifact={"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)},
        reload_parity=True,
    )
    agreement = {}
    for part in ("validation", "test"):
        p = np.load(out / f"exact_{part}.npy", allow_pickle=False)
        q = np.load(out / f"library_{part}.npy", allow_pickle=False)
        agreement[part] = float(np.mean(p == q))
    return {
        "exact": a,
        "library": b,
        "agreement": agreement,
        "full_reference_check_count": 8,
        "prefix": {
            "ks": KS,
            "queries": 200,
            "repeated_seconds": repeated_s,
            "shared_seconds": shared_s,
            "speedup": repeated_s / shared_s,
            "parity": True,
        },
    }


def pca_knn(data: MNIST, split: DevelopmentSplit, out: Path) -> dict[str, Any]:
    decomposition = importlib.import_module("sklearn.decomposition")
    x = normalized_features(data.train_images[split.train])
    v = normalized_features(data.train_images[split.validation])
    y, vy = data.train_labels[split.train], data.train_labels[split.validation]
    raw = build_knn()
    start = perf_counter()
    raw.fit(x, y)
    raw_fit_s = perf_counter() - start
    raw_result = model_report(
        class_predict(raw),
        v,
        vy,
        normalized_features(data.test_images),
        data.test_labels,
        out,
        "raw",
    )
    raw_result["fit_seconds"] = raw_fit_s
    del raw
    results = []
    selected: tuple[Any, Any] | None = None
    best = -1.0
    best_row: dict[str, Any] = {}
    for d in (64, 128):
        pca = decomposition.PCA(n_components=d, svd_solver="randomized", random_state=42)
        start = perf_counter()
        features = pca.fit_transform(x)
        transform_fit_s = perf_counter() - start
        start = perf_counter()
        queries = pca.transform(v)
        transform_val_s = perf_counter() - start
        model = build_knn()
        start = perf_counter()
        model.fit(features, y)
        fit_s = perf_counter() - start
        start = perf_counter()
        pred = predict_batches(class_predict(model), queries)
        val_s = perf_counter() - start
        row: dict[str, Any] = {
            "dimensions": d,
            "pca_fit_transform_seconds": transform_fit_s,
            "validation_transform_seconds": transform_val_s,
            "fit_seconds": fit_s,
            "validation_seconds": val_s,
            "validation": classification_metrics(vy, pred),
            "variance_explained": float(pca.explained_variance_ratio_.sum()),
        }
        results.append(row)
        if row["validation"]["accuracy"] > best:
            best, selected, best_row = row["validation"]["accuracy"], (pca, model), row
    assert selected is not None
    path = out / "pca_knn.joblib"
    pca, model = save_classical(selected, path)
    np.testing.assert_array_equal(
        model.predict(pca.transform(v[:20])),
        selected[1].predict(selected[0].transform(v[:20])),
    )

    def predict(values: Any) -> Any:
        return model.predict(pca.transform(values))

    result = model_report(
        predict, v, vy, normalized_features(data.test_images), data.test_labels, out, "pca"
    )
    result.update(
        dimensions=best_row["dimensions"],
        artifact={"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)},
        reload_parity=True,
    )
    return {"raw_reference": raw_result, "candidates": results, "selected": result}


def svm_experiment(data: MNIST, split: DevelopmentSplit, out: Path) -> dict[str, Any]:
    x, y = data.train_images[split.train], data.train_labels[split.train]
    v, vy = data.train_images[split.validation], data.train_labels[split.validation]
    train, val = normalized_features(x), normalized_features(v)
    test = normalized_features(data.test_images)
    svc = build_svc()
    start = perf_counter()
    svc.fit(train, y)
    fit_s = perf_counter() - start
    path = out / "svc.joblib"
    loaded = save_classical(svc, path)
    np.testing.assert_array_equal(loaded.predict(val[:20]), svc.predict(val[:20]))
    baseline = model_report(class_predict(loaded), val, vy, test, data.test_labels, out, "svc")
    baseline.update(
        fit_seconds=fit_s,
        artifact={"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)},
        reload_parity=True,
    )
    del svc, loaded
    rows: dict[str, Any] = {}
    for name in ("raw", "hog"):
        if name == "hog":
            start = perf_counter()
            fit_x, val_x = hog_features(x), hog_features(v)
            prep = perf_counter() - start
        else:
            fit_x, val_x, prep = train, val, 0.0
        trials = []
        best = -1.0
        selected = None
        chosen: dict[str, Any] = {}
        start_search = perf_counter()
        for c in (0.01, 0.1, 1.0, 10.0):
            model = build_linear_svc(c)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                start = perf_counter()
                model.fit(fit_x, y)
                elapsed = perf_counter() - start
            start = perf_counter()
            pred = model.predict(val_x)
            val_s = perf_counter() - start
            metrics = classification_metrics(vy, pred)
            row = {
                "C": c,
                "fit_seconds": elapsed,
                "validation_seconds": val_s,
                "validation": metrics,
                "iterations": int(model.n_iter_),
                "warnings": [str(w.message) for w in caught],
            }
            trials.append(row)
            if metrics["accuracy"] > best:
                best, selected, chosen = metrics["accuracy"], model, row
        search_s = perf_counter() - start_search
        assert selected is not None
        path = out / f"{name}_linear.joblib"
        loaded = save_classical(selected, path)
        np.testing.assert_array_equal(loaded.predict(val_x[:20]), selected.predict(val_x[:20]))
        start = perf_counter()
        test_x = hog_features(data.test_images) if name == "hog" else test
        test_prep = perf_counter() - start
        result = model_report(class_predict(loaded), val_x, vy, test_x, data.test_labels, out, name)
        result.update(
            C=chosen["C"],
            fit_seconds=chosen["fit_seconds"],
            search_seconds=search_s,
            feature_train_validation_seconds=prep,
            feature_test_seconds=test_prep,
            artifact={"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)},
            reload_parity=True,
            fit_speedup=fit_s / chosen["fit_seconds"],
            accuracy_loss_pp=(baseline["test"]["accuracy"] - result["test"]["accuracy"]) * 100,
        )
        rows[name] = {"candidates": trials, "selected": result}
    return {"svc": baseline, **rows}


def summarize(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: summarize(v)
            for k, v in value.items()
            if k not in ("single_latency_ms", "batch_seconds", "packages")
        }
    if isinstance(value, list):
        return [summarize(v) for v in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["subset", "full_knn", "pca", "svm"])
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    data = load_mnist(args.archive)
    split = stratified_split(data.train_labels)
    split.write_manifest(out / "split.json", data.sha256)
    functions = {"subset": subset, "full_knn": full_knn, "pca": pca_knn, "svm": svm_experiment}
    report = functions[args.experiment](data, split, out)
    report.update(
        experiment=args.experiment,
        dataset_sha256=data.sha256,
        split_sha256=sha256(out / "split.json"),
        environment=metadata(),
        peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("OPTIMIZATION_RESULT " + json.dumps(summarize(report), allow_nan=False))


if __name__ == "__main__":
    main()
