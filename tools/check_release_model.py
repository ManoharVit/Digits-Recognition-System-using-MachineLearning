"""Audit the frozen model and abstention rule; never fit or tune on test."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from digitlab.data.loader import load_mnist
from digitlab.data.splits import stratified_split
from digitlab.evaluation.metrics import classification_metrics
from digitlab.web.service import ABSTAIN_BELOW, load_engine
from tools.run_baseline import metadata


def summarize(scores: Any, labels: Any) -> dict[str, Any]:
    confidence = scores.max(axis=1)
    predictions = scores.argmax(axis=1)
    correct = predictions == labels
    accepted = confidence >= ABSTAIN_BELOW
    ece = 0.0
    for i in range(10):
        mask = (confidence >= i / 10) & (
            (confidence < (i + 1) / 10) if i < 9 else (confidence <= 1)
        )
        if mask.any():
            ece += float(mask.mean()) * abs(
                float(confidence[mask].mean()) - float(correct[mask].mean())
            )
    return {
        "count": len(labels),
        "accuracy": float(correct.mean()),
        "mean_top_score": float(confidence.mean()),
        "ece_10_equal_width": ece,
        "threshold": ABSTAIN_BELOW,
        "coverage": float(accepted.mean()),
        "accepted_count": int(accepted.sum()),
        "accepted_accuracy": float(correct[accepted].mean()) if accepted.any() else None,
        "incorrect_accepted": int((accepted & ~correct).sum()),
        "confusion": classification_metrics(labels, predictions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_mnist(args.archive)
    split = stratified_split(data.train_labels)
    indices = split.calibration
    engine = load_engine(args.models)
    scores = engine.model.scores(data.train_images[indices])
    canonical = summarize(scores, data.train_labels[indices])
    # Deterministic stress sample: first 10 reserved examples per digit.
    chosen = np.concatenate([indices[data.train_labels[indices] == d][:10] for d in range(10)])
    stress: dict[str, Any] = {}
    for angle in (0, 15, -15):
        rows = []
        for index in chosen:
            image = Image.fromarray(255 - data.train_images[index]).resize((112, 112))
            image = image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            prediction = engine.predict(buffer.getvalue())
            rows.append(prediction.class_scores)
        stress[str(angle)] = summarize(np.asarray(rows), data.train_labels[chosen])
    report = {
        "experiment": "reserved_calibration_and_synthetic_stress",
        "environment": metadata(),
        "dataset_sha256": data.sha256,
        "model_sha256": engine.spec.sha256,
        "canonical": canonical,
        "synthetic_external": stress,
        "stress_indices": chosen.tolist(),
        "calibration_fitted": False,
        "official_test_used": False,
    }
    (args.output / "model-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    summary = {**report, "canonical": {k: v for k, v in canonical.items() if k != "confusion"}}
    summary["synthetic_external"] = {
        a: {k: v for k, v in row.items() if k != "confusion"} for a, row in stress.items()
    }
    print("MODEL_AUDIT_RESULT " + json.dumps(summary))


if __name__ == "__main__":
    main()
