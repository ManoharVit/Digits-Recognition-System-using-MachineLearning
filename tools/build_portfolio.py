"""Build static site from the verified FP32 release and committed evidence."""

import argparse
import hashlib
import importlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from digitlab.data.loader import load_mnist
from digitlab.data.splits import stratified_split
from digitlab.web.service import SPECS, load_engine

ROOT = Path(__file__).resolve().parents[1]


def build(models: Path, archive: Path, out: Path, evidence: Path) -> None:
    spec = SPECS["fp32"]
    raw = (models / spec.filename).read_bytes()
    if len(raw) != spec.size or hashlib.sha256(raw).hexdigest() != spec.sha256:
        raise ValueError("FP32 release hash mismatch")
    runtime = importlib.import_module("ai_edge_litert.interpreter")
    interpreter = runtime.Interpreter(model_content=raw, experimental_preserve_all_tensors=True)
    interpreter.allocate_tensors()
    expected = {
        "w1": (32, 3, 3, 1),
        "b1": (32,),
        "w2": (64, 3, 3, 32),
        "b2": (64,),
        "w3": (10, 1600),
        "b3": (10,),
    }
    weights: dict[str, Any] = {"source_sha256": spec.sha256}
    for name, shape in expected.items():
        candidates = [
            d
            for d in interpreter.get_tensor_details()
            if tuple(d["shape"]) == shape and d["dtype"] == np.float32
        ]
        if len(candidates) != 1:
            raise RuntimeError(f"Unexpected tensor candidates for {name}: {candidates}")
        tensor = interpreter.get_tensor(candidates[0]["index"])
        if not np.isfinite(tensor).all():
            raise ValueError("Nonfinite model weights")
        weights[name] = tensor.reshape(-1).tolist()
    shutil.copytree(ROOT / "site", out)
    (out / "weights.json").write_text(json.dumps(weights, separators=(",", ":")))
    shutil.copyfile(ROOT / "docs" / "MODEL-LICENSE.md", out / "MODEL-LICENSE.md")
    (out / ".nojekyll").touch()
    data = load_mnist(archive)
    split = stratified_split(data.train_labels)
    idx = np.concatenate(
        [split.calibration[data.train_labels[split.calibration] == i][:10] for i in range(10)]
    )
    images = data.train_images[idx]
    scores = load_engine(models, "fp32").model.scores(images)
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "reference.json").write_text(
        json.dumps(
            {
                "indices": idx.tolist(),
                "labels": data.train_labels[idx].tolist(),
                "pixels": images.reshape(-1, 784).tolist(),
                "scores": scores.tolist(),
            }
        )
    )
    # Use actual data fixture for the browser upload checks, not shipped on Pages.
    # Pick a high-score class-7 fixture for functional integration, not accuracy estimation.
    best = 70 + int(np.argmax(scores[70:80, 7]))
    sample = Image.fromarray(255 - images[best]).resize((280, 280))
    sample.save(evidence / "fixture.png")
    sample.save(evidence / "fixture.jpg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    build(args.models, args.archive, args.output, args.evidence)


if __name__ == "__main__":
    main()
