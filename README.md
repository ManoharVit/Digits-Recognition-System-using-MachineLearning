# DigitLab — Handwritten Digit Recognition

Research and local single-digit inference, version 0.1.0.
[Release downloads](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/releases/tag/v0.1.0).
Original academic implementation preserved byte-for-byte in [legacy/](legacy/).
The modern root scripts and [reproducible notebook](Digits_Recognition%20%282%29.ipynb)
use the optimized package.

## Quick start (Linux x86-64, Python 3.11)

Install Git, uv 0.10.0 and authenticated GitHub CLI. From a clone:

```bash
git switch --detach v0.1.0
uv sync --locked --no-dev --extra inference --extra web
mkdir -p artifacts/models
gh release download v0.1.0 --pattern "*.tflite" --pattern "MODEL-SHA256SUMS" -D artifacts/models
(cd artifacts/models && sha256sum --check MODEL-SHA256SUMS)
uv run --no-sync python -m digitlab.web --model-dir artifacts/models
```

Open http://127.0.0.1:8765. Draw with a mouse, pen or touch, or upload a
PNG/JPEG image (single digit). Predict explicitly; inspect raw class scores,
the 28x28 canonical preview, model identity and timings. Scores are not
calibrated probabilities. The application can run offline after setup.
Release assets preserve the exact verified model binaries. The service checks
pinned model size, SHA-256 and tensor metadata before loading. Never use
arbitrary model files. For historical reproducibility, the original Phase 5
archive can still be provisioned with tools.provision_models while available.

CLI: add `--predict digit.png` to the launch command. Use `--model fp32`
for the explicitly verified fallback. Missing selected model leaves the
service unready. No account, password, token, database or cloud inference.

## Verified historical research results

| Model | MNIST test accuracy |
|---|---:|
| Linear SVC | 93.89% |
| Library KNN | 96.80% |
| PCA-128 KNN | 97.00% |
| HOG + LinearSVC | 98.73% |
| Augmented CNN (single seed) | 99.32% |
| Selected LiteRT INT8-300 | 99.30% |

INT8-300: 41,024 bytes, 71.16% smaller than FP32 LiteRT export; 0.02
percentage-point accuracy loss; Phase 5 warm P95 0.0648 ms on the recorded
reference CPU. Final RC1 local HTTP P95 2.200 ms. Separate experimental
hardware and protocols; not external-handwriting or remote-service claims.

## Project website and reports

The static portfolio and browser-only FP32 demo are built by GitHub Actions.
[Project website](https://manoharvit.github.io/Digits-Recognition-System-using-MachineLearning/) · [Browser-only demo](https://manoharvit.github.io/Digits-Recognition-System-using-MachineLearning/#demo) (deployment status is tracked in [Actions](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/workflows/portfolio.yml)).
[Technical report (PDF)](reports/portfolio/report.pdf) · [DOCX](reports/portfolio/report.docx) · [Architecture](reports/portfolio/architecture.svg) · [Accuracy chart](reports/portfolio/accuracy.svg) · [Desktop screenshot](reports/portfolio/desktop.png) · [Mobile screenshot](reports/portfolio/mobile.png).
The local INT8 application remains the reference deployment. Browser resampling
is separately versioned; the browser demo does not send image pixels to a server.

## Reproduce research

Notebook setup: `uv sync --locked --extra classical --extra inference --extra web`,
then `uv pip install nbconvert==7.16.6 ipykernel==6.29.5` and
`uv run --no-sync jupyter nbconvert --to notebook --execute 'Digits_Recognition (2).ipynb' --output executed.ipynb`.
The notebook reads actual committed benchmark reports and runs a small parity check.

Install only required extras: `uv sync --locked --extra classical` or
`uv sync --locked --extra training`. Official MNIST archive URL and
SHA-256 are in `digitlab.data.loader`. Obtain the archive from its original
source, not this repository. The original 60k development images are
split 48k/6k/6k (training/validation/reserved calibration); official 10k
test is separate. Review the protocols before executing the runners:

- [Phase 1 foundation](docs/phase-1.md), [Phase 2 correctness](docs/phase-2.md)
- [Phase 3 baseline protocol](docs/phase-3.md) and [measured results](reports/baseline/results.md)
- [Phase 4 optimization protocol](docs/phase-4.md) and [measured results](reports/optimization/results.md)
- [Phase 5 CNN protocol](docs/phase-5.md) and [measured results](reports/lightweight/results.md)
- [Phase 6 application protocol](docs/phase-6.md) and [measured results](reports/application/results.md)
- [Phase 7 validation plan](docs/phase-7.md) and [release checklist](docs/release-checklist.md)

```bash
uv sync --locked --all-extras
uv run --no-sync ruff check src tools tests
uv run --no-sync ruff format --check src tools tests
uv run --no-sync mypy
uv run --no-sync python -m pytest
uv build --wheel
```

## Security and limitations

[Security policy](SECURITY.md) · [Model card](docs/model-card.md) ·
[Third-party notices](docs/third-party-notices.md) · [Changelog](CHANGELOG.md).
Loopback-only; do not expose through a public interface or reverse proxy.
The model is limited to single digits; no reliable OOD or multiple-digit
rejection, physical mobile or independent handwriting accuracy claims.
[MIT software license](LICENSE). [Model weights and attribution](docs/MODEL-LICENSE.md)
are separately identified as CC BY-SA 3.0 to the extent of owner-held rights.
MNIST and other third-party materials retain applicable upstream terms.
