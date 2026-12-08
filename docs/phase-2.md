# Phase 2 — correctness and preprocessing

## Plan and scope

1. Establish array contracts and deterministic data loading/splitting.
2. Implement bounded external image decoding and foreground normalization.
3. Add regression tests, official-data smoke verification and locked CI.
4. Review the final branch and report actual results.

No training, classifiers, model artifacts, deployment or Phase 3 work.

## Contracts

Canonical image: 28 x 28 uint8, bright foreground on dark background.
Batch: (N, 28, 28), N > 0. Labels: 1D integer 0–9.
Raw KNN inputs: (N, 784) uint8. Linear SVM: (N, 784) float32 in [0, 1].
CNN: (N, 28, 28, 1) float32 in [0, 1]. Adapters return independent arrays.
MNIST images are already canonical; do not recrop them.

## Dataset

The official archive URL and SHA-256 are published by Keras in
https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py.
Load a local verified archive with allow_pickle=False. No implicit download.
Official train and test sizes are 60,000 and 10,000. Only training labels
enter the split algorithm: 48,000 fit, 6,000 validation, 6,000 calibration.
A fixed seed (42 by default) and largest-remainder class quotas create
exact-size stratified splits. Persist actual indices and archive hash,
not just the seed. The historical test set was previously used for KNN
selection; it is not a genuinely unseen project-wide benchmark.

## External images

Encoded limit 5 MiB, decoded limit 4,000,000 pixels. PNG/JPEG only, one frame.
Apply EXIF orientation; alpha composites onto white (canvas must be opaque).
Estimate polarity from border median; use a fixed contrast threshold of 24
to locate foreground; keep grayscale intensities, remove weak background.
Reject blank/low-contrast and near-solid inputs. Count 8-connected foreground
components for diagnostics; never discard legitimate disconnected strokes.
Crop foreground, scale longest side to 20 pixels, pad to 28, shift center of
mass toward the center without clipping. Thresholds are provisional pending
later external-handwriting validation. Multiple components do not imply
multiple digits; no claim of reliable multi-digit/OOD rejection.

## Dependency boundary and CI

Use the existing locked inference extra (NumPy, Pillow, OpenCV); data
contracts and splitting require only NumPy and work with training/classical
extras. No dependency change. Base-only package remains importable.
Phase 2 CI runs full tests and typing with inference dependencies, plus
the existing independent profile smoke checks; official data smoke checks
use a downloaded, checksum-verified archive without training any model.

## Acceptance gates

- Official archive hash, shape and labels verified.
- Split sizes, disjointness, coverage, class representation and repeatability.
- No in-place mutation; model adapter parity for identical canonical input.
- Invalid/oversized/unsupported files fail before expensive decoding.
- Polarity, aspect ratio, centering, disconnected strokes, blank inputs and
  deterministic results covered by fixtures.
- Locked Python 3.11 CI, Ruff, mypy, pytest, wheel build and legacy checks pass.

Only Linux x86-64 is the validated reference environment. No accuracy or
runtime improvements can be claimed until the later experiment phases.
