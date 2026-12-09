# Phase 3 — baseline reproduction protocol

## Scope and frozen settings

Use the Phase 2 checksum-pinned MNIST archive and deterministic seed-42 split:
48,000 fit, 6,000 validation, 6,000 calibration (unused), 10,000 official test.
The historical notebook selected K on test data; freeze K=3 without retuning.
Historical test accuracy: SVC 94.04%, KNN 97.05%, CNN 99.10%. These are
not directly comparable: original classical models used 60,000 fit images.
No test-derived selection or architecture changes. Evaluate each predeclared
configuration on the official test partition after fitting and artifact reload.
No Phase 4 optimizations.

- KNN-00: corrected Python-loop Euclidean distances, stable full sorting,
  uniform votes (smallest class wins ties). Canonical raw pixels, widened
  before arithmetic. Controlled first 2,000 fit and 200 validation indices
  from the fixed shuffled split; library KNN on the same raw pixels.
  Report library parity, including possible equal-distance boundary ties.
  Do not extrapolate subset timings or compare subset accuracy to full results.
- KNN-05: scikit-learn KNeighborsClassifier(n_neighbors=3), uniform Euclidean
  distance, auto search, normalized flattened input, n_jobs=1.
- SVM-00: scikit-learn SVC(kernel="linear", C=1), normalized flattened input.
- CNN-00: original Conv32/Pool/Conv64/Pool/Flatten/Dropout(.25)/Dense10
  softmax, 34,826 parameters; Adam, categorical cross-entropy, batch 32,
  at most 50 epochs, patience 5 on validation accuracy, restore best weights.
  Explicit validation data; modern .keras saving. No augmentation.
  Three separate, predeclared seeds: 42, 123, 2026. Report every run, not best
  test accuracy. The fixed split stays the same. Seed 42 is primary.

## Measurement

CPU only; two numerical-library threads, TF intra-op 2 and inter-op 1,
record actual runner CPU, OS, Python, packages and thread configuration.
Each experiment is its own process. Use monotonic perf_counter. Fitting
time includes CNN validation during fit. Preprocessing, serialization and
evaluation are measured separately. Peak RSS is process-wide Linux ru_maxrss
(not isolated model allocation). Warm inference excludes input transforms:
20 single-item warmups; five sets of 200 single-item validation calls for
full models (naive subset: five sets of 20), report median and p95; fixed
200-item validation batch throughput (20 for naive). Use identical queries
for paired naive/library subset runs. Jobs may be assigned different CPU
models; do not claim definitive cross-runner speedups. No GPU benchmark.
Report validation and final test accuracy, macro F1, per-class precision,
recall, F1, support and confusion matrix. Save raw predictions, model
artifact, SHA-256, split indices, history where applicable, and JSON reports.
KNN/SVC joblib artifacts are trusted local outputs only; never accept uploads.
Verify reload class parity on validation examples and CNN scores within
numeric tolerance. Calibration and OOD validation are not performed here.

## CI and acceptance

Run locked Python 3.11 profile checks, baseline legacy/hash verification,
Ruff, mypy, all regression tests and build. Run official data verification.
Only then launch CPU benchmark matrix, one job per baseline/seed. All
mandatory jobs must finish and upload evidence. Accuracy differences from
historical values are findings, not grounds for test-set retuning. No
release, merge or Phase 4 changes. Runner timeouts or partial experiments
must be reported as such, not as completed benchmarks.
