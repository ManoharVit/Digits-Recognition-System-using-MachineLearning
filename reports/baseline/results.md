# Phase 3 — observed baseline results

Status: incomplete — outstanding benchmark jobs must be checked before Phase 3 acceptance

Source commit: `aaea8d6d699ec9480562dbda4752f0e29a05d4c1`
Workflow: https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520

## Verification

All six prerequisite jobs passed; 43 tests passed in 12.16 s, Ruff lint and format passed, mypy checked 19 source files without errors, wheel build succeeded. The official MNIST archive and fixed 48,000/6,000/6,000 development split were reverified.

## Benchmark job status at collection

| Job | State | Conclusion |
|---|---|---|
| [benchmark (cnn, 2026, training)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/job/148509495633) | in_progress | pending |
| [benchmark (subset, 42, classical)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/job/148509495644) | completed | success |
| [benchmark (cnn, 123, training)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/job/148509495645) | completed | success |
| [benchmark (knn, 42, classical)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/job/148509495650) | completed | success |
| [benchmark (svc, 42, classical)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/job/148509495757) | in_progress | pending |
| [benchmark (cnn, 42, training)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/job/148509495950) | in_progress | pending |

## Measured full-dataset baselines

| Algorithm / seed | Fit seconds | Validation accuracy | Test accuracy | Test macro F1 | Median ms | P95 ms | Batch images/s | Peak process RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cnn / 123 | 88.379 | 99.20% | 99.26% | 0.9925 | 2.389 | 2.664 | 17620.38 | 1410.04 |
| knn / 42 | 0.016 | 97.18% | 96.80% | 0.9679 | 11.333 | 11.706 | 1208.90 | 506.83 |

## Paired KNN subset

2,000 fit images and 200 validation images; no official test evaluation.

| Metric | Naive | Library |
|---|---:|---:|
| Validation accuracy | 90.50% | 90.50% |
| Macro F1 | 0.9030 | 0.9030 |
| Validation prediction seconds | 1.605708 | 0.014129 |
| Median latency ms | 8.097 | 2.641 |
| P95 latency ms | 8.143 | 2.714 |
| Batch images/s | 125.60 | 5559.28 |

Prediction agreement: 100.00%; reload parity passed.

## Evidence artifacts

- [baseline-knn-42](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/artifacts/16314215116) (14056923 bytes)
- [baseline-cnn-123](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/artifacts/16314035459) (591943 bytes)
- [baseline-subset-42](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/artifacts/16313360550) (860200 bytes)
- [baseline-cnn-42](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/artifacts/16311654135) (592560 bytes)
- [verified-mnist-splits](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/artifacts/16311499572) (172752 bytes)

## Limitations

Historical results used a different fitting partition and the test set informed historical K selection. No retuning on test results is permitted. Runner CPU models differ; compare latency and RSS as reference measurements only. Naive prediction includes its internal feature-copy step, whereas the library receives prepared input. Peak RSS is whole-process memory. Full JSON summaries preserve confusion matrices, per-class metrics and source/split hashes. Model files and raw predictions are in time-limited CI artifacts. Missing jobs have no reported metrics; do not treat them as zero or completed. No Phase 4 changes or merge authorized.
