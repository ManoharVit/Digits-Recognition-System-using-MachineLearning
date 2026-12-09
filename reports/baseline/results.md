# Phase 3 — verified baseline reproduction

Status: all 12 workflow jobs completed successfully. Phase 3 benchmark gates passed.

Tested source: `aaea8d6d699ec9480562dbda4752f0e29a05d4c1`
Workflow: https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520

## Verification

43 tests passed in 12.16 s; Ruff lint and formatting, strict mypy (19 source files), wheel build, all dependency profiles, original Git files and committed lock passed. Official MNIST SHA-256 and 48,000/6,000/6,000 development split verified. All experiment reports reference the identical source, dataset and split hash; confusion matrix counts and accuracies were cross-checked. Artifact existence and model reload parity were confirmed from CI reports.

## Full-dataset results

| Algorithm / seed | Validation accuracy | Test accuracy | Historical accuracy | Difference (pp) | Test macro F1 | Fit s |
|---|---:|---:|---:|---:|---:|---:|
| svc / 42 | 93.80% | 93.89% | 94.04% | -0.15 | 0.9380 | 68.115 |
| knn / 42 | 97.18% | 96.80% | 97.05% | -0.25 | 0.9679 | 0.016 |
| cnn / 42 | 99.20% | 99.10% | 99.10% | 0.00 | 0.9909 | 98.712 |
| cnn / 123 | 99.20% | 99.26% | 99.10% | 0.16 | 0.9925 | 88.379 |
| cnn / 2026 | 99.23% | 99.07% | 99.10% | -0.03 | 0.9906 | 133.375 |

CNN three-seed mean test accuracy 99.143%; sample standard deviation 0.102 percentage points. Seed 42 is primary; no selection on test accuracy. All CNNs retain 34,826 parameters.

| CNN seed | Epochs | Best validation epoch |
|---|---:|---:|
| 42 | 21 | 16 |
| 123 | 15 | 10 |
| 2026 | 17 | 12 |

## Runtime measurements

| Algorithm / seed | Test prediction s | Median ms | P95 ms | Batch images/s | Peak process RSS MiB | Artifact bytes | CPU |
|---|---:|---:|---:|---:|---:|---:|---|
| svc / 42 | 19.041 | 2.107 | 2.135 | 524.58 | 929.04 | 3855389 | Intel(R) Xeon(R) 6975P-C |
| knn / 42 | 8.150 | 11.333 | 11.706 | 1208.90 | 506.83 | 14015515 | AMD EPYC 9V74 80-Core Processor |
| cnn / 42 | 0.413 | 1.988 | 2.127 | 21306.58 | 1441.10 | 452725 | AMD EPYC 9V45 96-Core Processor |
| cnn / 123 | 0.507 | 2.389 | 2.664 | 17620.38 | 1410.04 | 452725 | AMD EPYC 9V45 96-Core Processor |
| cnn / 2026 | 0.617 | 3.116 | 3.205 | 14995.47 | 1447.56 | 452725 | AMD EPYC 9V74 80-Core Processor |

## Paired KNN subset

2,000 fit images, 200 validation images; no official test evaluation. Both methods use the same runner and raw pixel features.

| Metric | Naive | Library |
|---|---:|---:|
| Validation accuracy | 90.50% | 90.50% |
| Macro F1 | 0.9030 | 0.9030 |
| Validation prediction s | 1.605708 | 0.014129 |
| Median latency ms | 8.097 | 2.641 |
| P95 latency ms | 8.143 | 2.714 |
| Batch images/s | 125.60 | 5559.28 |

Prediction agreement: 100.00%; both reload checks passed. Naive/library validation prediction duration ratio: 113.65x. This is a baseline comparison, not a newly implemented optimization.

## CI evidence

| Job | Result |
|---|---|
| [verify (web)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/job/148508964003) | success |
| [verify (inference)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/job/148508964661) | success |
| [verify (runtime)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/job/148508964680) | success |
| [verify (base)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/job/148508964727) | success |
| [verify (classical)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/job/148508964737) | success |
| [verify (training)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/job/148508964765) | success |
| [benchmark (cnn, 2026, training)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/job/148509495633) | success |
| [benchmark (subset, 42, classical)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/job/148509495644) | success |
| [benchmark (cnn, 123, training)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/job/148509495645) | success |
| [benchmark (knn, 42, classical)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/job/148509495650) | success |
| [benchmark (svc, 42, classical)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/job/148509495757) | success |
| [benchmark (cnn, 42, training)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/job/148509495950) | success |

## Evidence artifacts

- [baseline-knn-42](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/artifacts/16314215116) (14056923 bytes)
- [baseline-cnn-123](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/artifacts/16314035459) (591943 bytes)
- [baseline-subset-42](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/artifacts/16313360550) (860200 bytes)
- [baseline-svc-42](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/artifacts/16313155922) (3937622 bytes)
- [baseline-cnn-2026](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/artifacts/16312349815) (592291 bytes)
- [baseline-cnn-42](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/artifacts/16311654135) (592560 bytes)
- [verified-mnist-splits](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48361497520/artifacts/16311499572) (172752 bytes)

## Interpretation and limitations

The historical classical models used 60,000 fit images rather than 48,000, and historical test data informed K selection. These are controlled baseline reproductions, not exact replications of the old protocol. No test-derived changes were made. Different CPU models and process environments limit cross-runner speed comparisons. Peak RSS includes imports, arrays, serialization and model copies. The paired naive method includes its internal feature-copy step, unlike the library method. CNN checkpoint writing occurs during fitting; its reload check time excludes that write. Accuracy on MNIST is not independent external handwriting accuracy. Artifact contents were produced and uploaded by CI; reports preserve model hashes, but uploaded archives were not independently downloaded and rehashed. Model files, histories, detailed timing samples, split indices and raw predictions remain in time-limited artifacts; the JSON summaries preserve metrics permanently in Git. No Phase 4 changes or merge.
