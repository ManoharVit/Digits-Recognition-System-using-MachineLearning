# Phase 4 — observed classical optimization results

Status: Incomplete: remaining benchmark jobs have not yet been verified.
Tested source: `091d24f6a817c2cfbdafadf13036a208123508b0`
Workflow: https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48365211898

## Engineering verification

55 tests passed in 10.97 s; Ruff lint and formatting, strict mypy (22 source files), wheel build, all six prerequisite jobs and original file/lock checks passed. Official MNIST archive verified. All successful reports share the pinned source, archive and split hash; confusion matrix counts/accuracy were cross-checked.

## Paired KNN subset

| Method | Validation accuracy | Prediction seconds | Speedup | Median ms | P95 ms | Agreement |
|---|---:|---:|---:|---:|---:|---:|
| naive | 90.50% | 1.604603 | 1.00x | 8.045 | 8.134 | 100.00% |
| sort | 90.50% | 0.360887 | 4.45x | 3.807 | 3.851 | 100.00% |
| heap | 90.50% | 0.418999 | 3.83x | 4.087 | 4.323 | 100.00% |
| partition | 90.50% | 0.338721 | 4.74x | 4.067 | 4.130 | 100.00% |
| blocked | 90.50% | 0.015464 | 103.76x | 0.852 | 0.874 | 100.00% |
| library | 90.50% | 0.008073 | 198.77x | 2.679 | 2.774 | 100.00% |

## Full-data KNN

| Method | Test accuracy | Test macro F1 | Test seconds | Median ms | P95 ms | Artifact bytes |
|---|---:|---:|---:|---:|---:|---:|
| exact | 96.80% | 0.9679 | 20.886 | 21.500 | 22.760 | 7909412 |
| library | 96.80% | 0.9679 | 8.265 | 11.054 | 11.867 | 14015515 |

Validation/test agreement: 100.00% / 100.00%. Reference parity on 8 full-fit validation queries. Both reload checks passed. Numeric working-buffer estimate 51.96 MiB (64 MiB budget); process RSS 644.54 MiB for the paired experiment. Prefix reuse: 2.571 vs 0.427 s (6.02x), prediction parity true.
Custom blocked search is faster than naive on the subset, but slower than library KNN at full scale; retain it as a deterministic research reference.

## PCA KNN

| Components | Validation accuracy | Explained variance | PCA fit-transform s | Prepared validation prediction s |
|---|---:|---:|---:|---:|
| 64 | 97.67% | 86.20% | 0.843 | 0.549 |
| 128 | 97.68% | 93.61% | 0.897 | 0.779 |

Validation selected 128 components. Paired raw test accuracy 96.80%, selected PCA 97.00%; test prediction 6.174 vs 2.263 s (selected PCA includes transform). Median 21.231 vs 2.295 ms. PCA artifact 23442399 bytes. Reload parity passed.

## Job and artifact evidence

| Job | Status | Conclusion |
|---|---|---|
| [verify (base)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48365211898/job/148522224629) | completed | success |
| [verify (inference)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48365211898/job/148522225204) | completed | success |
| [verify (classical)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48365211898/job/148522225249) | completed | success |
| [verify (training)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48365211898/job/148522225316) | completed | success |
| [verify (runtime)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48365211898/job/148522225508) | completed | success |
| [verify (web)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48365211898/job/148522225647) | completed | success |
| [benchmark (svm)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48365211898/job/148522809884) | in_progress | pending |
| [benchmark (pca)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48365211898/job/148522809900) | completed | success |
| [benchmark (subset)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48365211898/job/148522809993) | completed | success |
| [benchmark (full_knn)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48365211898/job/148522810376) | completed | success |

- [optimization-subset](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48365211898/artifacts/16315038487) (182969 bytes)
- [verified-mnist-splits](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48365211898/artifacts/16315011708) (172752 bytes)
- [optimization-pca](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48365211898/artifacts/16314318136) (23664797 bytes)
- [optimization-full_knn](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48365211898/artifacts/16312544057) (21989417 bytes)

## Limitations

Paired comparisons share one runner, but different experiments use different processors. Numeric buffer budget is a conservative estimate, not measured process RSS. PCA transforms change the metric; no exact prediction parity is expected. HOG timings separate extraction from prepared inference. Historical test data informed earlier K selection; these are not independent generalization tests. Uploaded artifact existence and CI-generated hashes are recorded, not independently rehashed. Full timing samples and model files are time-limited CI artifacts. No Phase 5 work or merge.
