# Phase 5 — verified CNN and lightweight inference results

Status: complete. All 8 CI jobs passed. Mandatory FP32 and selected INT8 gates passed.

Tested source: `090c5b6ae924f2c7e12cafe2ae142759b3dfa0b3`
Workflow: https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007

## Engineering verification

64 regression tests passed in 10.77 s; Ruff lint and formatting (34 files), strict mypy (26 source files), wheel build, all six prerequisite jobs, verified MNIST archive/split, original file and lock checks passed. Initial formatting and NumPy typing issues corrected in 090c5b6. The earlier 404 BlobNotFound for in-progress training logs resolved after job completion. No rerun of the frozen experiment was required.

## Paired CNN training (seed 42)

| Candidate | Epochs | Best epoch | Fit seconds | Validation accuracy | Test accuracy | Test macro F1 | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| cnn00 | 21 | 16 | 147.173 | 99.20% | 99.10% | 0.9909 | 34826 |
| cnn01 | 21 | 16 | 147.705 | 99.20% | 99.10% | 0.9909 | 34826 |
| cnn02 | 19 | 14 | 158.973 | 99.30% | 99.32% | 0.9932 | 34826 |

Validation selected cnn02; all three checkpoint reload checks passed. Sparse loss preserved measured accuracy. Training-only augmentation improved the primary test result by 0.22 pp in this single-seed screen. Training process peak RSS 1602.24 MiB. No claim of multi-seed superiority.

## Conversion and independent runtime

| Export | Bytes | Conversion s | Validation accuracy | Test accuracy | Test loss pp | Size reduction | Median ms | P95 ms | Sequential images/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 142240 | 0.087 | 99.300% | 99.32% | 0.000 | 0.00% | 0.041184 | 0.050521 | 30168.53 |
| fp16 | 73620 | 0.081 | 99.300% | 99.32% | 0.000 | 48.24% | 0.041058 | 0.056605 | 30562.28 |
| int8_100 | 41024 | 0.132 | 99.283% | 99.31% | 0.010 | 71.16% | 0.052786 | 0.064525 | 27196.05 |
| int8_300 | 41024 | 0.212 | 99.350% | 99.30% | 0.020 | 71.16% | 0.053247 | 0.064818 | 27172.68 |
| int8_500 | 41024 | 0.298 | 99.300% | 99.30% | 0.020 | 71.16% | 0.052786 | 0.064182 | 23905.63 |

FP32 agreement with selected Keras model: 100.00% validation, 100.00% official test; maximum score errors 0.0000011920928955078125 and 0.000001430511474609375. FP16 retained the same predicted classes. All INT8 candidates satisfy the size, validation loss and latency eligibility rules. Validation selected int8_300; its test loss 0.02 pp is within 0.3 pp. No test-driven candidate reselection. INT8 is smaller but has higher median inference latency than FP32 on this runner. Runtime process peak RSS 173.96 MiB across all candidates; not per-model memory. TensorFlow and Keras absent.

## Selected inference candidate

- Model ID: digitlab-cnn02-int8-300
- File: int8_300.tflite; 41024 bytes; SHA-256: `b2d1ebb28f0949bd274bde9c8bf703f70574ac3674b4fbc8431bda7c75e1ac29`
- Training checkpoint: cnn02.keras
- Input: (1,28,28,1), int8, scale 0.003921568859368563, zero point -128
- Output: (1,10), int8, scale 0.00390625, zero point -128
- FP32 fallback: fp32.tflite, SHA-256 `c1d7788ff1c41567b95ee5f4b94869bdb08e6f02993317189dacceb73716cffa`
- Preprocessing version: 1.0. Use trusted artifacts only; scores are not calibrated confidence.

## Final acceptance

| Gate | Disposition |
|---|---|
| all_ci_jobs_passed | PASS |
| regression_tests_passed | PASS |
| three_cnn_candidates_verified | PASS |
| original_parameter_count_preserved | PASS |
| validation_only_selection_verified | PASS |
| selected_cnn_accuracy_at_least_98_8_percent | PASS |
| all_five_exports_converted_and_evaluated | PASS |
| fp32_score_and_class_parity | PASS |
| fp16_evaluated | PASS |
| int8_validation_selection_verified | PASS |
| selected_int8_test_accuracy_at_least_98_8_percent | PASS |
| int8_accuracy_loss_at_most_0_3_pp | PASS |
| int8_size_reduction_at_least_50_percent | PASS |
| warm_cpu_p95_under_50_ms | PASS |
| independent_runtime_without_tensorflow_keras | PASS |
| export_runtime_hash_agreement | PASS |

All planned experiments completed. Candidate selection and size/accuracy differences recalculated from reports; confusion matrix counts and accuracies checked. Export/runtime file hashes and representative index records agree. Actual membership of representative indices in the fit partition is enforced by the training code; the split archive was not independently downloaded and audited here.

## CI evidence

| Job | Conclusion |
|---|---|
| [verify (classical)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/job/148535342672) | success |
| [verify (web)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/job/148535343261) | success |
| [verify (runtime)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/job/148535343283) | success |
| [verify (training)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/job/148535343371) | success |
| [verify (inference)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/job/148535343634) | success |
| [verify (base)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/job/148535343650) | success |
| [train-export](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/job/148535999230) | success |
| [lite-runtime](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/job/148542055732) | success |

## Artifacts

- [cnn-export](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/artifacts/16318086649) (2413490 bytes)
- [lite-runtime](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/artifacts/16317421675) (1025563 bytes)
- [verified-mnist-splits](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/artifacts/16317405263) (172752 bytes)

## Limitations

Single seed training screen; no external handwriting, calibrated confidence, OOD rejection, mobile-device or application end-to-end claims. Timings are prepared-image sequential calls on the reference CPU; RSS is whole-process. Hash verification occurred inside CI, with matching logged hashes across jobs; uploaded archives were not independently downloaded and rehashed. Model files, scores, full timing samples and split indices are time-limited artifacts; JSON summaries and the selected-model descriptor are durable Git evidence, not a distribution of model binaries. No Phase 6 work or merge.
