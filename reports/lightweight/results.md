# Phase 5 — CNN and lightweight inference evidence

Status: Incomplete; training/export and/or independent runtime evaluation still outstanding.
Tested source: `090c5b6ae924f2c7e12cafe2ae142759b3dfa0b3`
Workflow: https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007

## Engineering verification

64 tests passed in 10.77 s, Ruff lint and formatting (34 files), strict mypy (26 source files), wheel build, all six prerequisite jobs, verified MNIST archive/split and original file/lock checks passed. Initial formatting and NumPy typing issues corrected. No Phase 6 or merge.

## Job status

| Job | Status | Conclusion |
|---|---|---|
| [verify (classical)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/job/148535342672) | completed | success |
| [verify (web)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/job/148535343261) | completed | success |
| [verify (runtime)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/job/148535343283) | completed | success |
| [verify (training)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/job/148535343371) | completed | success |
| [verify (inference)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/job/148535343634) | completed | success |
| [verify (base)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/job/148535343650) | completed | success |
| [train-export](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/job/148535999230) | in_progress | pending |

## Artifacts

- [verified-mnist-splits](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/artifacts/16317405263) (172752 bytes)

## Limitations

No model metrics are inferred from job status. Candidate selection uses validation only, with test verification of frozen candidates. Training screen uses one seed. Runtime timings exclude external image decoding and app overhead; runtime RSS is process-wide. Calibration partition remains unused; scores are not calibrated confidence. No independent handwriting generalization or mobile-device performance claim. Artifact hashes from CI are not independently rehashed in this report. No Phase 6 work.
