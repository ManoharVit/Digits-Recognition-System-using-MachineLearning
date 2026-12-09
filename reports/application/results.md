# Phase 6 — verified local interactive application

Status: complete within the defined functional and engineering gates. All seven CI jobs succeeded. No release or merge.

Tested source: `961e4e266f0ac3b1a400e5a1b7cc49ad154202cd`
Workflow: https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48373260100

## Engineering verification

68 regression tests passed in 14.63 s; Ruff lint and formatting (40 files), strict mypy (31 source files), wheel build with HTML/CSS/JS, six independent dependency profiles, pinned legacy files and unchanged lock passed. First run found formatting and a report typing issue; corrected in 961e4e2. No retraining was performed.

## Exact artifact provenance

Downloaded original Phase 5 export archive 16318086649 independently; archive SHA-256 matches GitHub metadata. Verified all five exported model hashes, the selected INT8-300 (41,024 bytes), fallback FP32 (142,240 bytes), manifest and split hashes. Verified every representative index is in the training partition. CI downloaded the same artifact with actions:read; model loading verifies pinned file size, SHA-256 and tensor contract. No arbitrary model upload.

## Actual Chromium drawing and upload verification

| Browser scenario | Intended | Observed | Direct service parity |
|---|---:|---:|---|
| mouse_drawing | 7 | 7 | PASS |
| touch_drawing | 7 | 7 | PASS |
| upload_png | 7 | 7 | PASS |
| upload_jpeg | 7 | 7 | PASS |

Chromium 159.0.8154.6; actual mouse strokes and browser-emulated touch strokes, keyboard undo, clear and blank rejection, PNG and JPEG file input, ten class scores, canonical preview and mobile layout passed. Desktop page recorded zero external requests. Fixed upload fixture is MNIST validation index 52786 (digit 7), not independent handwriting. Four functional cases are not an accuracy estimate. CLI/API parity and explicit FP32 fallback parity passed. Missing and tampered selected models leave readiness and prediction at HTTP 503; health remains independent.

## Live API/security verification

| Scenario | Expected | Actual |
|---|---:|---:|
| health | 200 | 200 |
| ready | 200 | 200 |
| model | 200 | 200 |
| png | 200 | 200 |
| jpeg | 200 | 200 |
| blank | 422 | 422 |
| corrupt | 400 | 400 |
| unsupported_magic | 415 | 415 |
| unsupported_mime | 415 | 415 |
| decoded_limit | 413 | 413 |
| encoded_limit | 413 | 413 |
| body_limit_chunked | 413 | 413 |
| host_rebinding | 403 | 403 |
| foreign_origin | 403 | 403 |
| null_origin | 403 | 403 |
| missing_custom_header | 403 | 403 |
| same_origin | 200 | 200 |
| wrong_field | 400 | 400 |
| duplicate_file | 400 | 400 |
| docs_disabled | 404 | 404 |
| cross_origin_preflight | 405 | 405 |
| busy | 503 | 503 |
| recovered_after_disconnect | 200 | 200 |

Every response in the live API checks has no-store and frame-ancestors none. Loopback-only launcher, exact Host allowlist, same-origin/custom-header guard, raw multipart body cap, one active upload/prediction with 503 backpressure, bounded decoded image, in-memory multipart and no access log. Recovery after disconnected upload passed. The 10-second upload timeout is implemented but was not separately exercised. Reviewed server logs contain lifecycle and generic model-unavailable messages, not uploaded images or filenames. No persistent upload storage is implemented; no full filesystem/syscall audit was performed. This is local-only security, not authentication or a public deployment security certification.

## Warm local HTTP benchmark

| Metric | Result |
|---|---:|
| Warmup requests | 20 |
| Measured sequential requests | 1000 |
| Median | 2.793 ms |
| P95 | 3.006 ms |
| Minimum | 2.609 ms |
| Maximum | 3.929 ms |
| Required P95 | <250 ms |

Runner: AMD EPYC 9V74 80-Core Processor; Linux-7.0.0-1020-azure-x86_64-with-glibc2.39; Python 3.11.18. Requests create a fresh local HTTP connection and include multipart transfer, decoding, canonical preprocessing, model inference and response JSON. Independently downloaded the application ZIP, matched its SHA-256, and recalculated median/p95 from all 1,000 latency samples. This excludes browser rendering and is not a remote-network or real-device benchmark. TensorFlow and Keras absent from runtime. Browser test tool Playwright pinned separately; production uv.lock unchanged; resolved test packages recorded in report.json.

## Final acceptance

| Gate | Disposition |
|---|---|
| all_ci_jobs_passed | PASS |
| regression_tests_passed | PASS |
| wheel_assets_included | PASS |
| pinned_int8_artifact_verified | PASS |
| pinned_fp32_fallback_verified | PASS |
| all_live_api_status_checks | PASS |
| mouse_and_touch_actual_inference | PASS |
| png_and_jpeg_actual_inference | PASS |
| undo_clear_and_responsive | PASS |
| desktop_no_external_requests | PASS |
| cli_api_parity | PASS |
| explicit_fp32_fallback | PASS |
| missing_and_tampered_models_unready | PASS |
| lightweight_environment | PASS |
| http_p95_below_250_ms | PASS |
| independent_artifact_audit | PASS |

## CI and evidence

| Job | Conclusion |
|---|---|
| [verify (base)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48373260100/job/148550976833) | success |
| [verify (classical)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48373260100/job/148550977187) | success |
| [verify (web)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48373260100/job/148550977318) | success |
| [verify (inference)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48373260100/job/148550977452) | success |
| [verify (runtime)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48373260100/job/148550977489) | success |
| [verify (training)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48373260100/job/148550977653) | success |
| [app-browser](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48373260100/job/148551928909) | success |

- [phase6-application-verification](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48373260100/artifacts/16318980040) (295864 bytes; sha256:c5a8d0f927389ef1b28361c862c89711e6963a45c412af89910c2e96a9e86b10)
- [verified-mnist-splits](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48373260100/artifacts/16318259449) (172752 bytes; sha256:f11b1e0669db7cfd79b7041cd705d616c8fe4fbd662a8bfbdf881eb5aab28f44)

The application verification archive contains desktop/mobile/upload screenshots, report.json with raw latency samples, and four server logs. Desktop and mobile screenshots were independently visually inspected. Model archive: https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48368904007/artifacts/16318086649

## Local development run

From a checkout of feat/phase-6-interactive-app, install Python 3.11 and uv. Use authenticated gh to download the exact Phase 5 artifact into an ignored local directory:

    gh run download 48368904007 -n cnn-export -D artifacts/phase5
    uv sync --locked --no-dev --extra inference --extra web
    uv run --no-sync python -m digitlab.web --model-dir artifacts/phase5

Open http://127.0.0.1:8765. Explicit fallback: add --model fp32. For CLI: add --predict digit.png. No network is needed after dependencies and model artifacts are provisioned. No public proxy or binding. CI artifact retention is finite; release/distribution and licensing are Phase 7 decisions.

## Limitations

No calibrated confidence or reliable non-digit/multiple-digit rejection; provisional abstention at score <0.70, tested with fake scorer in regression suite, not a calibrated guarantee. Chromium desktop and emulated mobile touch only; no physical mobile device or cross-browser/accessibility conformance study. Fixed digit-7 fixtures do not establish generalization. HTTP timings exclude browser rendering. Upload timeout, full filesystem audit and exhaustive security fuzzing not performed. No Phase 7 release, dependency audit, public deployment, account system or merge.
