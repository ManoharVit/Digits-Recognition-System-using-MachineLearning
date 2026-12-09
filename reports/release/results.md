# Phase 7 — final release candidate RC1 evidence

Status: technical release preparation complete, all eight final CI jobs succeeded. Publication blocked pending owner license, model redistribution, version, merge and release approvals. No public release, tag or merge performed.

Tested source: `b7551a493bd6ade1ffb1e8e3b7ca77ed0d26d754`
Workflow: https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48376983789

## Security and dependency remediation

Initial audit (run 48376124265) identified 42 advisories in Pillow 12.3.0. Upstream reported fixes in 13.0.0; targeted uv resolution (run 48376620529) changed only Pillow. Committed pyproject and uv.lock exactly match resolver output. Final pip-audit result: 72 dependencies, 0 findings, 0 skipped, exit code 0. The original lock remains on preceding branches. CycloneDX 1.5 SBOM has 72 components. Audit archive includes inventory, installed license metadata, locked requirements, vulnerability JSON and credential-pattern report. No advisory suppression. Point-in-time audit only; separate browser/audit tool and OS/native dependency coverage is limited.

Credential-pattern audit: 37 reachable commits, 128 unique blobs, 0 matches for five targeted patterns (private keys, GitHub, AWS, Google and OpenAI key formats). No credential values logged. Not exhaustive secret detection.

Actions references pinned to resolved full commit SHAs. Read-only contents permission; only model-fetch job receives actions:read for the pinned artifact. No persisted checkout credentials. Loopback peer check and serialized model invocation added; original Host/Origin/header/body/pixel controls retained.

## Regression and build

76 tests passed in 13.36 s. Ruff lint and formatting (46 files), strict mypy (34 source files), six profiles, wheel build and official MNIST archive/split checks passed. Statement coverage 712/812 (87.684729%), exceeds enforced 85% gate; 100 statements remain uncovered. Initial audit had 591/812 (72.78%); added in-process API, data loader, legacy preservation and provisioning tests. Live wheel-installed app tests are separate from statement coverage.

## Exact model provenance

Independently verified original Phase 5 archive and all five exported model hashes, source manifest, split manifest and representative sample membership. Same original INT8-300 41,024-byte binary and FP32 142,240-byte fallback. Wheel installed without dependency re-resolution, package resources present, exact original archive provisioned via pinned SHA-256. No model retrained or modified; preprocessing code unchanged. Owner-only two-model ZIP prepared separately (165,542 bytes; SHA-256 ef5b5e5a92c05988da1ef2e7bf36f976dc90346b45d494f990dcf7a870847e51). No data or model binaries added to Git. No redistribution authorization granted.

## Final application checks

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
| upload_timeout | 408 | 408 |
| missing_boundary | 400 | 400 |
| busy | 503 | 503 |
| recovered_after_disconnect | 200 | 200 |

All 25 live status checks passed. Non-loopback peer rejection covered by in-process ASGI tests. Browser (Chromium 159.0.8154.6) mouse, emulated touch, PNG and JPEG recognized intended digit 7 and matched direct inference. Undo/clear, responsive layout, no external requests in desktop test, CLI/API parity, explicit FP32 fallback and unready for absent/tampered models passed.

Warm local HTTP: 20 warmups, 1000 sequential calls; median 2.032 ms, P95 2.200 ms (target <250), minimum 1.847 ms, maximum 2.666 ms. Independently downloaded archive and recalculated from 1,000 raw latency samples. AMD EPYC 9V74 80-Core Processor; Python 3.11.18, Pillow 13.0.0. No TensorFlow/Keras installed. HTTP includes decoding/preprocessing/inference/serialization, excludes browser rendering and remote network.

## Reserved calibration and robustness audit

Frozen 0.70 raw score threshold; no model fitting, threshold tuning or official-test use. Ten equal-width bins for ECE (raw top-score versus correctness). Stress test uses same balanced 100 reserved samples (10/class), resized PNG and +/-15 degree rotation through the external-image pipeline. Membership and confusion matrix metrics independently verified.

| Condition | Count | Accuracy | Coverage | Accepted accuracy | Incorrect accepted | ECE (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Canonical reserved | 6000 | 98.98% | 99.27% | 99.36% | 38 | 0.214 |
| External PNG rotation 0 degrees | 100 | 100.00% | 99.00% | 100.00% | 0 | 0.816 |
| External PNG rotation 15 degrees | 100 | 99.00% | 100.00% | 99.00% | 1 | 0.789 |
| External PNG rotation -15 degrees | 100 | 98.00% | 99.00% | 97.98% | 2 | 2.703 |

Keep raw-score disclosure and existing threshold; this does not certify calibration or real-world generalization.

## Technical acceptance

| Gate | Disposition |
|---|---|
| ci_all_eight_success | PASS |
| regression_tests_76_passed | PASS |
| strict_typing_and_formatting | PASS |
| coverage_at_least_85 | PASS |
| locked_python_dependency_audit_clean | PASS |
| credential_pattern_scan_clean | PASS |
| pillow_targeted_security_update_verified | PASS |
| verified_wheel_install_and_model_provisioning | PASS |
| all_live_api_checks | PASS |
| browser_actual_inference | PASS |
| browser_undo_clear_responsive | PASS |
| cli_and_fallback_parity | PASS |
| unready_for_missing_or_tampered | PASS |
| runtime_without_training_dependencies | PASS |
| http_p95_below_250_ms | PASS |
| calibration_audit_completed | PASS |
| independent_archive_integrity_verified | PASS |

## Owner approval gates

| Gate | Disposition |
|---|---|
| project_license_approved | OPEN — owner approval required |
| model_redistribution_rights_approved | OPEN — owner approval required |
| release_version_approved | OPEN — owner approval required |
| merge_approved | OPEN — owner approval required |
| publication_approved | OPEN — owner approval required |

## CI and downloadable evidence

| Job | Result |
|---|---|
| [dependency-audit](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48376983789/job/148564293448) | success |
| [verify (training)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48376983789/job/148564294114) | success |
| [verify (base)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48376983789/job/148564294153) | success |
| [verify (inference)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48376983789/job/148564294233) | success |
| [verify (web)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48376983789/job/148564294243) | success |
| [verify (runtime)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48376983789/job/148564294270) | success |
| [verify (classical)](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48376983789/job/148564294285) | success |
| [app-browser](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48376983789/job/148564861420) | success |

- [rc-application-verification](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48376983789/artifacts/16322847122) (298303 bytes; sha256:c80ecffcedc709d099f3dace9f192cc3c9e0ab9e1d968f6b7231b924289a26d5)
- [rc-dependency-audit](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48376983789/artifacts/16321302041) (39686 bytes; sha256:b19bbfe97892237516dafaf29395d7c389f80df8b9aad1926e5fa419290a5ea4)
- [verified-mnist-splits](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48376983789/artifacts/16320537634) (176875 bytes; sha256:8a416bf38f4945c44ad94c2c3320b82e28a4ab61c5633026ae4f80fa0d56d0bd)

## Remaining limitations

- No owner-approved project license or model redistribution determination; do not publish.
- RC1 is a preparation identifier, package metadata remains 0.1.0.dev0; no tag or public release.
- Linux x86-64 Python 3.11 validated; no physical device or cross-browser/accessibility conformance audit.
- Synthetic MNIST-derived stress cases and reserved MNIST calibration are not independent writer-separated evaluation.
- No fitted calibration model or reliable OOD/multi-digit detector; threshold remains 0.70 and scores uncalibrated.
- Python-package point-in-time vulnerability scan and five credential patterns on reachable branch history are limited; no exhaustive secret, native library, OS or penetration audit.
- 100 source statements remain uncovered; CLI/inference exercised by real integration tests separately, not counted in regression coverage.
- Browser and audit tooling separately pinned; their full transitive dependency graphs and OS browser dependencies are outside production lock audit.
- CI artifacts are time-limited; owner-only exact model bundle supplied separately, not committed/published. Distribution rights remain pending.

No Repository 02 work.
