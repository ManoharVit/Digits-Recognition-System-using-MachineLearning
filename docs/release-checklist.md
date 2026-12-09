# Release candidate checklist

RC1 is an isolated preparation milestone; package metadata remains
0.1.0.dev0 until an approved publication version is chosen.

## Engineering gates

- [ ] All dependency profiles, tests, lint, typing and wheel pass.
- [ ] Verify actual pinned model provisioning, wheel-installed app and
      Chromium mouse/touch, upload and local HTTP benchmarks.
- [ ] Verify additional peer, timeout and malformed input controls.
- [ ] Measure coverage and document gaps.
- [ ] Audit locked dependencies, produce SBOM and disposition findings.
- [ ] Audit original files/history, model hashes and split membership.
- [ ] Evaluate existing abstention rule on reserved calibration data.
- [ ] Commit actual evidence and remaining limitations.

## Owner gates (not authorized in Phase 7)

- [ ] Choose project license and confirm code/model redistribution rights.
- [ ] Review unresolved vulnerability and coverage findings.
- [ ] Approve intended distribution mechanism and version.
- [ ] Approve branch integration, tag and release publication separately.

Independent external handwriting, physical devices, cross-browser and
formal accessibility conformance remain unverified unless evidence is
provided. No claim of production or public-deployment readiness.
