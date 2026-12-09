# Release candidate checklist — RC1

Technical preparation complete; tested source `b7551a493bd6ade1ffb1e8e3b7ca77ed0d26d754`.
See [final report](../reports/release/results.md) and
[machine-readable evidence](../reports/release/results.json).

## Engineering gates

- [x] Six profiles, 76 tests, strict lint/typing and wheel passed.
- [x] Verified exact model provisioning and installed-wheel application.
- [x] Real Chromium drawing/upload, CLI/API parity and fallback passed.
- [x] Additional peer, timeout and malformed input checks passed.
- [x] 87.68% statement coverage (85% enforced).
- [x] Targeted Pillow 13.0.0 security update; final 72-package audit clean.
- [x] CycloneDX SBOM and dependency inventory produced.
- [x] Five-pattern reachable history scan, preserved original file bytes,
      model hashes and split membership audited.
- [x] Unchanged abstention rule evaluated on reserved calibration data.
- [x] Actual evidence and limitations committed.

## Owner gates — remain open

- [ ] Choose project license and confirm code/model redistribution rights.
- [ ] Review the point-in-time audit and residual testing limitations.
- [ ] Approve intended distribution mechanism and publication version.
- [ ] Approve branch integration, tagging and publication separately.

RC1 is a preparation milestone; package metadata remains 0.1.0.dev0.
Do not publish or merge on the basis of technical gates alone. Independent
writer-separated handwriting, physical devices, cross-browser, formal
accessibility, native dependency and exhaustive security validation remain
unverified. No public release or Repository 02 work is authorized.
