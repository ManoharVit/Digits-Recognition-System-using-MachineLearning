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

## Owner decisions — approved

- [x] MIT source license; separate CC BY-SA 3.0 model notice; owner confirms distribution authorization.
- [x] Review final audit and disclosed residual testing limitations.
- [x] Approve version 0.1.0 and GitHub release distribution.
- [x] Approve integration into main and initial tag/release publication.

Publication is gated on fresh CI for the versioned source and successful
main integration. The initial release job runs only for the transition
from the original main commit, after all technical jobs pass. Verify
actual publication on the GitHub Releases page; approval is not evidence
of completed publication. Independent legal review, physical-device,
cross-browser, formal accessibility and exhaustive security validation
remain outside verified scope. No Repository 02 work.
