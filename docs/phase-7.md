# Phase 7 — final validation and release candidate plan

Base: cf2d231 (Phase 6). Main and previous phase refs remain unchanged.
No merge, tag, release publication, license choice or next repository.
Candidate identifier RC1 is a preparation milestone, not a published version.

## Audit findings and frozen gates

- Preserve all original blobs; relocate the historical README byte-for-byte
  to legacy/README.md, retain all other original paths, verify pinned ancestry,
  committed/index/worktree bytes, including assume-unchanged paths.
- Preserve Phase 5 INT8 and FP32 binaries and preprocessing 1.0. Provision
  from the pinned Phase 5 ZIP using an archive checksum, fixed filenames,
  exact sizes and SHA-256; no automatic extraction of untrusted paths.
  Prepare owner-only local model bundle; no repository binary publication.
- Harden local API: reject non-loopback peers in addition to Host/Origin
  checks; serialize model invocation even on unexpected request cancellation;
  test 10-second body timeout, malformed multipart and peer rejection.
- Re-run six profiles, strict lint/type checks, regression tests and actual
  model browser/API workflow. Measure source coverage with coverage.py;
  target 85% overall non-UI source, report actual gaps without hiding them.
- Audit all locked Python dependencies (including dev/training profiles);
  export SBOM, use pip-audit pinned tool in separate environment. Report
  known vulnerabilities and skipped packages; do not ignore findings.
  If audit fails or a known critical/high finding cannot be remediated,
  candidate remains blocked. No blanket dependency upgrades or silent
  replacement of the measured model.
- Pin existing GitHub Actions versions to resolved commit SHAs, read-only
  permissions except actions:read for pinned artifact retrieval. Review
  tracked and original history for likely exposed credential patterns,
  with only paths/counts in logs, not values. This is not exhaustive
  secret detection or penetration testing.
- Evaluate unchanged 0.70 abstention on reserved calibration data, report
  accepted coverage, selective accuracy, raw confidence gap and ECE.
  Do not fit/calibrate or select thresholds using official test. Audit
  synthetic variations and document limits; no real-world OOD claim.
- Validate wheel install, package resources, offline model provisioning and
  local usage docs. Preserve research reports; create README, changelog,
  model card, security and third-party notices, release checklist.
- No public release until owner approves license and model redistribution
  rights, and any unresolved security gates are dispositioned. Independent
  writer-separated handwriting, physical devices, cross-browser and formal
  accessibility validation are limitations rather than invented results.

References: https://docs.github.com/en/actions/reference/security/secure-use
https://github.com/pypa/pip-audit
https://docs.astral.sh/uv/reference/cli/
https://keras.io/api/datasets/mnist/
