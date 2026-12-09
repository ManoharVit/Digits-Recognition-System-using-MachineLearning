# DigitLab v0.1.0

First versioned release of the reproducible handwritten-digit research and
local inference application. Includes the verified 34,826-parameter CNN
and 41,024-byte INT8-300 export (99.30% official MNIST test accuracy),
explicit FP32 fallback, optimized classical experiments, CLI and responsive
drawing/PNG/JPEG upload interface.

Linux x86-64, Python 3.11; local only. Install via the source checkout and
locked inference/web extras. Download the exact model assets and verify
MODEL-SHA256SUMS; runtime checks the pinned hashes again. The wheel does
not include model files or dependencies. No public web deployment.

RC1 evidence: 76 regression tests, 87.68% statement coverage, all eight
technical CI jobs passed, 72 locked packages audited with no reported
known vulnerabilities at that time. Final publication requires a fresh
successful workflow. See committed reports for experiment protocols and
hardware-specific timings. Scores are uncalibrated; no independent
handwriting or physical-device performance claim.

MIT software license; separate CC BY-SA 3.0 model notice and MNIST
attribution. No dataset or training archive distributed. See model card,
third-party notices and security policy.
