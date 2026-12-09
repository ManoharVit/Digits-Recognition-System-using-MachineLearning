# Post-release portfolio verification

All branch regression and static preview checks passed against source `c582a353429d3e6424fafc6e47631d234a0023e3`.
- [Static preview workflow](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48384475743) — actual browser, wrappers, notebook and documents.
- [Regression workflow](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48384475600) — 76 tests, 87.68% source statement coverage, six profiles, local app and dependency audit.
- [Preview artifact](https://github.com/ManoharVit/Digits-Recognition-System-using-MachineLearning/actions/runs/48384475743/artifacts/16326920563) — independently downloaded and verified archive SHA-256 `f56bd97d909fa5e23c147a32228878dea4459601952f1b02f505dcac0f07d1d8`.

## Verified outcomes

| Check | Result |
|---|---|
| Legacy files | All original four blob hashes preserved |
| Modern prediction wrapper | Actual published INT8 model executed |
| Modern benchmark wrapper | 2,000 fit / 200 validation, 100% naive/library agreement, reload parity |
| Notebook | Four code cells executed, actual reports and embedded accuracy chart |
| Native/browser FP32 agreement | 100/100 canonical reserved images |
| Maximum absolute score difference | 3.330257591915853e-7 |
| Mouse, emulated touch, PNG, JPEG | All recognized intended digit 7 |
| Undo, clear, blank and invalid upload | Passed |
| Responsive layout | Passed |
| External requests / page errors | 0 / 0 |
| DOCX and PDF | Three pages each; visual review completed |

The browser uses FP32 learned tensors from the pinned release, not the Python
INT8 interpreter. Browser resampling is separately versioned. Functional
fixtures and canonical parity do not establish external handwriting accuracy.
No physical device, cross-browser, calibrated confidence or OOD claim.

## Durable assets

[Report DOCX](report.docx) · [Report PDF](report.pdf) · [Architecture](architecture.svg)
· [Accuracy chart](accuracy.svg) · [Desktop screenshot](desktop.png) ·
[Mobile screenshot](mobile.png) · [Executed notebook](../../Digits_Recognition%20%282%29.ipynb)

The assets are exact independently inspected bytes from the preview archive.
See results.json for checksums. The original v0.1.0 release is unchanged.

Pages is a separate deployment gate: see the main workflow for actual status.
No user image is uploaded to a server. No Repository 02 work.
