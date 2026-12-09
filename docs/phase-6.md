# Phase 6 — local interactive application

## Frozen implementation plan

Base: Phase 5 c4b0f9a. Use the exact INT8-300 export (41,024 bytes,
SHA-256 b2d1ebb28f0949bd274bde9c8bf703f70574ac3674b4fbc8431bda7c75e1ac29
as recorded in the Phase 5 report; the authoritative digest is in service.py).
Explicit FP32 fallback selection; missing or invalid default is unready,
not silently substituted. Download exact cnn-export artifact from run
48368904007 using actions:read on CI. Do not retrain or alter preprocessing.
Model binary remains operator-provisioned until release decisions in Phase 7.

1. Add shared prediction service, fixed trusted model descriptors, CLI and
   loopback HTTP API. Validate model bytes and interpreter tensor metadata.
2. Add local HTML/CSS/JS drawing/upload interface with bounded undo history,
   pointer capture, opaque background, keyboard-operable buttons and file
   input, responsive layout, result preview, ten raw scores, timings,
   explicit pending/error/uncertain states. Never imply score calibration.
3. Verify API security, actual selected and fallback model, browser mouse
   and emulated touch drawing, upload PNG/JPEG, undo/clear, CLI/API parity,
   missing/corrupt models, request limits and benchmark warm local HTTP.
4. Record actual results and screenshots for review. No release or merge.

## Local-only threat model

Loopback bind 127.0.0.1, one Uvicorn worker, proxy headers disabled.
Host must exactly match 127.0.0.1:<port> or localhost:<port>. Prediction
requires X-DigitLab-Request: 1 and any Origin must exactly match the
request host. Origin absent is allowed for local CLI clients. No CORS.
These are browser cross-origin defenses, not authentication; other local
processes can access the service. No public exposure. Disable API docs.
Limit total streamed multipart body to 5 MiB + 64 KiB overhead before
parsing; one active prediction (including upload), no queue; 10-second
total body receive timeout. Single file, no form fields, 5 MiB file,
4 megapixel decode, PNG/JPEG single-frame. Keep multipart in memory,
close uploaded files. Never persist user images, filenames or scores;
no access logging, no external network or analytics, no cookies.
CSP denies external scripts/styles/connections and framing; no inline JS.
Model path is fixed under a trusted operator directory, hash/size checked.
No user-supplied model files. Local operator responsible for access to
model directory. Native parser vulnerabilities and hostile local
processes are outside guarantees; dependency audit belongs to Phase 7.

## API contract

GET /, /api/v1/health, /api/v1/ready, /api/v1/model;
POST /api/v1/predict multipart field image. Response request_id, status,
digit (nullable), score, class_scores (10 raw dequantized values),
model_id/version, preprocessing_version, preview (28x28 uint8 values),
preprocessing_ms, inference_ms. Provisional fixed score <0.70 abstention,
not calibrated or a reliable OOD/multiple-digit detector.
400 malformed image/form, 403 origin/header, 413 size, 415 unsupported
media, 422 blank/low contrast, 503 missing/busy model, 408 body timeout.
No secrets, accounts, sessions, database or remote deployment.

## Verification

Keep existing locked dependencies and run six prerequisite profiles.
Browser test tool is pinned separately (Playwright 1.65.3); no production
browser dependency. Chromium desktop and emulated mobile touch; not
physical mobile-device validation. Use actual model, fixed validation
MNIST-derived PNG/JPEG fixtures (not independent handwriting), and actual
drawn strokes. Assert browser response parity with direct service on the
same bytes. Record expected/observed drawing digits; not a generalization
metric. Warm HTTP benchmark on same local server: 20 warmups, 5x200
sequential multipart predictions, p50/p95 incl. local HTTP, decode,
preprocessing, inference and JSON. P95 <250 ms. No user uploads used.
Reference: https://developer.mozilla.org/en-US/docs/Web/API/Pointer_events
https://starlette.dev/requests/
https://playwright.dev/python/docs/ci
https://github.com/actions/download-artifact

## Run locally (development branch)

After checking out feat/phase-6-interactive-app and installing Python 3.11
and uv, retrieve the exact Phase 5 artifact with authenticated GitHub CLI:

    gh run download 48368904007 -n cnn-export -D models
    uv sync --locked --no-dev --extra inference --extra web
    uv run --no-sync python -m digitlab.web --model-dir models

Open http://127.0.0.1:8765 in your browser. Model files may also be manually
extracted from the linked Phase 5 CI artifact into the trusted models
directory; only the two pinned .tflite files are needed. Do not point
the launcher at a public interface or proxy it to external users.
Once dependencies and artifacts are installed, inference works offline.
For command-line inference:

    uv run --no-sync python -m digitlab.web --model-dir models --predict digit.png

Select --model fp32 explicitly to use the verified fallback. A missing or
invalid selected file causes unready status, rather than silent substitution.
CI artifact retention is finite; permanent binary distribution is Phase 7.
