# DigitLab — Phase 1 foundation

Scope: packaging, reproducible dependency resolution, and quality checks only.
The four legacy files stay at their original paths, unchanged. The pinned
commit is recorded in legacy-manifest.json. No model training, prediction,
preprocessing or algorithm optimization is implemented yet.

## Reference platform

Linux x86-64, CPU, Python 3.11. Project metadata intentionally limits Python
to 3.11 until additional versions have been validated. Optional profiles
separate classical ML, training, inference, and web dependencies. The runtime
profile combines inference and web without TensorFlow or Keras.

## Verification

The foundation workflow resolves a lockfile only on the authorized
chore/phase-1-foundation push when no lockfile exists. It uploads that lockfile
as an artifact; fresh matrix jobs install from it and run quality or profile
checks. Only when all jobs pass, a narrowly scoped write job commits the lock
to that branch using a non-force push. It never writes to main.
Subsequent runs require a valid checked-in lockfile. Pull requests never
generate or commit locks automatically. Inspect the workflow logs and lock
artifact before considering Phase 1 complete.

Local commands after a lock is committed:

    uv python install 3.11
    uv lock --check
    uv sync --locked
    uv run --no-sync python tools/verify_baseline.py
    uv run --no-sync ruff check src tools tests
    uv run --no-sync ruff format --check src tools tests
    uv run --no-sync mypy
    uv run --no-sync python -m pytest

To verify each profile, create a fresh environment or use uv sync (which
removes unneeded packages by default):

    uv sync --locked --no-dev --extra classical
    uv run --no-sync python tools/check_profile.py classical
    uv sync --locked --no-dev --extra training
    uv run --no-sync python tools/check_profile.py training
    uv sync --locked --no-dev --extra inference
    uv run --no-sync python tools/check_profile.py inference
    uv sync --locked --no-dev --extra web
    uv run --no-sync python tools/check_profile.py web
    uv sync --locked --no-dev --extra inference --extra web
    uv run --no-sync python tools/check_profile.py runtime

The profile checks establish installation and basic runtime compatibility,
not model accuracy or deployment performance. License selection and
independent handwriting data remain later decisions. No merge is authorized.
