"""Compatibility entry point for verified local CLI/application inference.

Example: uv run --no-sync python predict.py --model-dir artifacts/models --predict digit.png
The original screenshot-based script is preserved at legacy/predict.py.
"""

from digitlab.web.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
