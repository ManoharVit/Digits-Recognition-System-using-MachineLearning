"""Modern research entry point; delegates to verified experiment runners.

Examples:
  python "digits_recognition (1).py" optimize full_knn mnist.npz runs/knn
  python "digits_recognition (1).py" cnn mnist.npz runs/cnn
Original academic code: legacy/digits_recognition (1).py.
"""

import argparse
import sys

from tools import run_baseline, run_optimization, train_export_cnn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["baseline", "optimize", "cnn"])
    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    runners = {
        "baseline": run_baseline.main,
        "optimize": run_optimization.main,
        "cnn": train_export_cnn.main,
    }
    runners[args.experiment]()


if __name__ == "__main__":
    main()
