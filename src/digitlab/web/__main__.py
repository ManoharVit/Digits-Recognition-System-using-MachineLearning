"""Run the loopback-only app or predict a local image with the same service."""

import argparse
from pathlib import Path

import uvicorn

from digitlab.preprocessing.decoder import MAX_ENCODED_BYTES
from digitlab.web.api import create_app
from digitlab.web.service import load_engine


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--model", choices=["int8", "fp32"], default="int8")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--predict", type=Path, help="Predict local image and exit")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Port must be 1024–65535")
    if args.predict is not None:
        try:
            with args.predict.open("rb") as stream:
                data = stream.read(MAX_ENCODED_BYTES + 1)
            result = load_engine(args.model_dir, args.model).predict(data)
        except (OSError, ValueError, RuntimeError, ImportError):
            parser.exit(1, "Prediction failed: verify model and image\n")
        print(result.model_dump_json())
        return 0
    uvicorn.run(
        create_app(args.model_dir, args.model, args.port),
        host="127.0.0.1",
        port=args.port,
        workers=1,
        proxy_headers=False,
        access_log=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
