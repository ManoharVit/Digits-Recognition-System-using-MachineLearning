"""Provision only the two pinned Phase 5 binaries from the verified archive."""

import argparse
import hashlib
import json
import tempfile
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from digitlab.web.service import SPECS, VERSION

ARCHIVE_SHA256 = "bc33a37f94f787418f70c0c4866a9cce5acbb58c7d28aef42eaf13c6858e2cec"
ARCHIVE_BYTES = 2413490
MANIFEST_SHA256 = "11aad56cc06cd56cfbf7ee93b154f3911d45f42838247f281270e3d45fc15522"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def provision(archive: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        raise ValueError("Target must not exist")
    with archive.open("rb") as stream:
        raw = stream.read(ARCHIVE_BYTES + 1)
    if len(raw) != ARCHIVE_BYTES or digest(raw) != ARCHIVE_SHA256:
        raise ValueError("Phase 5 archive hash or size mismatch")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        folder = Path(temporary) / "models"
        folder.mkdir()
        with ZipFile(BytesIO(raw)) as bundle:
            if digest(bundle.read("manifest.json")) != MANIFEST_SHA256:
                raise ValueError("Manifest mismatch")
            for spec in SPECS.values():
                if bundle.namelist().count(spec.filename) != 1:
                    raise ValueError("Unexpected model archive entries")
                data = bundle.read(spec.filename)
                if len(data) != spec.size or digest(data) != spec.sha256:
                    raise ValueError("Pinned model hash or size mismatch")
                (folder / spec.filename).write_bytes(data)
        manifest = {
            "source_commit": VERSION,
            "workflow_run": 48368904007,
            "artifact_id": 16318086649,
            "archive_sha256": ARCHIVE_SHA256,
            "default": "int8",
            "models": {
                name: {"file": spec.filename, "bytes": spec.size, "sha256": spec.sha256}
                for name, spec in SPECS.items()
            },
        }
        (folder / "model-manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        folder.rename(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    provision(args.archive, args.target)
    print("Pinned INT8 and FP32 model bundle verified and provisioned.")


if __name__ == "__main__":
    main()
