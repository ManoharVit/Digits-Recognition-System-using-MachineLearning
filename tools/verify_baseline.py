"""Read-only verification of the original Git commit and tracked paths."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.PIPE)


def blob_sha(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()


def verify(
    repo: Path, commit: str, files: dict[str, str], working_paths: dict[str, str] | None = None
) -> None:
    git(repo, "merge-base", "--is-ancestor", commit, "HEAD")
    for path, expected in files.items():
        if blob_sha(git(repo, "show", f"{commit}:{path}")) != expected:
            raise ValueError(f"Baseline blob differs: {path}")
    relocated = working_paths or {}
    unchanged = [path for path in files if path not in relocated]
    if unchanged:
        git(repo, "diff", "--exit-code", commit, "--", *unchanged)
        git(repo, "diff", "--cached", "--exit-code", commit, "--", *unchanged)
    for path, expected in files.items():
        target = relocated.get(path, path)
        current = repo / target
        if (
            current.is_symlink()
            or not current.is_file()
            or blob_sha(current.read_bytes()) != expected
            or blob_sha(git(repo, "show", f"HEAD:{target}")) != expected
            or blob_sha(git(repo, "show", f":{target}")) != expected
        ):
            raise ValueError(f"Preserved legacy bytes differ: {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, nargs="?", default=Path.cwd())
    args = parser.parse_args()
    manifest = Path(__file__).resolve().parents[1] / "docs" / "legacy-manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    try:
        verify(args.repo, data["commit"], data["files"], data.get("working_paths"))
    except (subprocess.CalledProcessError, OSError, ValueError) as exc:
        print(f"Baseline verification failed: {exc}")
        return 1
    print("Pinned commit ancestry, blobs and tracked legacy paths verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
