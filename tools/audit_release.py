"""Read-only credential-pattern and dependency inventory audit."""

import argparse
import importlib.metadata
import json
import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any

PATTERNS = {
    "private_key": rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
    "github_token": rb"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})\b",
    "aws_access_key": rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "google_api_key": rb"\bAIza[A-Za-z0-9_-]{35}\b",
    "openai_key": rb"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b",
}


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def scan() -> dict[str, Any]:
    commits = git("rev-list", "HEAD").decode().splitlines()
    blobs: dict[str, str] = {}
    for commit in commits:
        for line in git("ls-tree", "-r", "-z", commit).split(b"\0"):
            if not line:
                continue
            metadata, path = line.split(b"\t", 1)
            _, kind, sha = metadata.decode().split()
            if kind == "blob":
                blobs.setdefault(sha, path.decode("utf-8", errors="replace"))
    findings = []
    for sha, path in blobs.items():
        data = git("cat-file", "blob", sha)
        if path == "tools/audit_release.py":
            continue
        for rule, pattern in PATTERNS.items():
            count = len(re.findall(pattern, data))
            if count:
                findings.append({"path": path, "blob": sha, "rule": rule, "matches": count})
    return {"commits": len(commits), "unique_blobs": len(blobs), "findings": findings}


def inventory() -> dict[str, Any]:
    lock = tomllib.loads(Path("uv.lock").read_text())
    packages = [
        {"name": p["name"], "version": p["version"], "source": p.get("source")}
        for p in lock["package"]
        if p["name"] != "digitlab"
    ]
    installed = [
        {
            "name": d.metadata["Name"],
            "version": d.version,
            "license": d.metadata.get("License-Expression") or d.metadata.get("License"),
        }
        for d in sorted(importlib.metadata.distributions(), key=lambda d: d.metadata["Name"])
    ]
    return {"locked_packages": packages, "installed_metadata": installed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = scan()
    (args.output / "credential-pattern-audit.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "dependency-inventory.json").write_text(json.dumps(inventory(), indent=2) + "\n")
    print("CREDENTIAL_AUDIT_RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
