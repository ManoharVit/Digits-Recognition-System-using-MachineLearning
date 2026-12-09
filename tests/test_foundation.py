import importlib
import json
import subprocess
import tomllib
from pathlib import Path

import pytest

from tools.verify_baseline import blob_sha, verify

ROOT = Path(__file__).resolve().parents[1]


def test_package_version_matches_metadata() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert importlib.import_module("digitlab").__version__ == project["project"]["version"]


def test_dependency_profiles_are_separated() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = project["project"]["optional-dependencies"]
    assert not any(x.startswith(("tensorflow", "keras")) for x in extras["inference"])
    assert any(x.startswith("ai-edge-litert") for x in extras["inference"])
    assert any(x.startswith("tensorflow") for x in extras["training"])


def test_baseline_manifest_has_four_paths() -> None:
    data = json.loads((ROOT / "docs" / "legacy-manifest.json").read_text(encoding="utf-8"))
    assert len(data["commit"]) == 40
    assert set(data["files"]) == {
        "README.md",
        "Digits_Recognition (2).ipynb",
        "digits_recognition (1).py",
        "predict.py",
    }
    assert all(len(sha) == 40 for sha in data["files"].values())


@pytest.fixture
def tiny_repo(tmp_path: Path) -> tuple[Path, str, dict[str, str]]:
    def run(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True).strip()

    run("init", "-q")
    run("config", "user.name", "Fixture")
    run("config", "user.email", "fixture@example.invalid")
    run("config", "core.autocrlf", "false")
    data = b"original\n"
    (tmp_path / "original.txt").write_bytes(data)
    run("add", "original.txt")
    run("commit", "-qm", "fixture")
    return tmp_path, run("rev-parse", "HEAD"), {"original.txt": blob_sha(data)}


def test_verifier_accepts_unchanged_fixture(tiny_repo: tuple[Path, str, dict[str, str]]) -> None:
    verify(*tiny_repo)


def test_verifier_rejects_modified_legacy(tiny_repo: tuple[Path, str, dict[str, str]]) -> None:
    repo, commit, files = tiny_repo
    (repo / "original.txt").write_text("changed\n", encoding="utf-8")
    with pytest.raises(subprocess.CalledProcessError):
        verify(repo, commit, files)


def test_verifier_rejects_wrong_hash(tiny_repo: tuple[Path, str, dict[str, str]]) -> None:
    repo, commit, _ = tiny_repo
    with pytest.raises(ValueError, match="Baseline blob differs"):
        verify(repo, commit, {"original.txt": "0" * 40})


def test_verifier_rejects_deleted_legacy(tiny_repo: tuple[Path, str, dict[str, str]]) -> None:
    repo, commit, files = tiny_repo
    (repo / "original.txt").unlink()
    with pytest.raises(subprocess.CalledProcessError):
        verify(repo, commit, files)


def test_verifier_rejects_staged_legacy(tiny_repo: tuple[Path, str, dict[str, str]]) -> None:
    repo, commit, files = tiny_repo
    path = repo / "original.txt"
    path.write_bytes(b"changed\n")
    subprocess.check_call(["git", "-C", str(repo), "add", "original.txt"])
    path.write_bytes(b"original\n")
    with pytest.raises(subprocess.CalledProcessError):
        verify(repo, commit, files)


def test_verifier_rejects_hidden_worktree_change(
    tiny_repo: tuple[Path, str, dict[str, str]],
) -> None:
    repo, commit, files = tiny_repo
    subprocess.check_call(
        ["git", "-C", str(repo), "update-index", "--assume-unchanged", "original.txt"]
    )
    (repo / "original.txt").write_bytes(b"changed\n")
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        verify(repo, commit, files)


def test_relocated_legacy_preserves_bytes(tiny_repo: tuple[Path, str, dict[str, str]]) -> None:
    repo, commit, files = tiny_repo
    (repo / "legacy").mkdir()
    original = repo / "original.txt"
    original.rename(repo / "legacy/original.txt")
    original.write_text("new README\n", encoding="utf-8")
    subprocess.check_call(["git", "-C", str(repo), "add", "."])
    subprocess.check_call(["git", "-C", str(repo), "commit", "-qm", "relocate"])
    verify(repo, commit, files, {"original.txt": "legacy/original.txt"})
    (repo / "legacy/original.txt").write_bytes(b"changed\n")
    with pytest.raises(ValueError, match="Preserved legacy bytes"):
        verify(repo, commit, files, {"original.txt": "legacy/original.txt"})
