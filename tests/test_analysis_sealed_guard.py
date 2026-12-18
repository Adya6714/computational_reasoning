"""Only rc/analysis/sealed.py may name the sealed test folder; every other executable or config file must use open_test."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from rc.common.manifest import ROOT

NEEDLE = ("test_" + "sealed").encode()
ALLOWED = {"rc/analysis/sealed.py"}
SCANNED_SUFFIXES = {".py", ".ipynb", ".yaml", ".yml", ".toml", ".json", ".sh"}
SCANNED_NAMES = {"Makefile"}


def repo_files() -> list[str]:
    out = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "-z"], text=True,
    )
    return sorted(p for p in out.split("\0") if p)


def _should_scan(rel: str) -> bool:
    p = Path(rel)
    if p.suffix.lower() == ".md":
        return False
    return p.suffix.lower() in SCANNED_SUFFIXES or p.name in SCANNED_NAMES


def test_no_other_file_names_the_sealed_folder():
    offenders = []
    for rel in repo_files():
        if rel in ALLOWED or not _should_scan(rel):
            continue
        path = ROOT / rel
        if not path.is_file():
            continue
        if NEEDLE in path.read_bytes():
            offenders.append(rel)
    assert offenders == [], f"files naming the sealed folder outside rc/analysis/sealed.py: {offenders}"


def test_guard_fails_on_temporary_py_and_skips_markdown(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    (tmp_path / "leak.py").write_bytes(b'SEALED = "store/' + NEEDLE + b'"\n')
    (tmp_path / "notes.md").write_bytes(b"docs mention store/" + NEEDLE + b"\n")
    mod = sys.modules[__name__]
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "repo_files", lambda: ["leak.py", "notes.md"])
    with pytest.raises(AssertionError) as exc_info:
        test_no_other_file_names_the_sealed_folder()
    msg = str(exc_info.value)
    assert "leak.py" in msg and "notes.md" not in msg


def test_guard_sees_the_sealed_module():
    files = repo_files()
    assert "rc/analysis/sealed.py" in files and len(files) > 50
    assert NEEDLE in (ROOT / "rc" / "analysis" / "sealed.py").read_bytes()
