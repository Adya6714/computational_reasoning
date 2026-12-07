"""Only rc/analysis/sealed.py may name the sealed test folder; every other file must go through sealed.open_test."""
from __future__ import annotations

import subprocess

from rc.common.manifest import ROOT

NEEDLE = ("test_" + "sealed").encode()
ALLOWED = {
    "rc/analysis/sealed.py",
    "store/README.md",
}


def repo_files() -> list[str]:
    out = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "-z"], text=True,
    )
    return sorted(p for p in out.split("\0") if p)


def test_no_other_file_names_the_sealed_folder():
    offenders = []
    for rel in repo_files():
        path = ROOT / rel
        if rel in ALLOWED or not path.is_file():
            continue
        if NEEDLE in path.read_bytes():
            offenders.append(rel)
    assert offenders == [], f"files naming the sealed folder outside rc/analysis/sealed.py: {offenders}"


def test_guard_sees_the_sealed_module():
    files = repo_files()
    assert "rc/analysis/sealed.py" in files and len(files) > 50
    assert NEEDLE in (ROOT / "rc" / "analysis" / "sealed.py").read_bytes()
