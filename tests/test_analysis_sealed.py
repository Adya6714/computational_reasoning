"""sealed.open_test opens the sealed split only under a matching freeze with unchanged hashes, and logs each access."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from rc.analysis import sealed
from rc.analysis.sealed import SealedAccessError, open_test, read_ledger
from rc.gate_cli import freeze


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch) -> Path:
    cfg = tmp_path / "gitconfig"
    cfg.write_text("[user]\n\tname = Test\n\temail = test@example.com\n[commit]\n\tgpgsign = false\n"
                   "[tag]\n\tgpgsign = false\n[init]\n\tdefaultBranch = main\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    root = tmp_path / "repo"
    (root / "prereg").mkdir(parents=True)
    (root / "prereg" / "gates.yaml").write_text("status: proposed\n")
    (root / "prereg" / "ledger.jsonl").write_text("")
    (root / ".gitignore").write_text("store/*/\n")
    split = root / sealed.SEALED_DIR
    split.mkdir(parents=True)
    (split / "items.jsonl").write_text('{"id": 1}\n')
    (split / "triads.jsonl").write_text('{"id": 2}\n')
    git(tmp_path, "init", "-q", str(root))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "init")
    return root


@pytest.fixture
def frozen(repo) -> Path:
    freeze("sealed-v1", [repo / "prereg" / "gates.yaml", repo / sealed.SEALED_DIR], "PI", root=repo)
    return repo


def accesses(root: Path) -> list[dict]:
    return [e for e in read_ledger(root) if e["event"] == "sealed_access"]


def test_open_returns_files_and_logs_access(frozen):
    paths = open_test("sealed-v1", purpose="final E3 eval", root=frozen)
    assert [p.name for p in paths] == ["items.jsonl", "triads.jsonl"]
    (line,) = accesses(frozen)
    assert line["freeze"] == "sealed-v1" and line["purpose"] == "final E3 eval" and line["n_files"] == 2
    assert line["commit"] == git(frozen, "rev-parse", "HEAD") and line["utc"] and line["user"]
    open_test("sealed-v1", root=frozen)
    assert len(accesses(frozen)) == 2


def test_no_matching_freeze_refused(frozen):
    with pytest.raises(SealedAccessError, match="no freeze named"):
        open_test("other", root=frozen)
    assert accesses(frozen) == []


def test_missing_tag_refused(frozen):
    git(frozen, "tag", "-d", "freeze-sealed-v1")
    with pytest.raises(SealedAccessError, match="tag"):
        open_test("sealed-v1", root=frozen)


def test_changed_sealed_file_refused(frozen):
    (frozen / sealed.SEALED_DIR / "items.jsonl").write_text('{"id": 99}\n')
    with pytest.raises(SealedAccessError, match="sha256 mismatch"):
        open_test("sealed-v1", root=frozen)
    assert accesses(frozen) == []


def test_changed_prereg_file_refused(frozen):
    (frozen / "prereg" / "gates.yaml").write_text("status: edited\n")
    with pytest.raises(SealedAccessError, match="sha256 mismatch for prereg/gates.yaml"):
        open_test("sealed-v1", root=frozen)


def test_deleted_sealed_file_refused(frozen):
    (frozen / sealed.SEALED_DIR / "items.jsonl").unlink()
    with pytest.raises(SealedAccessError, match="frozen file missing"):
        open_test("sealed-v1", root=frozen)


def test_unfrozen_extra_file_refused(frozen):
    (frozen / sealed.SEALED_DIR / "late.jsonl").write_text("{}\n")
    with pytest.raises(SealedAccessError, match="not covered"):
        open_test("sealed-v1", root=frozen)


def test_freeze_without_sealed_files_refused(repo):
    freeze("prereg-only", [repo / "prereg" / "gates.yaml"], "PI", root=repo)
    with pytest.raises(SealedAccessError, match="not covered"):
        open_test("prereg-only", root=repo)


def test_ledger_append_keeps_lines(tmp_path):
    (tmp_path / "prereg").mkdir()
    (tmp_path / "prereg" / "ledger.jsonl").write_text('{"event": "x"}')
    sealed.append_ledger({"event": "y"}, tmp_path)
    assert [e["event"] for e in read_ledger(tmp_path)] == ["x", "y"]
