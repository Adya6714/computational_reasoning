"""rc gate freeze: refuses a dirty tree, appends a ledger line with sha256s and commit, commits it, tags freeze-<name>."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rc.analysis.sealed import read_ledger
from rc.cli import app
from rc.common.hashing import sha256_file
from rc.gate_cli import FreezeError, freeze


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
    (root / "prereg" / "thresholds.yaml").write_text("status: proposed\n")
    (root / "prereg" / "ledger.jsonl").write_text("")
    (root / ".gitignore").write_text("store/*/\n")
    git(tmp_path, "init", "-q", str(root))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "init")
    return root


def files(root: Path) -> list[Path]:
    return [root / "prereg" / "gates.yaml", root / "prereg" / "thresholds.yaml"]


def test_freeze_appends_ledger_commits_and_tags(repo):
    base = git(repo, "rev-parse", "HEAD")
    result = freeze("prereg-v1", files(repo), "PI", root=repo)

    (entry,) = read_ledger(repo)
    assert entry["event"] == "freeze" and entry["name"] == "prereg-v1" and entry["signed_by"] == "PI"
    assert entry["commit"] == base
    assert entry["files"] == {
        "prereg/gates.yaml": sha256_file(repo / "prereg" / "gates.yaml"),
        "prereg/thresholds.yaml": sha256_file(repo / "prereg" / "thresholds.yaml"),
    }
    head = git(repo, "rev-parse", "HEAD")
    assert head != base and result["freeze_commit"] == head
    assert git(repo, "diff", "--name-only", base, head) == "prereg/ledger.jsonl"
    assert git(repo, "rev-parse", "freeze-prereg-v1^{commit}") == head
    assert git(repo, "cat-file", "-t", "freeze-prereg-v1") == "tag"
    assert git(repo, "status", "--porcelain") == ""


def test_dirty_tree_refused_and_nothing_written(repo):
    (repo / "prereg" / "gates.yaml").write_text("status: edited\n")
    with pytest.raises(FreezeError, match="dirty"):
        freeze("x", files(repo), "PI", root=repo)
    assert read_ledger(repo) == []
    assert git(repo, "tag", "--list") == ""


def test_untracked_file_counts_as_dirty(repo):
    (repo / "notes.txt").write_text("draft\n")
    with pytest.raises(FreezeError, match="dirty"):
        freeze("x", files(repo), "PI", root=repo)


def test_duplicate_name_refused(repo):
    freeze("a", files(repo), "PI", root=repo)
    with pytest.raises(FreezeError, match="already exists"):
        freeze("a", files(repo), "PI", root=repo)


@pytest.mark.parametrize("name", ["", "-x", "a b", "a/b"])
def test_bad_names_refused(repo, name):
    with pytest.raises(FreezeError, match="invalid freeze name"):
        freeze(name, files(repo), "PI", root=repo)


def test_bad_inputs_refused(repo, tmp_path):
    with pytest.raises(FreezeError, match="signed-by"):
        freeze("a", files(repo), "  ", root=repo)
    with pytest.raises(FreezeError, match="no files"):
        freeze("a", [], "PI", root=repo)
    with pytest.raises(FreezeError, match="no such file"):
        freeze("a", [repo / "missing.yaml"], "PI", root=repo)
    outside = tmp_path / "outside.txt"
    outside.write_text("x")
    with pytest.raises(FreezeError, match="outside the repository"):
        freeze("a", [outside], "PI", root=repo)
    with pytest.raises(FreezeError, match="cannot be frozen"):
        freeze("a", [repo / "prereg"], "PI", root=repo)
    assert read_ledger(repo) == []


def test_folder_expands_to_ignored_files(repo):
    data = repo / "store" / "split"
    data.mkdir(parents=True)
    (data / "a.jsonl").write_text("1\n")
    (data / "sub").mkdir()
    (data / "sub" / "b.jsonl").write_text("2\n")
    (data / ".DS_Store").write_text("junk")
    entry = freeze("split", [data], "PI", root=repo)
    assert sorted(entry["files"]) == ["store/split/a.jsonl", "store/split/sub/b.jsonl"]


def test_failed_commit_restores_ledger(repo):
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    with pytest.raises(FreezeError, match="commit failed"):
        freeze("a", files(repo), "PI", root=repo)
    assert read_ledger(repo) == [] and git(repo, "status", "--porcelain") == ""
    assert git(repo, "tag", "--list") == ""


def test_cli_freeze_with_space_separated_files(repo):
    a, b = (str(p) for p in files(repo))
    result = CliRunner().invoke(app, ["gate", "freeze", "--name", "v1", "--files", a, b, "--signed-by", "PI",
                                      "--root", str(repo)])
    assert result.exit_code == 0, result.output
    assert "freeze-v1" in result.output
    (entry,) = read_ledger(repo)
    assert len(entry["files"]) == 2
    line = (repo / "prereg" / "ledger.jsonl").read_text().splitlines()[0]
    assert json.loads(line) == entry


def test_cli_refuses_dirty_tree(repo):
    (repo / "prereg" / "gates.yaml").write_text("changed\n")
    result = CliRunner().invoke(app, ["gate", "freeze", "--name", "v1", "--files", str(files(repo)[0]),
                                      "--signed-by", "PI", "--root", str(repo)])
    assert result.exit_code == 1
    assert "refused" in result.output and "dirty" in result.output


def test_gate_help_lists_freeze_and_check():
    result = CliRunner().invoke(app, ["gate", "--help"])
    assert result.exit_code == 0
    assert "freeze" in result.output and "check" in result.output
