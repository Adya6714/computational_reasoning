"""Do not delete or weaken this test. If it fails, fix the code, not the test."""

from __future__ import annotations

from pathlib import Path

from guard_imports import find_forbidden_imports

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_real_tree_has_no_forbidden_grading_imports() -> None:
    assert find_forbidden_imports(REPO_ROOT) == []


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_self_test_direct_transitive_relative_and_clean(tmp_path: Path) -> None:
    # (1) Direct violation: render imports grading
    direct = tmp_path / "direct"
    _write(direct / "rc" / "__init__.py", "")
    _write(direct / "rc" / "render" / "__init__.py", "")
    _write(direct / "rc" / "grading" / "__init__.py", "")
    _write(
        direct / "rc" / "render" / "prompts.py",
        "import rc.grading.rubric\n",
    )
    _write(direct / "rc" / "grading" / "rubric.py", "")
    direct_hits = find_forbidden_imports(direct)
    assert direct_hits, "direct violation must be flagged"
    assert any(m == "rc.render.prompts" for m, _ in direct_hits)

    # (2) Transitive violation: render -> data.cards -> grading.labels
    trans = tmp_path / "transitive"
    _write(trans / "rc" / "__init__.py", "")
    _write(trans / "rc" / "render" / "__init__.py", "")
    _write(trans / "rc" / "data" / "__init__.py", "")
    _write(trans / "rc" / "grading" / "__init__.py", "")
    _write(
        trans / "rc" / "render" / "prompts.py",
        "from rc.data import cards\n",
    )
    _write(
        trans / "rc" / "data" / "cards.py",
        "from rc.grading import labels\n",
    )
    _write(trans / "rc" / "grading" / "labels.py", "")
    trans_hits = find_forbidden_imports(trans)
    assert trans_hits, "transitive violation must be flagged"
    chains = [chain for _, chain in trans_hits if chain[0] == "rc.render.prompts"]
    assert chains, "expected a path starting at rc.render.prompts"
    assert chains[0][0] == "rc.render.prompts"
    assert chains[0][-1].startswith("rc.grading")
    assert "rc.data.cards" in chains[0]

    # (3) Relative-import violation inside a forbidden package
    rel = tmp_path / "relative"
    _write(rel / "rc" / "__init__.py", "")
    _write(rel / "rc" / "render" / "__init__.py", "")
    _write(rel / "rc" / "grading" / "__init__.py", "")
    _write(
        rel / "rc" / "render" / "prompts.py",
        "from ..grading import labels\n",
    )
    _write(rel / "rc" / "grading" / "labels.py", "")
    rel_hits = find_forbidden_imports(rel)
    assert rel_hits, "relative-import violation must be flagged"
    assert any(m == "rc.render.prompts" for m, _ in rel_hits)

    # (4) Clean tree: forbidden package does not reach grading
    clean = tmp_path / "clean"
    _write(clean / "rc" / "__init__.py", "")
    _write(clean / "rc" / "render" / "__init__.py", "")
    _write(clean / "rc" / "data" / "__init__.py", "")
    _write(clean / "rc" / "grading" / "__init__.py", "")
    _write(
        clean / "rc" / "render" / "prompts.py",
        "from rc.data import cards\n",
    )
    _write(clean / "rc" / "data" / "cards.py", "VISIBLE = True\n")
    _write(clean / "rc" / "grading" / "labels.py", "")
    assert find_forbidden_imports(clean) == []
