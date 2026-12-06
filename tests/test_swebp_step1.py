"""Question ledger (checklist 1.2): one row per issue, preserved screening decisions."""

from __future__ import annotations

import csv
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rc.data import swebp


def _tiny_parquet(path: Path) -> list[str]:
    ids = ["instance_demo__demo-aaa", "instance_demo__demo-bbb", "instance_demo__demo-ccc"]
    table = pa.table(
        {
            "repo": ["demo/demo"] * 3,
            "instance_id": ids,
            "base_commit": ["abc"] * 3,
            "patch": ["diff --git a/x b/x\n+one\n-two"] * 3,
            "test_patch": ["diff --git t"] * 3,
            "problem_statement": ["bug"] * 3,
            "requirements": ["req"] * 3,
            "interface": ["iface"] * 3,
            "repo_language": ["python"] * 3,
            "fail_to_pass": ['["t1"]'] * 3,
            "pass_to_pass": ["[]"] * 3,
            "issue_specificity": ["[]"] * 3,
            "issue_categories": ["[]"] * 3,
            "before_repo_set_cmd": ["true"] * 3,
            "selected_test_files_to_run": ['["t.py"]'] * 3,
            "dockerhub_tag": ["tag"] * 3,
            "docker_image": ["ghcr.io/example:tag"] * 3,
            "hard": [False] * 3,
            "version": ["2.0.0"] * 3,
        }
    )
    pq.write_table(table, path)
    return ids


def test_inventory_preserves_screening_and_licence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parquet = tmp_path / "tiny.parquet"
    ids = _tiny_parquet(parquet)
    out = tmp_path / "inventory.csv"
    monkeypatch.setattr(swebp, "EXPECTED_ROWS", 3)

    rows, _ = swebp.build_inventory(parquet, out)
    assert len(rows) == 3
    assert all(r["screening_status"] == "unscreened" for r in rows)
    assert rows[0]["patch_files"] == 1 and rows[0]["patch_lines"] == 2

    with out.open(newline="", encoding="utf-8") as handle:
        edited = list(csv.DictReader(handle))
    for row in edited:
        if row["instance_id"] == ids[0]:
            row.update(
                screening_status="candidate",
                split="dev",
                question_card_id="qc_test_v1",
                selection_reason="preserve-me",
                licence="MIT (PI-confirmed)",
            )
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(swebp.LEDGER_FIELDS))
        writer.writeheader()
        writer.writerows(edited)

    swebp.build_inventory(parquet, out)

    with out.open(newline="", encoding="utf-8") as handle:
        regenerated = {r["instance_id"]: r for r in csv.DictReader(handle)}
    kept = regenerated[ids[0]]
    assert kept["screening_status"] == "candidate"
    assert kept["split"] == "dev"
    assert kept["question_card_id"] == "qc_test_v1"
    assert kept["selection_reason"] == "preserve-me"
    assert kept["licence"] == "MIT (PI-confirmed)"
    other = regenerated[ids[1]]
    assert other["screening_status"] == "unscreened"
    assert other["split"] == ""
    assert kept["reference_patch_ptr"].endswith("&field=patch")
    assert kept["missing_source_metadata"] == "none"


def test_inventory_rejects_wrong_row_count(tmp_path: Path) -> None:
    parquet = tmp_path / "tiny.parquet"
    _tiny_parquet(parquet)
    with pytest.raises(RuntimeError, match="expected 642"):
        swebp.build_inventory(parquet, tmp_path / "inventory.csv")
