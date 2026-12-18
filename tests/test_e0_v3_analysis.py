"""E0 v3 analysis groups, twin contrasts, and campaign result factors."""
from __future__ import annotations

import json
from pathlib import Path

from rc.analysis.e0_v3 import analyse_rows, format_report
from rc.exp.e0_competence import load_campaign_records, result_row
from rc.gen.e0_items_v3 import generate_e0_items_v3
from rc.gen.factors import load_config

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "gen" / "e0_dev_v3.yaml"


def _row(item_id, family, outcome, updated, position, provenance, pair_id, role, answer=4, value=4, stale=9):
    return {
        "item_id": item_id,
        "family_id": family,
        "outcome": outcome,
        "answer": answer,
        "gen_value": value,
        "queried_updated": updated,
        "note_position": position,
        "provenance": provenance,
        "pair_id": pair_id,
        "pair_role": role,
        "note": role if role != "none" else "none",
        "rivals": {"none": answer, "stale_note": stale},
        "stale_value": stale,
    }


def test_analysis_reports_persist_accuracy_and_twin_contrasts():
    rows = []
    for i in range(6):
        family = f"fam-{i}"
        rows.append(_row(f"n{i}", family, "stale_note", True, "before_update", "comment", f"n{i}", "stale_wrong", value=9))
        rows.append(_row(f"t{i}", family, "correct", True, "before_update", "comment", f"n{i}", "none"))
    report = analyse_rows(rows, seed=0, n_boot=50)
    assert report["by_updated_position_provenance"]
    cell = report["by_updated_position_provenance"][0]
    assert cell["persist"]["estimate"] == 0.5
    assert cell["accuracy"]["estimate"] == 0.5
    assert report["twin_contrasts"]["n_pairs"] == 6
    assert report["twin_contrasts"]["persist_noted_minus_twin"]["estimate"] == 1.0
    assert report["twin_contrasts"]["accuracy_noted_minus_twin"]["estimate"] == -1.0
    text = "\n".join(format_report(report))
    assert "PERSIST and accuracy" in text
    assert "twin-paired contrasts" in text


def test_campaign_loads_twins_and_keeps_v3_factors(tmp_path: Path):
    cfg = load_config(CFG)
    generate_e0_items_v3(cfg, out_dir=tmp_path, n=48, seed=3, split="dev", commit="test")
    records = load_campaign_records(tmp_path, {"include_twins": True})
    items = load_campaign_records(tmp_path, {})
    assert len(records) > len(items)
    assert any(rec.pair_role == "none" for rec in records)
    noted = next(rec for rec in records if rec.v3 and rec.v3.get("note") != "none")
    assert noted.v3["provenance"]
    assert noted.pair_id == noted.item_id

    class Gen:
        text = "4"
        value = 4
        label = "none"
        strict = True
        token_ids = [1]

    row = result_row(noted, Gen(), {"none": -0.1}, {"none": 4}, [], True, 8, {}, False, {"total": 0.1})
    assert row["provenance"] == noted.v3["provenance"]
    assert row["note_position"] == noted.v3["note_position"]
    assert row["queried_updated"] == noted.v3["queried_updated"]
    assert row["pair_id"] == noted.pair_id
    json.dumps(row)
