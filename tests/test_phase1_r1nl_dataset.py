"""R1nl must never silently score exec_status_v3; slopes use NL arms; resume validates."""

from __future__ import annotations

from pathlib import Path

import pytest

from rc.cli import app as _cli_app  # noqa: F401
from rc.exp.phase1 import common as c
from rc.exp.phase1 import r1_nl
from rc.exp.phase1.tiny import make_live_dead_pair, qwen3_tiny, write_pair_store
from rc.gen import r1_nl as gen

ROOT = Path(__file__).resolve().parents[1]


def test_expected_counts_production_defaults():
    q = r1_nl.expected_counts(n_per_cell=60, n_models=4)
    assert q["n_gen_cells"] == 40  # 4 tiers × 2 arms × 5 k
    assert q["n_pairs"] == 2400
    assert q["n_items"] == 4800
    assert q["n_rows"] == 19200
    o = r1_nl.expected_counts(n_per_cell=60, n_models=2)
    assert o["n_rows"] == 9600


def test_resolve_ignores_campaign_items(tmp_path: Path):
    cfg = c.load_yaml(ROOT / "configs" / "campaigns" / "phase1_qwen.yaml")
    assert "exec_status_v3" in str(cfg.get("items"))
    out = tmp_path / "phase1_r1nl"
    resolved = r1_nl.resolve_r1nl_items_dir(cfg, out)
    assert resolved == out / "items"
    assert "exec_status" not in str(resolved)


def test_resolve_r1nl_items_explicit(tmp_path: Path):
    cfg = {"r1nl_items": str(tmp_path / "store_r1_nl"), "items": "store/exec_status_v3"}
    assert r1_nl.resolve_r1nl_items_dir(cfg, tmp_path / "out") == tmp_path / "store_r1_nl"


def test_exec_status_v3_shaped_records_fail_validation(tmp_path: Path):
    """Production bug shape: esv3 pair ids, no arm/k → fail closed."""
    pair = make_live_dead_pair(pair_id="esv3-T0-0000-401", tier="T0", family_id="fam")
    for role in ("live", "dead"):
        pair[role]["pair_id"] = "esv3-T0-0000-401"
        pair[role]["v3"]["generator"] = "exec_status_v3"
        pair[role]["v3"]["set"] = "exec_status_v3"
        pair[role]["v3"].pop("arm", None)
        pair[role]["v3"].pop("k", None)
        pair[role]["v3"].pop("nl", None)
    with pytest.raises(r1_nl.R1nlDatasetError, match="wrong/invalid|esv3|never campaign"):
        r1_nl.assert_r1nl_records([pair["live"], pair["dead"]], n_per_cell=None)


def test_campaign_yaml_with_existing_v3_store_does_not_select_v3(tmp_path: Path):
    """Integration: production campaign YAML + existing exec_status_v3 must not be consumed."""
    cfg = c.load_yaml(ROOT / "configs" / "campaigns" / "phase1_qwen.yaml")
    v3 = tmp_path / "exec_status_v3"
    write_pair_store(v3, n_pairs=2, tiers=("T0", "T2"))
    # Contaminate like production: campaign items points at v3
    cfg = {**cfg, "items": str(v3), "exec_items": str(v3)}
    out = tmp_path / "r1nl_run"
    items_dir = r1_nl.resolve_r1nl_items_dir(cfg, out)
    assert items_dir != Path(str(v3))
    # Loading v3 records directly must fail validation
    from rc.exp import exec_status as mech

    v3_recs = mech.load_exec_records(v3)
    with pytest.raises(r1_nl.R1nlDatasetError):
        r1_nl.assert_r1nl_records(v3_recs)


def test_generate_and_score_preserves_nl_meta(tmp_path: Path):
    result = gen.generate_r1_nl(
        out=tmp_path / "items",
        n_per_cell=1,
        seed=5,
        tiers=("T0", "T1"),
        arms=gen.NL_ARMS,
        k_values=(0, 1),
    )
    # Restricted cell count — assert without n_per_cell full-grid check
    meta = r1_nl.assert_r1nl_records(result.records, n_per_cell=None)
    assert set(meta["arms"]) == set(gen.NL_ARMS)
    # NL lines in text for k>0
    k1 = [r for r in result.records if int((r.get("v3") or {}).get("k") or -1) == 1]
    assert k1
    assert any("# earlier:" in r["item"]["program"]["text"] or "# note: do not set" in r["item"]["program"]["text"] for r in k1)

    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=1)
    from rc.exp.phase1 import r1 as r1_mod

    rows = r1_mod.score_records(loaded, result.records, model_name="tiny", prompt_id="P1b")
    assert all(r["arm"] in gen.NL_ARMS for r in rows)
    assert all(int(r["k"]) >= 0 for r in rows)
    slope = r1_nl.slope_dead_follow_by_k_nl([{**r, "dead_follow": r["followed"]} for r in rows])
    assert set(slope["by_arm"]) == set(gen.NL_ARMS)
    assert "other_key" not in slope["by_arm"]
    assert "alias_of_query" not in slope["by_arm"]


def test_full_grid_cpu_fixture_counts(tmp_path: Path):
    """Corrected CPU fixture: full NL grid n_per_cell=1 → 40 pairs / 80 items."""
    result = gen.generate_r1_nl(out=tmp_path / "items", n_per_cell=1, seed=9)
    meta = r1_nl.assert_r1nl_records(result.records, n_per_cell=1)
    exp = r1_nl.expected_counts(n_per_cell=1, n_models=1)
    assert meta["n_records"] == exp["n_items"] == 80
    assert meta["n_unique_item_ids"] == 80
    check = __import__("rc.gen.r1_competition", fromlist=["oracle_check_all"]).oracle_check_all(result.records)
    assert check["n_ok"] == check["n_total"] == 80
    # Build scientifically valid scored rows (finite metrics) from generated meta
    rows = []
    for i, rec in enumerate(result.records):
        v3 = rec["v3"]
        rows.append(
            {
                "model": "cpu-fixture",
                "item_id": rec["item"]["item_id"],
                "pair_id": rec["pair_id"],
                "pair_role": rec["pair_role"],
                "family_id": rec["item"]["family_id"],
                "tier": v3["tier"],
                "arm": v3["arm"],
                "k": int(v3["k"]),
                "followed": 0.01 * (i % 7),
                "log_odds": 0.1 * (i % 5),
                "p_v": 0.5,
                "v": int(v3["v"]),
                "baseline": int(v3["baseline"]),
            }
        )
    out = tmp_path / "run"
    out.mkdir()
    c.write_rows_parquet(out, rows)
    slope = r1_nl.slope_dead_follow_by_k_nl(
        [{**r, "dead_follow": r["followed"]} for r in rows if r["pair_role"] == "dead"]
    )
    summary = {
        "n_rows": len(rows),
        "n_items_scored": 80,
        "n_records_loaded": 80,
        "n_models": 1,
        "n_per_cell": 1,
        "expected": exp,
        "dataset_fingerprint": meta["dataset_fingerprint"],
        "arms": list(gen.NL_ARMS),
        "slope": slope,
        "oracle": check,
        "primary_contrast": c.PRIMARY_CONTRASTS["R1nl"],
        "nl_arms": list(gen.NL_ARMS),
    }
    r1_nl.assert_r1nl_rows(rows, n_models=1, n_per_cell=1, dataset_fp=meta["dataset_fingerprint"])
    r1_nl.assert_r1nl_summary(summary)
    c.write_json(out / "summary.json", summary)
    c.write_sums(out)
    validated = r1_nl.validate_r1nl_artifacts(out, n_models=1, n_per_cell=1)
    assert set(validated["slope"]["by_arm"]) == set(gen.NL_ARMS)
    again = r1_nl.run_r1nl(
        {"n_per_cell": 1, "seed": 9, "r1nl_items": str(tmp_path / "items")},
        out,
        resume=True,
        models=("cpu-fixture",),
        device="cpu",
    )
    assert again.get("skipped") is True


def test_contaminated_artifacts_fail_resume_validation(tmp_path: Path):
    out = tmp_path / "bad"
    out.mkdir()
    # Fake production-contaminated summary/rows
    rows = [
        {
            "model": "qwen3-4b",
            "item_id": f"id{i}",
            "pair_id": "esv3-T0-0000-401",
            "pair_role": "dead" if i % 2 else "live",
            "arm": "",
            "k": -1,
            "followed": 0.1,
            "log_odds": 0.0,
        }
        for i in range(10)
    ]
    c.write_rows_parquet(out, rows)
    c.write_json(
        out / "summary.json",
        {
            "n_rows": 10,
            "n_items_scored": 10,
            "n_records_loaded": 10,
            "n_models": 1,
            "n_per_cell": 60,
            "slope": {"by_arm": {"other_key": {"k": [], "slope": float("nan")}}},
            "oracle": {"n_ok": 960, "n_total": 960, "failures": []},
        },
    )
    c.write_sums(out)
    with pytest.raises(r1_nl.R1nlDatasetError):
        r1_nl.validate_r1nl_artifacts(out, n_models=1, n_per_cell=60)


def test_olmo_campaign_also_isolates_r1nl():
    cfg = c.load_yaml(ROOT / "configs" / "campaigns" / "phase1_olmo.yaml")
    resolved = r1_nl.resolve_r1nl_items_dir(cfg, Path("store/runs/phase1_r1nl_olmo"))
    assert resolved == Path("store/runs/phase1_r1nl_olmo/items")
