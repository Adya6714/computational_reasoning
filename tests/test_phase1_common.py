"""Phase 1 shared helpers: sanity gate, cells, slopes, random heads."""

from __future__ import annotations

import pytest

from rc.exp.phase1 import common as c


def test_sanity_gate_passes_within_tol():
    c.sanity_gate(0.50, 0.51, tolerance=0.02)
    c.sanity_gate(0.50, 0.50)


def test_sanity_gate_aborts_outside_tol():
    with pytest.raises(RuntimeError, match="sanity gate failed"):
        c.sanity_gate(0.50, 0.55, tolerance=0.02)


def test_parse_heads_and_frozen_share():
    heads = c.parse_head_specs(["L23H5", "21:11", (24, 1)])
    assert heads == [(23, 5), (21, 11), (24, 1)]
    assert c.frozen_attention_share(0.8, 0.4) == pytest.approx(0.5)


def test_layer_matched_random_heads_preserve_layers():
    base = list(c.G1_FETCH_HEADS)
    sets = c.layer_matched_random_heads(base, n_model_heads=32, seed=3, n_sets=5)
    assert len(sets) == 5
    base_layers = sorted(L for L, _ in base)
    for s in sets:
        assert sorted(L for L, _ in s) == base_layers
        assert set(s).isdisjoint(set(base)) or len(set(s) & set(base)) < len(base)


def test_slope_in_k():
    assert c.slope_in_k([0, 1, 2, 4], [0.0, 0.1, 0.2, 0.4]) == pytest.approx(0.1)


def test_primary_contrasts_cover_all():
    for key in ("AG", "G1", "G1b", "G2", "G2n1", "R1", "R1nl", "L1", "L1n3", "W1", "W1b"):
        assert key in c.PRIMARY_CONTRASTS
        assert key in c.RESULT_SPECS
        block = c.primary_contrast_block(key)
        assert block["primary_contrast"]
        assert "git_commit" in block


def test_measured_g1_cost_calibration():
    assert c.MEASURED_G1_FORWARDS == 9600
    assert c.MEASURED_G1_MINUTES_A100 == 9.0
    assert c.SEC_PER_FORWARD_QWEN3_4B == pytest.approx(0.05625)
    assert c.SEC_PER_FORWARD_OLMO3_7B == pytest.approx(0.05625 * 1.8)
    est = c.cost_from_forwards(9600, setup_hours=0.0, model_family_name="qwen")
    assert est.hours_a100 == pytest.approx(0.15)  # 9 min
    # Rates already include GST — no ×1.18
    assert est.rupees_a100_gst == pytest.approx(0.15 * c.A100_RUPEES_PER_HOUR)
    olmo = c.cost_from_forwards(9600, setup_hours=0.0, model_family_name="olmo")
    assert olmo.hours_a100 == pytest.approx(0.15 * 1.8)


def test_g1b_n_random_sets_allowed():
    assert c.resolve_g1b_n_random_sets(None) == 20
    assert c.resolve_g1b_n_random_sets({"n_random_sets": 10}) == 10
    with pytest.raises(ValueError, match="n_random_sets"):
        c.resolve_g1b_n_random_sets({"n_random_sets": 15})


def test_stamp_measured_timing(tmp_path):
    out = tmp_path / "step"
    out.mkdir()
    c.write_json(out / "summary.json", {"n_rows": 100})
    timing = c.stamp_measured_timing(out, gpu_seconds=56.25, forwards=1000, model_family_name="qwen")
    assert timing["measured_sec_per_forward"] == pytest.approx(0.05625)
    summary = __import__("json").loads((out / "summary.json").read_text())
    assert summary["measured_sec_per_forward"] == pytest.approx(0.05625)
    assert summary["timing"]["assumed_sec_per_forward"] == pytest.approx(0.05625)


def test_write_sums(tmp_path):
    (tmp_path / "a.txt").write_text("hi\n", encoding="utf-8")
    path = c.write_sums(tmp_path)
    assert path.name == "SHA256SUMS"
    assert c.have_sums(tmp_path)


def test_assert_results_and_write_rows(tmp_path):
    import pandas as pd

    out = tmp_path / "g1"
    out.mkdir()
    with pytest.raises(RuntimeError, match="refused to finish|missing"):
        c.assert_results(out, "G1")
    c.write_rows_parquet(out, [{"pair_id": "p0", "arm": "i_ii", "effect_full": 1.0}])
    counts = c.assert_results(out, "G1")
    assert counts["rows.parquet"] >= 1
    assert len(pd.read_parquet(out / "rows.parquet")) == 1
    with pytest.raises(RuntimeError, match="empty"):
        c.write_rows_parquet(out, [])
