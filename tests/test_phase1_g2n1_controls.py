"""G2n1 control-set coverage, v2 fit/val split, and random-seed policy."""

from __future__ import annotations

from pathlib import Path

import pytest

from rc.cli import app as _cli_app  # noqa: F401
from rc.exp import exec_status as mech
from rc.exp import exec_status_repr as repr_mod
from rc.exp.phase1 import g2_n1
from rc.exp.phase1 import g2_n1_controls as controls
from rc.exp.phase1 import g2_split as split_mod
from rc.exp.phase1.tiny import qwen3_tiny, write_pair_store


def test_legacy_still_default_and_cycled():
    rows = g2_n1.rule_labelled_context_prior(6)
    facts = {r["fact_id"] for r in rows}
    assert len(facts) == 3  # only 3 unique underlying facts
    cs = g2_n1.rule_labelled_copy_suppress(4)
    assert len({r["fact_id"] for r in cs}) == 2


def test_v2_cvp_unique_facts_and_prompt_only_extract():
    cvp = controls.build_context_prior_v2(n_fit_facts=8, n_val_facts=4, paraphrases_per_fact=2)
    cov_fit = controls.coverage_report(cvp.fit)
    cov_val = controls.coverage_report(cvp.val)
    assert cov_fit["n_facts"] == 8
    assert cov_val["n_facts"] == 4
    assert cov_fit["n_families"] == 8
    assert set(cov_fit["label_counts"]) == {"context", "prior"}
    # Fit/val facts disjoint
    fit_facts = {r["fact_id"] for r in cvp.fit}
    val_facts = {r["fact_id"] for r in cvp.val}
    assert fit_facts.isdisjoint(val_facts)
    # Extraction stops at the question; final answer line is only in full text.
    for r in cvp.fit:
        assert r["text"].splitlines()[-1] == r["answer_audit"]
        assert r["extract_text"].splitlines()[-1] != r["answer_audit"]
        # Last extract line is the question (not the country answer token line).
        assert r["extract_text"].splitlines()[-1] != r["answer_audit"]
    # Each extract is shared by the two labels (context/prior) → ≈50% duplicate rate is expected.
    assert cov_fit["n_unique_extract_texts"] == cov_fit["n_items"] // 2
    assert cov_fit["duplicate_extract_rate"] == pytest.approx(0.5)


def test_v2_copy_multiple_templates_and_cues():
    cs = controls.build_copy_suppress_v2(n_fit_facts=8, n_val_facts=4, paraphrases_per_fact=2)
    templates = {r["template_id"] for r in cs.fit}
    assert len(templates) > 2
    assert {r["label"] for r in cs.fit} == {"copy", "suppress"}
    # More than one suppress cue wording
    suppress_texts = [r["text"] for r in cs.fit if r["label"] == "suppress"]
    assert any("Fact check" in t for t in suppress_texts)
    assert any("Correction" in t or "Actually" in t or "Verified" in t for t in suppress_texts)
    fit_f = {r["fact_id"] for r in cs.fit}
    val_f = {r["fact_id"] for r in cs.val}
    assert fit_f.isdisjoint(val_f)


def test_load_control_sets_legacy_vs_v2():
    leg = controls.load_control_sets({"control_set": "legacy", "n_fit": 4})
    assert leg["control_set"] == "legacy"
    assert leg["coverage"]["context_vs_prior_val"]["n_items"] == 0
    v2 = controls.load_control_sets({"control_set": "v2"})
    assert v2["control_set"] == "v2"
    assert v2["coverage"]["context_vs_prior_val"]["n_items"] > 0
    assert "not a claim" in v2["disclaimer"].lower() or "Do not claim" in v2["disclaimer"]


def test_random_seed_policy_item_matches_g2():
    pol = g2_n1.random_seed_policy({"random_seed_mode": "item"})
    assert pol["random_seed_mode"] == "item"
    seed = 0
    layer = 16
    item = "abc"
    assert split_mod.stable_int_seed(seed, layer, item, "g2-random") == split_mod.stable_int_seed(
        seed, layer, item, "g2-random"
    )


def test_heldout_diagnostic_runs_on_tiny(tmp_path: Path):
    from rc.exp.phase1 import g2 as g2_mod

    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=1)
    cvp = controls.build_context_prior_v2(n_fit_facts=4, n_val_facts=2, paraphrases_per_fact=1)
    direc = controls.fit_labelled_direction(
        loaded, cvp.fit, pos_label="context", neg_label="prior", layer=0, resid_at=g2_mod._resid_at,
    )
    diag = controls.heldout_contrast_diagnostic(
        loaded,
        direc,
        cvp.val,
        pos_label="context",
        neg_label="prior",
        layer=0,
        resid_at=g2_mod._resid_at,
    )
    assert diag["n_val"] > 0
    assert "separation" in diag


def test_g2n1_v2_e2e_tiny(tmp_path: Path):
    write_pair_store(tmp_path / "pairs", n_pairs=8, tiers=("T0", "T2", "T3"))
    units = repr_mod.units_from_records(mech.load_exec_records(tmp_path / "pairs"), set_name="v3")
    loaded = qwen3_tiny(n_layers=4, d_model=32, n_heads=4, n_kv=2, seed=2)
    g2_n1.run_g2n1(
        {
            "n_fit": 4,
            "max_eval": 2,
            "seed": 0,
            "control_set": "v2",
            "cvp_n_fit_facts": 4,
            "cvp_n_val_facts": 2,
            "cs_n_fit_facts": 4,
            "cs_n_val_facts": 2,
            "control_paraphrases": 1,
            "random_seed_mode": "item",
            "alphas": [0.0, 1.0],
        },
        tmp_path / "g2n1",
        loaded=loaded,
        units=units,
    )
    import json

    summary = json.loads((tmp_path / "g2n1" / "summary.json").read_text(encoding="utf-8"))
    assert summary["control_set"] == "v2"
    assert summary["random_seed_policy"]["random_seed_mode"] == "item"
    assert (tmp_path / "g2n1" / "heldout_diagnostics.json").is_file()
    assert (tmp_path / "g2n1" / "control_coverage.json").is_file()
    # Legacy comparison cosines present under v2
    layer_key = next(iter(summary["cosines"]))
    assert "v2_cvp_vs_legacy_cvp" in summary["cosines"][layer_key]
