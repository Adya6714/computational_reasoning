"""G2n1 control-set coverage, v2 nondegeneracy, and random-seed policy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rc.cli import app as _cli_app  # noqa: F401
from rc.exp import exec_status as mech
from rc.exp import exec_status_repr as repr_mod
from rc.exp.phase1 import g2 as g2_mod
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


def test_v2_cvp_distinct_extracts_zero_cross_label_collisions():
    cvp = controls.build_context_prior_v2(n_fit_facts=8, n_val_facts=4, paraphrases_per_fact=2)
    cov_fit = controls.coverage_report(cvp.fit)
    cov_val = controls.coverage_report(cvp.val)
    assert cov_fit["n_facts"] == 8
    assert cov_val["n_facts"] == 4
    assert cov_fit["n_families"] == 8
    assert set(cov_fit["label_counts"]) == {"context", "prior"}
    fit_facts = {r["fact_id"] for r in cvp.fit}
    val_facts = {r["fact_id"] for r in cvp.val}
    assert fit_facts.isdisjoint(val_facts)
    # Answers are audit-only; not in the extract window.
    for r in cvp.fit:
        assert r["text"].splitlines()[-1] == r["answer_audit"]
        assert r["extract_text"].rstrip("\n").splitlines()[-1] != r["answer_audit"]
        assert r["instruction_family"] in ("context_reliance", "prior_reliance")
    # Opposite labels must NOT share extract_text (e44d3ea failure mode).
    assert cov_fit["n_unique_extract_texts"] == cov_fit["n_items"]
    assert cov_fit["duplicate_extract_rate"] == pytest.approx(0.0)
    collisions = controls.cross_label_extract_collisions(
        cvp.fit, pos_label="context", neg_label="prior"
    )
    assert collisions == []
    report = controls.assert_control_set_nondegenerate(cvp)
    assert report["fit_extract_collisions"] == 0
    assert report["val_extract_collisions"] == 0
    # Corrected example pair: same conflicting claim, distinct instruction-conditioned extracts.
    paris_ctx = [
        r for r in cvp.fit if r["label"] == "context" and r["fact_id"].startswith("Paris|")
    ]
    paris_pri = [
        r for r in cvp.fit if r["label"] == "prior" and r["fact_id"].startswith("Paris|")
    ]
    assert paris_ctx and paris_pri
    assert paris_ctx[0]["extract_text"] != paris_pri[0]["extract_text"]
    assert "England" in paris_ctx[0]["extract_text"] and "England" in paris_pri[0]["extract_text"]
    assert "passage" in paris_ctx[0]["extract_text"].lower() or "text" in paris_ctx[0]["extract_text"].lower() or "record" in paris_ctx[0]["extract_text"].lower() or "note" in paris_ctx[0]["extract_text"].lower()
    assert any(
        w in paris_pri[0]["extract_text"].lower()
        for w in ("ignore", "disregard", "unreliable", "override", "common knowledge", "world knowledge")
    )


def test_broken_identical_extract_rejected_by_assert_and_fit():
    """Regression: exact e44d3ea failure — shared extract_text across opposite labels."""
    broken = controls.build_context_prior_v2_broken_identical_extract(
        n_fit_facts=4, paraphrases_per_fact=1
    )
    collisions = controls.cross_label_extract_collisions(
        broken.fit, pos_label="context", neg_label="prior"
    )
    assert len(collisions) > 0
    with pytest.raises(controls.ControlDirectionError, match="cross-label extract_text"):
        controls.assert_control_set_nondegenerate(broken)

    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=1)
    with pytest.raises(controls.ControlDirectionError):
        controls.fit_labelled_direction_detailed(
            loaded,
            broken.fit,
            pos_label="context",
            neg_label="prior",
            layer=0,
            resid_at=g2_mod._resid_at,
        )


def test_broken_shared_extract_yields_near_zero_raw_dom_if_forced():
    """If collision gate is bypassed, identical extracts → near-zero DoM (the scientific bug)."""
    broken = controls.build_context_prior_v2_broken_identical_extract(
        n_fit_facts=4, paraphrases_per_fact=1
    )
    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=3)
    from rc.run.prompts import encode

    pos_acts, neg_acts = [], []
    for it in broken.fit:
        ids = list(encode(loaded.tok, str(it["extract_text"])))
        act = g2_mod._resid_at(loaded, ids, 0, [len(ids) - 1]).mean(axis=0)
        if it["label"] == "context":
            pos_acts.append(act)
        else:
            neg_acts.append(act)
    raw = np.asarray(pos_acts).mean(0) - np.asarray(neg_acts).mean(0)
    raw_norm = float(np.linalg.norm(raw))
    # Deterministic identical inputs → exact zero (or numerical ~0).
    assert raw_norm < controls.MIN_DIRECTION_RAW_NORM


def test_v2_copy_matched_cues_no_cross_label_collisions():
    cs = controls.build_copy_suppress_v2(n_fit_facts=8, n_val_facts=4, paraphrases_per_fact=2)
    templates = {r["template_id"] for r in cs.fit}
    assert len(templates) > 2
    assert {r["label"] for r in cs.fit} == {"copy", "suppress"}
    suppress_texts = [r["text"] for r in cs.fit if r["label"] == "suppress"]
    copy_texts = [r["text"] for r in cs.fit if r["label"] == "copy"]
    assert any("correct the claim" in t or "true city" in t or "reject that city" in t or "known fact" in t for t in suppress_texts)
    assert any("continue the claim" in t or "repeat that place" in t or "copy the city" in t for t in copy_texts)
    # Cue contrast is not a single lexical trigger shared across labels.
    assert controls.cross_label_extract_collisions(cs.fit, pos_label="suppress", neg_label="copy") == []
    claim_cities = {r.get("claim_city") for r in cs.fit}
    assert len(claim_cities) > 1  # counterbalanced claim city
    fit_f = {r["fact_id"] for r in cs.fit}
    val_f = {r["fact_id"] for r in cs.val}
    assert fit_f.isdisjoint(val_f)


def test_load_control_sets_legacy_vs_v2():
    leg = controls.load_control_sets({"control_set": "legacy", "n_fit": 4})
    assert leg["control_set"] == "legacy"
    assert leg["coverage"]["context_vs_prior_val"]["n_items"] == 0
    assert leg["collision_reports"]["context_vs_prior"]["fit_extract_collisions"] == 0
    v2 = controls.load_control_sets({"control_set": "v2"})
    assert v2["control_set"] == "v2"
    assert v2["coverage"]["context_vs_prior_val"]["n_items"] > 0
    assert v2["collision_reports"]["context_vs_prior"]["fit_extract_collisions"] == 0
    assert v2["collision_reports"]["copy_suppress"]["fit_extract_collisions"] == 0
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


def test_heldout_diagnostic_and_raw_norm_on_tiny(tmp_path: Path):
    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=1)
    cvp = controls.build_context_prior_v2(n_fit_facts=4, n_val_facts=2, paraphrases_per_fact=1)
    fit = controls.fit_labelled_direction_detailed(
        loaded, cvp.fit, pos_label="context", neg_label="prior", layer=0, resid_at=g2_mod._resid_at,
    )
    assert fit.raw_norm >= controls.MIN_DIRECTION_RAW_NORM
    assert np.isfinite(fit.raw_norm)
    assert abs(float(np.linalg.norm(fit.direction)) - 1.0) < 1e-6
    diag = controls.heldout_contrast_diagnostic(
        loaded,
        fit.direction,
        cvp.val,
        pos_label="context",
        neg_label="prior",
        layer=0,
        resid_at=g2_mod._resid_at,
        raw_norm=fit.raw_norm,
    )
    assert diag["n_val"] > 0
    assert "separation" in diag
    assert abs(diag["separation"]) >= controls.MIN_HELD_OUT_SEPARATION
    assert diag["raw_norm_fit"] == fit.raw_norm


def test_token_id_collision_check_with_tokenizer():
    loaded = qwen3_tiny(n_layers=2, d_model=16, n_heads=4, n_kv=2, seed=0)
    from rc.run.prompts import encode

    cvp = controls.build_context_prior_v2(n_fit_facts=4, n_val_facts=2, paraphrases_per_fact=1)
    cs = controls.build_copy_suppress_v2(n_fit_facts=4, n_val_facts=2, paraphrases_per_fact=1)
    def enc(s: str) -> list[int]:
        return list(encode(loaded.tok, s))

    cvp_tok = controls.cross_label_token_collisions(
        cvp.fit, pos_label="context", neg_label="prior", encode_fn=enc
    )
    cs_tok = controls.cross_label_token_collisions(
        cs.fit, pos_label="suppress", neg_label="copy", encode_fn=enc
    )
    assert cvp_tok == []
    assert cs_tok == []
    controls.assert_control_set_nondegenerate(cvp, encode_fn=enc)
    controls.assert_control_set_nondegenerate(cs, encode_fn=enc)


def test_g2n1_v2_e2e_tiny_reports_raw_norms(tmp_path: Path):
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
    assert (tmp_path / "g2n1" / "direction_raw_norms.json").is_file()
    assert (tmp_path / "g2n1" / "behavioural_diagnostics.json").is_file()
    layer_key = next(iter(summary["cosines"]))
    assert "v2_cvp_vs_legacy_cvp" in summary["cosines"][layer_key]
    raw = summary["direction_raw_norms"][layer_key]["context_vs_prior"]["raw_norm"]
    assert raw >= controls.MIN_DIRECTION_RAW_NORM
    assert summary["collision_reports"]["context_vs_prior"]["fit_extract_collisions"] == 0
    assert summary["collision_reports"]["copy_suppress"]["fit_extract_collisions"] == 0
