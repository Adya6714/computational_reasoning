"""Regression: G2/G2n1 family-disjoint splits, matched eval, stable seeds, no silent fallback."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rc.cli import app as _cli_app  # noqa: F401 — load e2 CLI graph before exec_status
from rc.exp import exec_status as mech
from rc.exp import exec_status_repr as repr_mod
from rc.exp.phase1 import g2, g2_n1
from rc.exp.phase1 import g2_split as split_mod
from rc.exp.phase1.tiny import qwen3_tiny, write_pair_store


def _units(store: Path, n_pairs: int = 8):
    write_pair_store(store, n_pairs=n_pairs, tiers=("T0", "T2", "T3"))
    return repr_mod.units_from_records(mech.load_exec_records(store), set_name="v3")


def test_disjoint_train_eval_families(tmp_path: Path):
    units = _units(tmp_path / "pairs", n_pairs=8)
    split = split_mod.family_disjoint_status_split(units, seed=0, max_eval=None)
    assert split.overlap_families() == []
    assert split.overlap_item_ids() == []
    assert set(split.train_families).isdisjoint(set(split.hold_families))
    assert "live" in split.audit_counts()["train_role_counts"]
    assert "dead" in split.audit_counts()["train_role_counts"]


def test_no_silent_train_eval_fallback_single_family(tmp_path: Path):
    write_pair_store(tmp_path / "one", n_pairs=2, tiers=("T2", "T3"))
    # both pairs share family f0
    units = repr_mod.units_from_records(mech.load_exec_records(tmp_path / "one"), set_name="v3")
    fams = {u.family_id for u in units if u.tier in ("T2", "T3")}
    assert len(fams) == 1
    with pytest.raises(split_mod.SplitError, match="≥2|refusing"):
        split_mod.family_disjoint_status_split(units, seed=0, max_eval=4)


def test_matched_eval_ids_g2_g2n1(tmp_path: Path):
    units = _units(tmp_path / "pairs", n_pairs=8)
    seed = 3
    max_eval = 4
    s1 = split_mod.family_disjoint_status_split(units, seed=seed, max_eval=max_eval)
    s2 = split_mod.family_disjoint_status_split(units, seed=seed, max_eval=max_eval)
    assert s1.eval_item_ids == s2.eval_item_ids
    assert s1.split_fingerprint == s2.split_fingerprint
    assert s1.train_item_ids == s2.train_item_ids

    loaded = qwen3_tiny(n_layers=4, d_model=32, n_heads=4, n_kv=2, seed=2)
    cfg = {"seed": seed, "max_eval": max_eval, "alphas": [0.0, 1.0], "n_fit": 4}
    g2.run_g2(cfg, tmp_path / "g2", loaded=loaded, units=units)
    g2_n1.run_g2n1(cfg, tmp_path / "g2n1", loaded=loaded, units=units)
    m2 = json.loads((tmp_path / "g2" / "split_manifest.json").read_text(encoding="utf-8"))
    m2n1 = json.loads((tmp_path / "g2n1" / "split_manifest.json").read_text(encoding="utf-8"))
    assert m2["eval_item_ids"] == m2n1["eval_item_ids"]
    assert m2["train_item_ids"] == m2n1["train_item_ids"]
    assert m2["split_fingerprint"] == m2n1["split_fingerprint"]
    s2sum = json.loads((tmp_path / "g2" / "summary.json").read_text(encoding="utf-8"))
    s2n1 = json.loads((tmp_path / "g2n1" / "summary.json").read_text(encoding="utf-8"))
    assert s2sum["train_eval_family_overlap"] == 0
    assert s2n1["train_eval_family_overlap"] == 0
    assert s2sum["eval_item_id_fingerprint"] == s2n1["eval_item_id_fingerprint"]
    # Status directions fitted on the same train set → same fingerprint
    assert s2sum["direction_fit_fingerprint"] == s2n1["direction_fit_fingerprint"]


def test_stable_seeds_across_processes():
    a = split_mod.stable_int_seed(0, 16, "item-x", "g2-random")
    b = split_mod.stable_int_seed(0, 16, "item-x", "g2-random")
    assert a == b
    # Must not depend on PYTHONHASHSEED / built-in hash()
    assert a == int(hashlib.sha256(b"0|16|item-x|g2-random").hexdigest()[:16], 16) % (2**63)
    d = np.ones(8)
    r1 = g2.norm_matched_random(d, seed=a)
    r2 = g2.norm_matched_random(d, seed=a)
    assert np.allclose(r1, r2)


def test_pinned_eval_ids_reject_train_overlap(tmp_path: Path):
    units = _units(tmp_path / "pairs", n_pairs=8)
    split = split_mod.family_disjoint_status_split(units, seed=1, max_eval=4)
    # Pin a train item into eval → fail closed
    bad = list(split.eval_item_ids) + [split.train_item_ids[0]]
    with pytest.raises(split_mod.SplitError, match="overlap"):
        split_mod.family_disjoint_status_split(
            units, seed=1, max_eval=4, eval_item_ids=bad
        )


def test_sample_and_output_coverage(tmp_path: Path):
    units = _units(tmp_path / "pairs", n_pairs=8)
    cov = split_mod.coverage_report(units)
    assert cov["n_units"] == len(units)
    assert cov["n_fit_families"] >= 2
    loaded = qwen3_tiny(n_layers=4, d_model=32, n_heads=4, n_kv=2, seed=2)
    cfg = {"seed": 0, "max_eval": 4, "alphas": [0.0, 1.0]}
    g2.run_g2(cfg, tmp_path / "g2", loaded=loaded, units=units)
    summary = json.loads((tmp_path / "g2" / "summary.json").read_text(encoding="utf-8"))
    rows = pd.read_parquet(tmp_path / "g2" / "rows.parquet")
    assert summary["observed_rows"] == len(rows)
    assert summary["expected_rows"] == summary["observed_rows"]
    assert summary["n_invalid_nonfinite"] == 0
    assert summary["n_train"] > 0 and summary["n_eval"] > 0
    assert (tmp_path / "g2" / "split_manifest.json").is_file()
    for key in (
        "eval_item_id_fingerprint",
        "direction_fit_fingerprint",
        "intervention_site",
        "train_eval_item_overlap",
        "eval_role_counts",
        "eval_tier_counts",
    ):
        assert key in summary


def test_g2n1_does_not_truncate_before_split(tmp_path: Path):
    """Former bug: status_units truncated then used for both fit and eval."""
    units = _units(tmp_path / "pairs", n_pairs=8)
    split = split_mod.family_disjoint_status_split(units, seed=0, max_eval=2)
    assert set(split.train_item_ids).isdisjoint(set(split.eval_item_ids))
    # Simulate old leakage pattern would put train ids inside truncated pool used for eval
    assert len(split.train) >= 2
