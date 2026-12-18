"""S2/S3 scientific production CPU tests (tiny tensors; not confirmatory claims)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rc.exp.phase2.act_cache import ActivationCache, CacheKey
from rc.exp.phase2.checkpoints import CHECKPOINT_PINS
from rc.exp.phase2.s2_production import (
    ARTIFACT_EXPLORATORY,
    build_science_units,
    require_s1_discovery_sites,
    run_tiny_science,
)
from rc.exp.phase2.s2_production import (
    science_budget_plan as s2_budget,
)
from rc.exp.phase2.s3_production import adjudicate_hypotheses, run_s3_analysis
from rc.exp.phase2.s3_production import science_budget_plan as s3_budget


def test_s2_units_independent_oracles_and_distinct_cf():
    units = build_science_units(n_pairs=10, consumers=("+3", "*2"), verify_oracles=True)
    assert len(units) >= 6
    assert all(u.outcomes_distinct for u in units)
    assert any(u.unit.split == "discovery" for u in units)
    assert any(u.unit.split == "evaluation" for u in units)


def test_s2_confirmatory_requires_s1_selection(tmp_path: Path):
    with pytest.raises(RuntimeError, match="s1-discovery-selection"):
        require_s1_discovery_sites(None, allow_confirmatory=True)
    sel = {
        "selected": {"layer": 4, "site": "use"},
        "evaluation_untouched": True,
    }
    path = tmp_path / "sel.json"
    path.write_text(json.dumps(sel), encoding="utf-8")
    out = require_s1_discovery_sites(path, allow_confirmatory=True)
    assert out["layer"] == 4
    assert out["site"] == "use"


def test_s2_tiny_science_arm_battery(tmp_path: Path):
    payload = run_tiny_science(tmp_path, n_pairs=4)
    assert payload["artifact_class"] == ARTIFACT_EXPLORATORY
    assert payload["result_status"] == "NO_EXPERIMENTAL_RESULTS"
    for arm in ("clean_recipient", "sham", "assignment_patch", "norm_matched_random"):
        assert arm in payload["arms_present"]
    assert (tmp_path / "s2_science_mock_tiny.json").is_file()


def test_s2_s3_budgets():
    b2 = s2_budget()
    assert b2["s2_ceiling_rupees"] == 350.0
    b3 = s3_budget()
    assert b3["s3_ceiling_rupees"] == 300.0


def test_s3_hypothesis_adjudication_flags_non_id():
    out = adjudicate_hypotheses(
        decode_correct_a=0.7,
        decode_correct_b=0.68,
        decode_compete_a=0.3,
        decode_compete_b=0.5,
        cka=0.8,
        s2_causal_delta=None,
    )
    assert "H2_vs_H4_require_S2_causal_confirmation" in out["non_identifiability"]
    assert "H3" in out["support"]
    assert out["support"]["H3"]


def _seed_two_ckpt_cache(cache_dir: Path, n: int = 24):
    cache = ActivationCache(cache_dir)
    rng = np.random.default_rng(0)
    d = 16
    layers = (0,)
    item_ids = []
    for i in range(n):
        item_id = f"it{i:03d}"
        item_ids.append(item_id)
        fam = f"f{i // 3}"
        group = (
            "true_recurrence"
            if i % 5 == 0
            else "durable_recovery"
            if i % 5 == 1
            else "newly_introduced_assigned_error"
            if i % 5 == 2
            else "persistent_assigned_error"
            if i % 5 == 3
            else "stable_correctness"
        )
        for ck in ("SFT", "final"):
            rev = CHECKPOINT_PINS[ck]["revision"]
            key = CacheKey(
                item_id=item_id,
                checkpoint=ck,
                revision=rev,
                site_keys=("use",),
                layers=layers,
                prompt_sha256="a" * 64,
            )
            resid = rng.normal(size=(1, 1, d)).astype(np.float32)
            if ck == "final":
                resid += 0.1
            cache.store(
                key,
                {
                    "resid": resid,
                    "position_keys": np.array(["use"]),
                    "layers": np.array(layers),
                },
                positions={"use": 3},
                d_model=d,
                extra={"family_id": fam, "trajectory_group": group, "group": group},
            )
    return item_ids


def test_s3_analysis_on_seeded_cache(tmp_path: Path):
    cache_dir = tmp_path / "cache"
    item_ids = _seed_two_ckpt_cache(cache_dir)
    labels = {i: (hash(i) % 3) for i in item_ids}
    compete = {i: (hash(i) % 3 + 1) % 3 for i in item_ids}
    disc = item_ids[:16]
    out = run_s3_analysis(
        cache_dir,
        out_dir=tmp_path / "s3",
        checkpoint_a="SFT",
        checkpoint_b="final",
        layer=0,
        site="use",
        labels_correct=labels,
        labels_compete=compete,
        discovery_item_ids=disc,
        s2_causal_delta=None,
    )
    assert out["cka"] == out["cka"]  # finite
    assert "hypothesis_adjudication" in out
    assert out["hypothesis_adjudication"]["non_identifiability"]
    assert (tmp_path / "s3" / "s3_science_analysis.json").is_file()
