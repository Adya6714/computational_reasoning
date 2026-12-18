"""S1 scientific production: oracles, enrichment, probes, discovery/eval freeze."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rc.exp.phase2.act_cache import ActivationCache, CacheKey
from rc.exp.phase2.counterfactuals import make_arithmetic_consumer_program
from rc.exp.phase2.probes import (
    family_clustered_accuracy_ci,
    paired_live_dead_consistency,
    random_feature_control,
    run_probe_battery,
)
from rc.exp.phase2.s1_manifest import build_counterfactual_manifest, build_manifest, write_manifest
from rc.exp.phase2.s1_oracle import execute_program_oracle
from rc.exp.phase2.s1_science import (
    ARTIFACT_SCIENTIFIC_ANALYSIS,
    evaluate_frozen_split,
    run_scientific_probe_pipeline,
    science_budget_plan,
    select_discovery_layer_site,
)


def test_cf_oracle_exec_matches_manifest():
    it = make_arithmetic_consumer_program(
        original=2, assigned=5, guard_true=True, consumer_op="+3", item_id="t", family_id="f"
    )
    assert execute_program_oracle(it.program) == it.oracle_value == 8
    dead = make_arithmetic_consumer_program(
        original=2, assigned=5, guard_true=False, consumer_op="+3", item_id="t2", family_id="f"
    )
    assert execute_program_oracle(dead.program) == dead.oracle_value == 5


def test_production_manifest_oracle_verified_and_family_split():
    man = build_manifest("counterfactual", design="production", verify_oracles=True)
    assert man.notes["oracle_verification"]["all_ok"] is True
    assert len(man.discovery_families) >= 8
    assert len(man.evaluation_families) >= 6
    # LIVE/DEAD share family
    by_fam: dict[str, set[str]] = {}
    for it in man.items:
        by_fam.setdefault(it.family_id, set()).add(it.pair_role)
    assert all({"live", "dead"} <= roles for roles in by_fam.values())
    # discovery/eval disjoint
    assert set(man.discovery_families).isdisjoint(man.evaluation_families)


def test_pilot_family_exclusion(tmp_path: Path):
    pilot = build_counterfactual_manifest(design="pilot")
    ppath = tmp_path / "pilot.json"
    write_manifest(pilot, ppath)
    prod = build_manifest(
        "counterfactual",
        design="production",
        exclude_pilot_families=True,
        pilot_manifest_path=ppath,
        verify_oracles=True,
    )
    pilot_fams = {m.family_id for m in pilot.items}
    prod_fams = {m.family_id for m in prod.items}
    assert pilot_fams.isdisjoint(prod_fams)
    assert "pilot_family_exclusion" in prod.notes


def test_historical_enrichment_has_programs():
    items = Path("store/exec_status_v3/items.jsonl.zst")
    if not items.is_file():
        pytest.skip("historical exec_status_v3 items not available")
    man = build_manifest("historical", enrich_historical=True, verify_oracles=False)
    assert len(man.items) >= 320
    assert all(m.program.strip() for m in man.items)
    assert man.notes.get("enriched") is True


def test_probe_battery_controls_present():
    rng = np.random.default_rng(0)
    n, d = 48, 12
    y = np.array([i % 3 for i in range(n)])
    x = rng.normal(size=(n, d))
    for i in range(n):
        x[i, y[i]] += 2.5
    fam = [f"f{i // 4}" for i in range(n)]
    toks = [[i, i + 1] for i in range(n)]
    pos = list(range(n))
    lengths = [10 + (i % 5) for i in range(n)]
    cands = list(y)
    templates = ["A" if i % 2 == 0 else "B" for i in range(n)]
    results = run_probe_battery(
        x,
        y,
        fam,
        token_ids=toks,
        positions=pos,
        prompt_lengths=lengths,
        candidate_ids=cands,
        templates=templates,
        n_perm=3,
    )
    names = {r.name for r in results}
    for need in (
        "linear",
        "shuffled_label_control",
        "random_feature_control",
        "lexical_baseline",
        "positional_baseline",
        "prompt_length_baseline",
        "family_membership_baseline",
        "candidate_identity_baseline",
        "mlp_capacity_controlled",
    ):
        assert need in names
    rnd = random_feature_control(x, y, fam)
    assert "value" in rnd


def test_paired_consistency_and_cluster_ci():
    pred = {"a": 1, "b": 2, "c": 1, "d": 9}
    oracle = {"a": 1, "b": 2, "c": 1, "d": 2}
    roles = {"a": "live", "b": "dead", "c": "live", "d": "dead"}
    pairs = {"a": "p1", "b": "p1", "c": "p2", "d": "p2"}
    out = paired_live_dead_consistency(pred, oracle, roles, pairs)
    assert out["n_pairs"] == 2
    assert out["n_consistent"] == 1
    y = np.array([0, 1, 0, 1, 0, 1])
    pred_y = np.array([0, 1, 0, 0, 0, 1])
    fam = ["f0", "f0", "f1", "f1", "f2", "f2"]
    ci = family_clustered_accuracy_ci(y, pred_y, fam, n_boot=50)
    assert 0.0 <= ci["ci_low"] <= ci["accuracy"] <= ci["ci_high"] <= 1.0


def _seed_cache_for_manifest(man, cache_dir: Path, *, checkpoint: str = "SFT", layers=(0, 2, 4)):
    from rc.exp.phase2.checkpoints import CHECKPOINT_PINS

    cache = ActivationCache(cache_dir)
    rev = CHECKPOINT_PINS[checkpoint]["revision"]
    rng = np.random.default_rng(0)
    d = 16
    for it in man.items:
        key = CacheKey(
            item_id=it.item_id,
            checkpoint=checkpoint,
            revision=rev,
            site_keys=("assign_orig", "guard", "assign_compete", "use"),
            layers=tuple(layers),
            prompt_sha256="x" * 64,
        )
        # Plant oracle signal at use site for discovery families.
        resid = rng.normal(size=(len(layers), 4, d)).astype(np.float32)
        for li, _L in enumerate(layers):
            resid[li, 3, it.oracle_value % d] += 3.0
        cache.store(
            key,
            {
                "resid": resid,
                "position_keys": np.array(["assign_orig", "guard", "assign_compete", "use"]),
                "layers": np.array(layers),
            },
            positions={"assign_orig": 1, "guard": 2, "assign_compete": 3, "use": 4},
            d_model=d,
            extra={"family_id": it.family_id, "n_tokens": 8, "token_ids": [1, 2, 3]},
        )
    return cache


def test_discovery_selection_freezes_eval(tmp_path: Path):
    man = build_manifest("counterfactual", design="production", verify_oracles=True)
    # Shrink for CPU speed while keeping splits
    keep_disc = set(man.discovery_families[:8])
    keep_eval = set(man.evaluation_families[:6])
    man.items = [m for m in man.items if m.family_id in keep_disc or m.family_id in keep_eval]
    man.discovery_families = sorted(keep_disc)
    man.evaluation_families = sorted(keep_eval)
    man.n_pairs = len({m.pair_id for m in man.items})
    mpath = tmp_path / "manifest.json"
    write_manifest(man, mpath)
    cache_dir = tmp_path / "cache"
    _seed_cache_for_manifest(man, cache_dir, layers=(0, 2, 4))
    sel = select_discovery_layer_site(
        cache_dir, mpath, checkpoint="SFT", layer_candidates=(0, 2, 4), site_candidates=("use",), out_dir=tmp_path
    )
    assert sel["evaluation_untouched"] is True
    assert sel["artifact_class"] == ARTIFACT_SCIENTIFIC_ANALYSIS
    layer = int(sel["selected"]["layer"])
    # Eval without confirmatory flag
    ev = evaluate_frozen_split(
        cache_dir,
        mpath,
        checkpoint="SFT",
        layer=layer,
        site="use",
        split="evaluation",
        selection_path=tmp_path / "s1_discovery_selection.json",
        allow_confirmatory=False,
        out_dir=tmp_path,
    )
    assert "NOT_CONFIRMATORY" in ev["result_status"]
    assert "execution_status" in ev["targets"]
    assert "competing_value" in ev["targets"]
    # Wrong layer must refuse
    with pytest.raises(RuntimeError, match="frozen selection"):
        evaluate_frozen_split(
            cache_dir,
            mpath,
            checkpoint="SFT",
            layer=layer + 2 if layer + 2 in (0, 2, 4) else 0,
            site="use",
            split="evaluation",
            selection_path=tmp_path / "s1_discovery_selection.json",
        )


def test_science_pipeline_and_budget(tmp_path: Path):
    man = build_manifest("counterfactual", design="production", verify_oracles=True)
    keep = set(man.discovery_families[:8]) | set(man.evaluation_families[:6])
    man.items = [m for m in man.items if m.family_id in keep]
    man.discovery_families = sorted({m.family_id for m in man.items if m.split == "discovery"})
    man.evaluation_families = sorted({m.family_id for m in man.items if m.split == "evaluation"})
    mpath = tmp_path / "manifest.json"
    write_manifest(man, mpath)
    cache_dir = tmp_path / "cache"
    _seed_cache_for_manifest(man, cache_dir, layers=(0, 2))
    out = run_scientific_probe_pipeline(
        cache_dir=cache_dir,
        manifest_path=mpath,
        out_dir=tmp_path / "science",
        checkpoint="SFT",
        allow_confirmatory=False,
    )
    assert out["allow_confirmatory"] is False
    assert (tmp_path / "science" / "s1_science_summary.json").is_file()
    budget = science_budget_plan()
    assert budget["s1_total_ceiling_rupees"] == 250.0
    assert budget["engineering_pilot_rupees"] == 40.0


def test_science_launcher_paths_non_colliding():
    text = Path("scripts/launch_phase2_s1_science_jarvis.sh").read_text(encoding="utf-8")
    assert "phase2_s1_science" in text
    assert "ALLOW_PHASE2_SCIENCE_GPU_START" in text
    assert "launch_phase2_s1_jarvis.sh" in text
    # Must not rewrite engineering defaults in-place
    eng = Path("scripts/launch_phase2_s1_jarvis.sh").read_text(encoding="utf-8")
    assert "phase2_s1_jl" in eng
