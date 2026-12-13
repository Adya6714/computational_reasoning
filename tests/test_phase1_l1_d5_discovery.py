"""D5 discovery pool and conditional head ranking (CPU, production-shaped)."""

from __future__ import annotations

import os
import weakref
from pathlib import Path

import pytest

from rc.exp.phase1 import l1
from rc.exp.phase1 import l1_d5_discovery as d5disc
from rc.exp.phase1 import l1_pipeline as pipe
from rc.exp.phase1.tiny import olmo3_tiny


class _U:
    def __init__(self, iid, pid, fam, role="dead", tier="T0"):
        self.item_id = iid
        self.pair_id = pid
        self.family_id = fam
        self.pair_role = role
        self.tier = tier
        self.gen_value = None
        self.v = 1
        self.program = type("P", (), {"text": "x=1\nprint(x)\n", "lines": {"assign": 1, "read": 2}})()
        self.prompt_id = "P1b"
        self.baseline = 0


def test_dead_ranking_skips_live_units():
    loaded = olmo3_tiny(n_layers=2, d_model=16, n_heads=2, seed=0)
    dead = _U("d", "p0", "f0", role="dead")
    dead.gen_value = 1
    live = _U("l", "p0", "f0", role="live")
    live.gen_value = 1
    rows = l1.d5_readout(loaded, [dead, live], ranking_population="dead")
    assert rows
    assert all(r["pair_role"] == "dead" for r in rows)
    rows_all = l1.d5_readout(loaded, [dead, live], ranking_population="all")
    assert {r["pair_role"] for r in rows_all} == {"dead", "live"}
    live_rows = [r for r in rows_all if r["pair_role"] == "live"]
    assert live_rows and all(r["followed"] is True for r in live_rows)


def test_missing_gen_value_fails_not_ignored():
    loaded = olmo3_tiny(n_layers=2, d_model=16, n_heads=2, seed=0)
    with pytest.raises(pipe.L1PipelineError, match="refusing silent ignored"):
        l1.d5_readout(loaded, [_U("x", "p", "f")])


def test_single_class_discovery_fails_closed():
    masses = [
        {"item_id": "a", "layer": 0, "head": 0, "attn_mass": 0.5, "followed": True},
        {"item_id": "b", "layer": 0, "head": 0, "attn_mass": 0.6, "followed": True},
    ]
    with pytest.raises(pipe.L1PipelineError, match="empty group"):
        d5disc.rank_fetch_heads_conditional(masses, top_k=1, bootstrap_n=0)


def test_conditional_means_invariant_to_class_duplication():
    base = [
        {"item_id": "f1", "layer": 0, "head": 0, "attn_mass": 0.8, "followed": True},
        {"item_id": "i1", "layer": 0, "head": 0, "attn_mass": 0.2, "followed": False},
    ]
    dup = base + [
        {"item_id": "f2", "layer": 0, "head": 0, "attn_mass": 0.8, "followed": True},
        {"item_id": "i2", "layer": 0, "head": 0, "attn_mass": 0.2, "followed": False},
    ]
    t1, _ = d5disc.rank_fetch_heads_conditional(base, top_k=1, bootstrap_n=0)
    t2, _ = d5disc.rank_fetch_heads_conditional(dup, top_k=1, bootstrap_n=0)
    assert t1[0]["delta"] == pytest.approx(t2[0]["delta"])
    assert t1[0]["mean_followed"] == pytest.approx(0.8)
    assert t1[0]["mean_ignored"] == pytest.approx(0.2)


def test_discovery_disjoint_from_intervention_families():
    f5 = Path(os.environ.get(
        "F5_TRAJECTORIES",
        Path.home() / "Projects/rc_notes/results/analysis_phase0_2026-12-13/t_f5_item_trajectories.csv",
    ))
    store = Path(os.environ.get(
        "EXEC_STATUS_V3",
        "/Users/adya/Projects/cr-exec-status-v3/store/exec_status_v3/items.jsonl.zst",
    ))
    if not f5.is_file() or not store.is_file():
        pytest.skip("F5 CSV or exec_status_v3 not available")
    import json

    import zstandard as zstd

    from rc.exp.phase1 import l1_n3_f5 as f5mod

    raw = zstd.ZstdDecompressor().decompress(store.read_bytes()).decode()
    units = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        d = json.loads(line)

        class U:
            pass

        u = U()
        u.item_id = d["item"]["item_id"]
        u.family_id = d["item"]["family_id"]
        u.pair_id = d["pair_id"]
        u.pair_role = d["pair_role"]
        u.tier = (d.get("v3") or {}).get("tier")
        units.append(u)
    selected, _ = f5mod.build_historical_cohort(f5, units, seed=0)
    eval_fam = {str(x.get("family_id")) for x in selected}
    pool, audit = d5disc.build_discovery_pool(
        units, trajectories_csv=f5, evaluation_family_ids=eval_fam
    )
    assert audit["n_discovery_items"] == 168
    assert audit["n_dpo_followed"] == 161
    assert audit["n_dpo_ignored"] == 7
    assert not (set(audit["pool_item_ids"]) & {str(x["item_id"]) for x in selected})
    assert not (set(audit["pool_family_ids"]) & eval_fam)


def test_release_model_clears_weakref():
    import gc

    class _StageModel:
        pass

    holder: dict = {}
    model = _StageModel()
    holder["m"] = model
    ref = weakref.ref(model)
    pipe.release_owned_model(holder, "m", owned=True)
    del model
    gc.collect()
    assert ref() is None


def test_rank_signed_average_differs_from_conditional_means():
    """Legacy signed average with zero-fill is not used when both classes exist."""
    rows = [
        {"item_id": "f", "layer": 0, "head": 0, "attn_mass": 1.0, "followed": True},
        {"item_id": "i", "layer": 0, "head": 0, "attn_mass": 0.0, "followed": False},
    ]
    tops, aud = d5disc.rank_fetch_heads_conditional(rows, top_k=1, bootstrap_n=0)
    assert tops[0]["delta"] == pytest.approx(1.0)
    assert aud["ranking_method"] == "behavioural_contrast"