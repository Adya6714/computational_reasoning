"""Production-path integrity for L1 / L1n3 / donor cache / labels / controls (CPU only)."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from rc.exp import exec_status as mech
from rc.exp import exec_status_repr as repr_mod
from rc.exp.phase1 import l1, l1_n3, snapshot_resolve
from rc.exp.phase1 import l1_pipeline as pipe
from rc.exp.phase1.tiny import olmo3_tiny, write_pair_store


def _units(tmp_path: Path, n_pairs: int = 3):
    store = tmp_path / "pairs"
    write_pair_store(store, n_pairs=n_pairs, tiers=("T2", "T3"))
    return repr_mod.units_from_records(mech.load_exec_records(store), set_name="v3")


def test_transition_table_operational_defs():
    tags = {row["tag"] for row in pipe.L1N3_TRANSITION_TABLE}
    assert tags == {"rebroken", "never_followed", "excluded"}
    assert pipe.classify_l1n3_tag({"sft": 0.0, "dpo": 1.0, "final": 0.0}) == "rebroken"
    assert pipe.classify_l1n3_tag({"sft": 1.0, "dpo": 1.0, "final": 1.0}) == "never_followed"
    assert pipe.classify_l1n3_tag({"sft": 0.0, "dpo": 0.0, "final": 0.0}) == "excluded"


def test_rule_label_rebroken_removed():
    with pytest.raises(pipe.L1PipelineError, match="removed from production"):
        l1_n3.rule_label_rebroken([])


def test_empty_fetch_heads_fail_closed():
    with pytest.raises(pipe.L1PipelineError, match="empty DPO fetch-head"):
        pipe.require_fetch_heads([], context="unit")


def test_join_by_item_id_not_zip_order():
    class U:
        def __init__(self, iid):
            self.item_id = iid

    labelled = [
        {"unit": U("b"), "tag": "rebroken", "checkpoint_prefer_v": {}},
        {"unit": U("a"), "tag": "never_followed", "checkpoint_prefer_v": {}},
    ]
    rows = [
        {"item_id": "a", "layer": 0, "arm": "assign_resid"},
        {"item_id": "a", "layer": 2, "arm": "assign_resid"},
        {"item_id": "b", "layer": 0, "arm": "assign_resid"},
    ]
    joined = pipe.join_tags_by_item_id(rows, labelled)
    assert [r["tag"] for r in joined] == ["never_followed", "never_followed", "rebroken"]


def test_coverage_rejects_truncated_layers():
    class U:
        item_id = "x"

    rows = [{"item_id": "x", "arm": "assign_resid", "layer": 0}]
    with pytest.raises(pipe.L1PipelineError, match="coverage mismatch"):
        pipe.assert_intervention_coverage(rows, [U()], "assign_resid", layers=[0, 2])


def test_restore_share_undefined_not_in_mean():
    rows = [
        {
            "tag": "rebroken",
            "dpo_restore_share": float("nan"),
            "dpo_restore_share_detail": {
                "defined": False,
                "dpo_restore_share": float("nan"),
                "reason": "zero_gap",
            },
        },
        {
            "tag": "rebroken",
            "dpo_restore_share": 0.5,
            "dpo_restore_share_detail": {"defined": True, "dpo_restore_share": 0.5},
        },
    ]
    s = pipe.summarize_restore_shares(rows, tag="rebroken")
    assert s["n_defined"] == 1
    assert s["n_undefined"] == 1
    assert s["mean_defined_only"] == pytest.approx(0.5)


def test_random_controls_disjoint():
    primary_layers = [0, 2, 4]
    rand_L = pipe.random_resid_layers(primary_layers, n_layers=8, seed=0, count=3)
    assert set(rand_L).isdisjoint(primary_layers)
    assert len(rand_L) == 3
    primary_h = [(0, 0), (0, 1), (2, 0)]
    rand_h = pipe.random_control_heads(primary_h, n_layers=4, n_heads=4, seed=3)
    assert set(rand_h).isdisjoint(primary_h)
    assert len(rand_h) == len(primary_h)
    assert sorted(L for L, _ in rand_h) == sorted(L for L, _ in primary_h)


def test_missing_donor_cache_fails(tmp_path: Path):
    units = _units(tmp_path, n_pairs=1)
    donor = olmo3_tiny(n_layers=3, d_model=32, n_heads=4, seed=1)
    recip = olmo3_tiny(n_layers=3, d_model=32, n_heads=4, seed=2)
    cache = tmp_path / "empty_cache"
    cache.mkdir()
    with pytest.raises(pipe.L1PipelineError, match="donor cache missing"):
        l1.patch_from_cache(
            recip,
            units[:1],
            cache,
            layers=[0],
            heads=[],
            donor_clean={units[0].item_id: 0.0},
            arm="assign_resid",
        )
    _ = donor


def test_l1n3_zero_rows_impossible_without_labels(tmp_path: Path):
    units = _units(tmp_path, n_pairs=2)
    dpo = olmo3_tiny(n_layers=4, d_model=32, n_heads=4, seed=1)
    final = olmo3_tiny(n_layers=4, d_model=32, n_heads=4, seed=2)
    sft = olmo3_tiny(n_layers=4, d_model=32, n_heads=4, seed=3)
    # All excluded → fail closed before synthetic success
    prefs = {
        str(u.item_id): {"sft": 0.0, "dpo": 0.0, "final": 0.0} for u in units
    }
    with pytest.raises(pipe.L1PipelineError, match="no items classified rebroken"):
        l1_n3.run_l1n3_compute(
            {"n_items": 4, "top_k": 2, "seed": 0},
            tmp_path / "l1n3_fail",
            device="cpu",
            loaded_by_stage={
                "olmo3-7b-think-sft": sft,
                "olmo3-7b-think-dpo": dpo,
                "olmo3-7b-think": final,
            },
            units=units,
            prefer_v_override=prefs,
        )


def test_l1n3_full_layer_coverage_and_id_join(tmp_path: Path):
    units = _units(tmp_path, n_pairs=3)
    dpo = olmo3_tiny(n_layers=4, d_model=32, n_heads=4, seed=1)
    final = olmo3_tiny(n_layers=4, d_model=32, n_heads=4, seed=2)
    sft = olmo3_tiny(n_layers=4, d_model=32, n_heads=4, seed=3)
    prefs = {}
    for i, u in enumerate(units):
        if i % 2 == 0:
            prefs[str(u.item_id)] = {"sft": 0.0, "dpo": 1.0, "final": 0.0}  # rebroken
        else:
            prefs[str(u.item_id)] = {"sft": 1.0, "dpo": 1.0, "final": 1.0}  # never_followed
    out = tmp_path / "l1n3_ok"
    result = l1_n3.run_l1n3(
        {"n_items": 6, "top_k": 2, "patch_layers": "every_2", "seed": 0},
        out,
        device="cpu",
        loaded_by_stage={
            "olmo3-7b-think-sft": sft,
            "olmo3-7b-think-dpo": dpo,
            "olmo3-7b-think": final,
        },
        units=units,
        prefer_v_override=prefs,
    )
    rows = pd.read_parquet(out / "rows.parquet")
    assert len(rows) > 0
    assert "tag" in rows.columns
    assert set(rows["tag"]) <= {"rebroken", "never_followed"}
    # Multi-layer assign arm: one row per item × layer
    assign = rows[rows["site"] == "assign_resid"]
    n_items = assign["item_id"].nunique()
    n_layers = assign["layer"].nunique()
    assert len(assign) == n_items * n_layers
    ctrl = __import__("json").loads((out / "random_controls.json").read_text())
    assert set(ctrl["random_resid_layers"]).isdisjoint(ctrl["primary_assign_resid_layers"])
    primary_h = {tuple(x) for x in ctrl["primary_fetch_heads"]}
    rand_h = {tuple(x) for x in ctrl["random_attn_heads"]}
    assert primary_h.isdisjoint(rand_h)
    summ = result["result"]["summary"]
    assert "n_defined" in summ["restore_rebroken"]
    assert "mean_defined_only" in summ["restore_rebroken"]
    # Undefined shares must not inflate denominator via silent 0.5
    assert not any(
        abs(float(x) - 0.5) < 1e-15 and math.isnan(float("nan"))
        for x in [summ["restore_rebroken"]["mean_defined_only"]]
    )


def test_snapshot_verify_requires_config(tmp_path: Path):
    with pytest.raises(snapshot_resolve.SnapshotResolveError):
        snapshot_resolve.verify_inference_root(tmp_path)
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"x")
    snapshot_resolve.verify_inference_root(tmp_path)


def test_ag_select_prompts_fail_closed():
    from rc.exp.phase1 import ag

    with pytest.raises(RuntimeError, match="refusing silent synthetic"):
        ag.select_prompts(n_graphs=40, allow_synthetic=False)
    prompts = ag.select_prompts(n_graphs=4, allow_synthetic=True)
    assert len(prompts) == 4
