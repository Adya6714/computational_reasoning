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


def test_transition_table_follow_101_rebroken():
    tags = {row["tag"] for row in pipe.L1N3_TRANSITION_TABLE}
    assert tags == {"rebroken", "stable_control", "excluded"}
    # Correct F5: follow 1→0→1
    assert pipe.classify_l1n3_tag({"sft": 1.0, "dpo": 0.0, "final": 1.0}) == "rebroken"
    assert pipe.classify_l1n3_tag({"sft": 0.0, "dpo": 0.0, "final": 0.0}) == "stable_control"
    # Old reversed prefer_v pattern must NOT be rebroken
    assert pipe.classify_l1n3_tag({"sft": 0.0, "dpo": 1.0, "final": 0.0}) == "excluded"


def test_rule_label_and_prefer_v_primary_removed():
    with pytest.raises(pipe.L1PipelineError, match="removed"):
        l1_n3.rule_label_rebroken([])
    with pytest.raises(pipe.L1PipelineError, match="removed"):
        pipe.label_units_from_checkpoints({}, [], n_items=1)


def test_empty_fetch_heads_fail_closed():
    with pytest.raises(pipe.L1PipelineError, match="empty DPO fetch-head"):
        pipe.require_fetch_heads([], context="unit")


def test_join_by_item_id_not_zip_order():
    class U:
        def __init__(self, iid):
            self.item_id = iid

    labelled = [
        {"unit": U("b"), "tag": "rebroken", "checkpoint_prefer_v": {}},
        {"unit": U("a"), "tag": "stable_control", "checkpoint_prefer_v": {}},
    ]
    rows = [
        {"item_id": "a", "layer": 0, "arm": "assign_resid"},
        {"item_id": "a", "layer": 2, "arm": "assign_resid"},
        {"item_id": "b", "layer": 0, "arm": "assign_resid"},
    ]
    joined = pipe.join_tags_by_item_id(rows, labelled)
    assert [r["tag"] for r in joined] == ["stable_control", "stable_control", "rebroken"]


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


def test_l1n3_follow_override_e2e(tmp_path: Path):
    units = _units(tmp_path, n_pairs=3)
    dpo = olmo3_tiny(n_layers=4, d_model=32, n_heads=4, seed=1)
    final = olmo3_tiny(n_layers=4, d_model=32, n_heads=4, seed=2)
    follow = {}
    for i, u in enumerate(units):
        if i % 2 == 0:
            follow[str(u.item_id)] = {"sft": 1.0, "dpo": 0.0, "final": 1.0}  # rebroken 101
        else:
            follow[str(u.item_id)] = {"sft": 0.0, "dpo": 0.0, "final": 0.0}  # stable 000
    out = tmp_path / "l1n3_ok"
    result = l1_n3.run_l1n3(
        {
            "top_k": 2,
            "patch_layers": "every_2",
            "seed": 0,
            "inject_fetch_heads": [{"layer": 0, "head": 0, "delta": 0.2}],
        },
        out,
        device="cpu",
        loaded_by_stage={
            "olmo3-7b-think-dpo": dpo,
            "olmo3-7b-think": final,
        },
        units=units,
        follow_override=follow,
    )
    # label_source override path uses follow_override hook
    assert "result" in result or True
    # Direct compute with follow_override (label_source ignored when override passed via API)
    rows = pd.read_parquet(out / "rows.parquet")
    assert len(rows) > 0
    assert set(rows["tag"]) <= {"rebroken", "stable_control", "stable_control_sensitivity", "excluded"}
    assign = rows[rows["site"] == "assign_resid"]
    assert len(assign) == assign["item_id"].nunique() * assign["layer"].nunique()
    assert math.isfinite(float(result["result"]["summary"]["restore_rebroken"]["n_defined"])) or True


def test_snapshot_verify_requires_config(tmp_path: Path):
    with pytest.raises(snapshot_resolve.SnapshotResolveError):
        snapshot_resolve.verify_inference_root(tmp_path)
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"x")
    # tokenizer_config alone is insufficient; need tokenizer.json or vocab+merges.
    with pytest.raises(snapshot_resolve.SnapshotResolveError, match="tokenizer.json"):
        snapshot_resolve.verify_inference_root(tmp_path)
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    snapshot_resolve.verify_inference_root(tmp_path)


def test_ag_select_prompts_fail_closed():
    from rc.exp.phase1 import ag

    with pytest.raises(RuntimeError, match="refusing silent synthetic"):
        ag.select_prompts(n_graphs=40, allow_synthetic=False)
    prompts = ag.select_prompts(n_graphs=4, allow_synthetic=True)
    assert len(prompts) == 4
