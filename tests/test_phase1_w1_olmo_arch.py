"""Architecture-faithful Olmo3 W1 streaming + W1b revert (CPU, no downloads)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from rc.exp import exec_status as mech
from rc.exp.phase1 import common as c
from rc.exp.phase1 import l1, w1, w1b
from rc.exp.phase1.tiny import (
    export_olmo3_tiny_checkpoints,
    load_olmo3_tiny_from_checkpoint,
    write_pair_store,
)

N_LAYERS = 2
D_MODEL = 32
N_HEADS = 4


def _f5_for_units(units, path: Path) -> Path:
    rows = []
    for i, u in enumerate(u for u in units if u.pair_role == "dead"):
        rows.append(
            {
                "pair_id": u.pair_id,
                "family_id": u.family_id,
                "tier": u.tier,
                "SFT": 0,
                "DPO": 1 if i % 2 == 0 else 0,
                "final": 0,
                "hq": 0,
                "template": "R1",
                "consumer": "SNAPSHOT",
                "alias": "copy",
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_w1_w1b_complete_olmo3_parameter_set(tmp_path: Path):
    roots = export_olmo3_tiny_checkpoints(
        tmp_path / "ckpts", n_layers=N_LAYERS, d_model=D_MODEL, n_heads=N_HEADS
    )
    # Metadata-only schema must see q_norm 1D and q_proj 2D before deltas.
    shapes = w1.peek_safetensor_shapes(roots["final"])
    assert any(n.endswith("q_norm.weight") and len(s) == 1 for n, s in shapes.items())
    assert any(n.endswith("q_proj.weight") and len(s) == 2 for n, s in shapes.items())
    schema = w1.validate_w1_tensor_schema(shapes, n_heads=N_HEADS, n_kv_heads=N_HEADS)
    assert schema["by_category"]["attn_norm"] >= 2
    assert schema["by_category"]["attn_proj"] >= 4
    assert "layernorm" in schema["by_category"]
    assert "mlp_gate" in schema["by_category"]

    w1_out = tmp_path / "w1"
    result = w1.run_w1(
        {"tolerance": 1e-4, "n_heads": N_HEADS, "n_kv_heads": N_HEADS, "sparse_n": 5, "seed": 0},
        w1_out,
        weight_roots=roots,
        fetch_heads=[(0, 0), (1, 1)],
    )
    assert (w1_out / "SHA256SUMS").is_file()
    c.verify_sha256sums(w1_out)
    rows = pd.read_parquet(w1_out / "rows.parquet")
    assert len(rows) > 0
    schema_out = json.loads((w1_out / "tensor_schema.json").read_text())
    assert schema_out["n_tensors"] == len(shapes)
    # 1D attn norms kept in global stats, never per-head.
    norm_rows = rows[rows["matrix"].astype(str).str.endswith("q_norm.weight")]
    assert not norm_rows.empty
    if "per_head_norms" in norm_rows.columns:
        assert norm_rows["per_head_norms"].isna().all()
    trans_norm = norm_rows[norm_rows["transition"] == "sft→dpo"]
    assert trans_norm["delta_norm"].notna().all()
    proj_rows = rows[rows["matrix"].astype(str).str.endswith("q_proj.weight")]
    proj_delta = proj_rows[proj_rows["transition"] == "sft→dpo"]
    assert proj_delta["per_head_norms"].notna().all()
    flagged = json.loads((w1_out / "flagged.json").read_text())["flagged_matrices"]
    assert flagged
    assert all("norm" not in n and not n.endswith(".bias") for n in flagged)
    assert any("q_proj.weight" in n or "o_proj.weight" in n for n in flagged)
    assert len(result["result"]["flagged_matrices"]) == len(flagged)

    store = tmp_path / "pairs"
    write_pair_store(store, n_pairs=1, tiers=("T2",))
    units = __import__("rc.exp.exec_status_repr", fromlist=["units_from_records"]).units_from_records(
        mech.load_exec_records(store), set_name="v3"
    )
    final = load_olmo3_tiny_from_checkpoint(roots["final"], n_layers=N_LAYERS, d_model=D_MODEL, n_heads=N_HEADS)
    name0 = flagged[0]
    before = dict(final.model.named_parameters())[name0].detach().clone()
    w1b_out = tmp_path / "w1b"
    w1b_res = w1b.run_w1b(
        {},
        w1b_out,
        device="cpu",
        w1_out=w1_out,
        loaded_final=final,
        dpo_weight_root=roots["dpo"],
        units=units,
    )
    assert w1b_res["result"]["intervention_status"] == "ok"
    assert w1b_res["result"]["applied"] == flagged
    assert (w1b_out / "SHA256SUMS").is_file()
    c.verify_sha256sums(w1b_out)
    import torch

    after = dict(final.model.named_parameters())[name0].detach()
    assert not torch.equal(after, before)
    with pytest.raises(w1b.W1bInterventionError, match="normalization"):
        w1b.assert_flagged_are_revertible(["model.layers.0.self_attn.q_norm.weight"])


def test_l1_all_transitions_from_checkpoint_dirs(tmp_path: Path):
    roots = export_olmo3_tiny_checkpoints(
        tmp_path / "ckpts", n_layers=N_LAYERS, d_model=D_MODEL, n_heads=N_HEADS
    )
    loaded = {
        "olmo3-7b-think-sft": load_olmo3_tiny_from_checkpoint(roots["sft"], n_layers=N_LAYERS, d_model=D_MODEL, n_heads=N_HEADS),
        "olmo3-7b-think-dpo": load_olmo3_tiny_from_checkpoint(roots["dpo"], n_layers=N_LAYERS, d_model=D_MODEL, n_heads=N_HEADS),
        "olmo3-7b-think-rlvr-step_0825": load_olmo3_tiny_from_checkpoint(
            roots["rlvr_0825"], n_layers=N_LAYERS, d_model=D_MODEL, n_heads=N_HEADS
        ),
        "olmo3-7b-think": load_olmo3_tiny_from_checkpoint(roots["final"], n_layers=N_LAYERS, d_model=D_MODEL, n_heads=N_HEADS),
    }
    store = tmp_path / "pairs"
    write_pair_store(store, n_pairs=2, tiers=("T2",))
    units = __import__("rc.exp.exec_status_repr", fromlist=["units_from_records"]).units_from_records(
        mech.load_exec_records(store), set_name="v3"
    )
    f5p = _f5_for_units(units, tmp_path / "f5.csv")
    out = tmp_path / "l1"
    result = l1.run_l1(
        {"n_pairs": 2, "device": "cpu", "top_k": 2, "patch_layers": "every_2", "f5_trajectories": str(f5p)},
        out,
        device="cpu",
        loaded_by_stage=loaded,
        units=units,
    )
    assert "result" in result
    rows = pd.read_parquet(out / "rows.parquet")
    assert len(rows) > 0
    assert (out / "SHA256SUMS").is_file()
    c.verify_sha256sums(out)
    arms = set(str(a) for a in rows["arm"].tolist())
    assert "d5" in arms
    assert "assign_resid" in arms
    assert "fetch_heads_z" in arms
    patch = rows[rows["arm"].isin(["assign_resid", "fetch_heads_z"])]
    pairs = {(str(s), str(d)) for s, d in zip(patch["src"], patch["dst"])}
    for src, dst in l1.PATCH_PAIRS:
        assert (src, dst) in pairs
    heads = json.loads((out / "fetch_heads.json").read_text())
    assert heads["ranking_method"] == "behavioural_contrast"
    assert heads["heads"]
