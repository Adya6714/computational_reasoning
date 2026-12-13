"""W1 sparse baseline + W1b production fail-closed tests (CPU)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from rc.cli import app
from rc.exp import exec_status as mech
from rc.exp.phase1 import common as c
from rc.exp.phase1 import w1, w1b
from rc.exp.phase1.tiny import olmo3_tiny, write_pair_store


def test_sparse_aware_baseline_and_flag():
    rng = np.random.default_rng(0)
    a = rng.normal(size=100)
    a[10:] = 0
    b = a * 0.5 + rng.normal(size=100) * 0.01
    b[10:] = 0
    sparse = w1.sparse_aware_random_baseline(a, b, seed=1, n=30)
    assert sparse["mask_frac"] < 0.2
    assert sparse["observed"] == pytest.approx(w1.cosine_delta(a, b))
    flag = w1.flag_matrix(
        "model.layers.18.mlp.gate_proj.weight",
        fetch_heads=[(23, 5)],
    )
    assert flag["flagged"] and "gate_L16_20" in flag["reasons"]


def test_w1_flags_in_compute(tmp_path: Path):
    rng = np.random.default_rng(0)
    base = {
        "model.layers.18.mlp.gate_proj.weight": rng.normal(size=(16, 16)),
        "model.layers.23.self_attn.q_proj.weight": rng.normal(size=(32, 32)),
        "model.layers.0.mlp.up_proj.weight": rng.normal(size=(16, 16)),
    }

    def bump(d, scale):
        return {k: v + rng.normal(size=v.shape) * scale for k, v in d.items()}

    state_dicts = {
        "sft": base,
        "dpo": bump(base, 0.02),
        "rlvr_0825": bump(base, 0.04),
        "final": bump(base, 0.05),
    }
    result = w1.run_w1(
        {"tolerance": 1e-4, "n_heads": 4, "sparse_n": 10},
        tmp_path / "w1",
        state_dicts=state_dicts,
        fetch_heads=[(23, 5)],
    )
    flagged = result["result"]["flagged_matrices"]
    assert any("gate_proj" in m for m in flagged)
    assert (tmp_path / "w1" / "flagged.json").is_file()


def test_revert_state_dict():
    final = {"a": np.array([1.0, 2.0]), "b": np.array([3.0])}
    dpo = {"a": np.array([9.0, 9.0]), "b": np.array([0.0])}
    out = w1b.revert_state_dict_to_dpo(final, dpo, ["a"])
    assert np.allclose(out["a"], [9.0, 9.0])
    assert np.allclose(out["b"], [3.0])
    with pytest.raises(w1b.W1bInterventionError, match="missing"):
        w1b.revert_state_dict_to_dpo(final, dpo, ["missing"])


def _units(tmp_path: Path, n_pairs: int = 1):
    store = tmp_path / "pairs"
    write_pair_store(store, n_pairs=n_pairs, tiers=("T2",))
    return __import__("rc.exp.exec_status_repr", fromlist=["units_from_records"]).units_from_records(
        mech.load_exec_records(store), set_name="v3"
    )


def test_w1b_real_tensor_reversion_tiny(tmp_path: Path):
    units = _units(tmp_path)
    final = olmo3_tiny(n_layers=2, d_model=32, n_heads=4, seed=0)
    name, param = next(iter(final.model.named_parameters()))
    before = param.detach().clone()
    dpo_state = {name: before * 0.0}
    result = w1b.run_w1b(
        {"n_items": 1, "flagged": [name]},
        tmp_path / "w1b",
        device="cpu",
        loaded_final=final,
        dpo_state=dpo_state,
        units=units,
    )
    assert result["result"]["intervention_status"] == "ok"
    assert result["result"]["applied"] == [name]
    assert result["result"]["requested"] == [name]
    rows = pd.read_parquet(tmp_path / "w1b" / "rows.parquet")
    assert set(rows["arm"]) >= {"final_clean", "reverted_to_dpo"}
    assert not rows[rows.arm == "reverted_to_dpo"]["log_odds"].isna().any()
    plan = json.loads((tmp_path / "w1b" / "revert_plan.json").read_text())
    assert plan["requested"] == plan["applied"] == [name]
    summary = json.loads((tmp_path / "w1b" / "summary.json").read_text())
    assert summary["n_forwards"] >= 2
    assert summary["timing"]["forwards_basis"] == "counted_graded_continuations"
    import torch

    after = dict(final.model.named_parameters())[name].detach()
    assert torch.allclose(after, before * 0.0)
    assert not torch.allclose(after, before)


def test_w1b_missing_dpo_tensor_fails(tmp_path: Path):
    units = _units(tmp_path)
    final = olmo3_tiny(n_layers=2, d_model=32, n_heads=4, seed=1)
    name, _ = next(iter(final.model.named_parameters()))
    with pytest.raises(w1b.W1bInterventionError, match="missing"):
        w1b.run_w1b(
            {"n_items": 1, "flagged": [name]},
            tmp_path / "w1b_miss",
            device="cpu",
            loaded_final=final,
            dpo_state={},  # empty → fail closed
            units=units,
        )


def test_w1b_no_flags_distinguished(tmp_path: Path):
    units = _units(tmp_path)
    final = olmo3_tiny(n_layers=2, d_model=32, n_heads=4, seed=2)
    result = w1b.run_w1b(
        {"n_items": 1, "flagged": []},
        tmp_path / "w1b_none",
        device="cpu",
        loaded_final=final,
        dpo_state={},
        units=units,
    )
    assert result["result"]["intervention_status"] == "no_flags"
    rows = pd.read_parquet(tmp_path / "w1b_none" / "rows.parquet")
    assert (rows["arm"] == "final_clean").all()
    plan = json.loads((tmp_path / "w1b_none" / "revert_plan.json").read_text())
    assert plan["intervention_status"] == "no_flags"


def test_w1b_requires_finished_w1(tmp_path: Path):
    stale = tmp_path / "stale_flags.json"
    stale.write_text(json.dumps({"flagged_matrices": ["a.weight"]}), encoding="utf-8")
    with pytest.raises(w1b.W1bInterventionError, match="stale|finished W1|SHA256SUMS"):
        w1b.run_w1b({}, tmp_path / "w1b_stale", flagged_path=stale, device="cpu")


def test_w1b_uses_w1_out_flags(tmp_path: Path):
    units = _units(tmp_path)
    final = olmo3_tiny(n_layers=2, d_model=32, n_heads=4, seed=3)
    name, param = next(iter(final.model.named_parameters()))
    w1_out = tmp_path / "w1_ok"
    w1_out.mkdir()
    c.write_rows_parquet(w1_out, [{"matrix": "x", "delta_norm": 1.0}])
    c.write_json(w1_out / "flagged.json", {"flagged_matrices": [name]})
    c.write_json(w1_out / "summary.json", {"primary_contrast": c.PRIMARY_CONTRASTS["W1"], "n_flagged": 1})
    c.write_sums(w1_out)
    result = w1b.run_w1b(
        {"n_items": 1},
        tmp_path / "w1b_from_w1",
        device="cpu",
        w1_out=w1_out,
        loaded_final=final,
        dpo_state={name: param.detach().clone() * 0.5},
        units=units,
    )
    assert result["result"]["intervention_status"] == "ok"
    assert result["result"]["applied"] == [name]


def test_w1b_refuses_silent_first_n_slice():
    with pytest.raises(w1b.W1bInterventionError, match="eval_cohort"):
        w1b.select_w1b_eval_units({})


def test_w1b_primary_not_pooled_with_sensitivity(tmp_path: Path):
    units = _units(tmp_path, n_pairs=2)
    tagged = [
        {
            "unit": units[0],
            "item_id": units[0].item_id,
            "pair_id": units[0].pair_id,
            "pair_role": units[0].pair_role,
            "analysis_set": "primary",
            "cohort_role": "primary_rebroken_dead" if units[0].pair_role == "dead" else "primary_live",
        },
        {
            "unit": units[1],
            "item_id": units[1].item_id,
            "pair_id": units[1].pair_id,
            "pair_role": units[1].pair_role,
            "analysis_set": "sensitivity",
            "cohort_role": "sensitivity_dead" if units[1].pair_role == "dead" else "sensitivity_live",
        },
    ]
    final = olmo3_tiny(n_layers=2, d_model=32, n_heads=4, seed=4)
    name, param = next(iter(final.model.named_parameters()))
    result = w1b.run_w1b(
        {"flagged": [name]},
        tmp_path / "w1b_cohort",
        device="cpu",
        loaded_final=final,
        dpo_state={name: param.detach().clone() * 0.0},
        units=tagged,
    )
    summary = json.loads((tmp_path / "w1b_cohort" / "summary.json").read_text())
    assert summary["sensitivity_pooled_into_primary"] is False
    assert summary["teacher_forced_vs_generated"]["prefer_v"] == "teacher_forced"
    rows = pd.read_parquet(tmp_path / "w1b_cohort" / "rows.parquet")
    assert set(rows["analysis_set"]) == {"primary", "sensitivity"}
    plan = w1b.plan_head_slice_reversion([name], [(0, 0)], n_heads=4, n_kv_heads=4)
    assert plan["mode"] == "head_slice_followup_not_applied"
    assert result["result"]["intervention_status"] == "ok"


def test_w1b_cli_dry_run(tmp_path: Path):
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "w1b", "--dry-run", "--out", str(tmp_path)])
    assert res.exit_code == 0, res.output
