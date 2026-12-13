"""W1 sparse baseline + W1b revert tests (CPU)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from rc.cli import app
from rc.exp import exec_status as mech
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
    flag2 = w1.flag_matrix(
        "model.layers.23.self_attn.q_proj.weight",
        fetch_heads=[(23, 5)],
    )
    assert flag2["flagged"] and "fetch_head_qkvo" in flag2["reasons"]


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
    assert any("q_proj" in m for m in flagged)
    assert (tmp_path / "w1" / "flagged.json").is_file()
    rows = pd.read_parquet(tmp_path / "w1" / "rows.parquet")
    assert "sparse_null_mean" in rows.columns or any(
        "cosine_dpo_vs_rlvr" == str(t) for t in rows.get("transition", [])
    )


def test_revert_state_dict():
    final = {"a": np.array([1.0, 2.0]), "b": np.array([3.0])}
    dpo = {"a": np.array([9.0, 9.0]), "b": np.array([0.0])}
    out = w1b.revert_state_dict_to_dpo(final, dpo, ["a"])
    assert np.allclose(out["a"], [9.0, 9.0])
    assert np.allclose(out["b"], [3.0])


def test_w1b_tiny_e2e(tmp_path: Path):
    store = tmp_path / "pairs"
    write_pair_store(store, n_pairs=1, tiers=("T2",))
    units = __import__("rc.exp.exec_status_repr", fromlist=["units_from_records"]).units_from_records(
        mech.load_exec_records(store), set_name="v3"
    )
    final = olmo3_tiny(n_layers=2, d_model=32, n_heads=4, seed=0)
    # grab a real parameter name for revert
    name, param = next(iter(final.model.named_parameters()))
    dpo_state = {name: param.detach().clone() * 0.0}
    result = w1b.run_w1b(
        {"n_items": 1, "flagged": [name]},
        tmp_path / "w1b",
        device="cpu",
        loaded_final=final,
        dpo_state=dpo_state,
        units=units,
    )
    rows = pd.read_parquet(tmp_path / "w1b" / "rows.parquet")
    assert len(rows) > 0
    assert "dead_follow" in rows.columns
    assert "note_follow" in rows.columns
    assert (tmp_path / "w1b" / "SHA256SUMS").is_file()
    assert result["result"]["applied"] == [name]


def test_w1b_cli(tmp_path: Path):
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "w1b", "--dry-run", "--out", str(tmp_path)])
    assert res.exit_code == 0, res.output
