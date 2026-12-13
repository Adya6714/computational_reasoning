"""W1 unit + streaming/state_dict e2e tests (CPU only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from rc.cli import app
from rc.exp.phase1 import w1


def test_changed_fraction_and_cosine():
    delta = np.array([0.0, 0.0, 1.0, -1.0])
    assert w1.changed_fraction(delta, tolerance=0.5) == 0.5
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    assert w1.cosine_delta(a, b) == pytest.approx(1.0)
    assert w1.cosine_delta(a, -a) == pytest.approx(-1.0)


def test_per_head_and_overlap():
    delta = np.zeros((8, 4))
    delta[0:2] = 1.0
    norms = w1.per_head_delta_norms(delta, n_heads=4)
    assert len(norms) == 4
    assert norms[0] > norms[2]
    overlap = w1.fetch_head_overlap(
        {(0, 0): 10.0, (0, 1): 1.0, (1, 0): 0.1},
        [(0, 0), (9, 9)],
        top_frac=0.5,
    )
    assert overlap["overlap"] == 0.5
    assert "L0H0" in overlap["intersection"]


def test_smoke_and_cli(tmp_path: Path):
    smoke = w1.run_cpu_smoke(tmp_path / "w1")
    assert "cosine_dpo_rlvr" in smoke or "overlap" in smoke
    assert smoke["n_rows"] > 0
    assert (tmp_path / "w1" / "rows.parquet").is_file()
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "w1", "--dry-run", "--out", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output
    assert w1.estimate().hours_a100 == 0.0


def test_w1_state_dict_e2e_nonstub(tmp_path: Path):
    """Real W1 compute on in-memory state dicts (same path as streaming safetensors)."""
    rng = np.random.default_rng(0)
    base = {
        "model.layers.0.self_attn.o_proj.weight": rng.normal(size=(32, 32)),
        "model.layers.0.mlp.up_proj.weight": rng.normal(size=(64, 32)),
        "model.layers.1.self_attn.o_proj.weight": rng.normal(size=(32, 32)),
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
        {"tolerance": 1e-4, "n_heads": 4},
        tmp_path / "w1_e2e",
        state_dicts=state_dicts,
    )
    assert "result" in result
    rows = pd.read_parquet(tmp_path / "w1_e2e" / "rows.parquet")
    assert len(rows) > 0
    assert "matrix" in rows.columns
    assert "delta_norm" in rows.columns
    assert (tmp_path / "w1_e2e" / "SHA256SUMS").is_file()
