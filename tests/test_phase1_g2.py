"""G2 unit + tiny-model non-stub e2e tests (CPU only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from rc.cli import app
from rc.exp import exec_status as mech
from rc.exp import exec_status_repr as repr_mod
from rc.exp.phase1 import g2
from rc.exp.phase1.tiny import qwen3_tiny, write_pair_store


def test_directions_and_transfer_contrast():
    rng = np.random.default_rng(0)
    live = rng.normal(size=(10, 4))
    live[:, 0] += 3
    dead = rng.normal(size=(10, 4))
    status = g2.fit_status_direction(live, dead)
    assert abs(float(np.linalg.norm(status)) - 1.0) < 1e-6
    rnd = g2.norm_matched_random(status, seed=2)
    assert abs(float(np.linalg.norm(rnd)) - 1.0) < 1e-6
    assert g2.transfer_vs_random(0.2, 0.05) == pytest.approx(0.15)


def test_plan_includes_alpha0():
    plan = g2.dry_run()
    assert 0.0 in plan["alphas"]
    steer = next(c for c in plan["cells"] if c["step"] == "steer_notes")
    assert steer["detail"]["includes_alpha0_sanity"] is True
    assert plan["estimate"]["forwards"] > 0


def test_smoke_and_cli(tmp_path: Path):
    smoke = g2.run_cpu_smoke(tmp_path / "g2")
    assert smoke["sanity_ok"]
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "g2", "--dry-run", "--out", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output


def test_g2_tiny_qwen3_e2e_nonstub(tmp_path: Path):
    """Real G2 steering path on tiny Qwen3 → non-empty rows with expected columns."""
    store = tmp_path / "pairs"
    write_pair_store(store, n_pairs=4, tiers=("T2", "T3", "T0"))
    units = repr_mod.units_from_records(mech.load_exec_records(store), set_name="v3", tiers=("T0", "T2", "T3"))
    loaded = qwen3_tiny(n_layers=4, d_model=32, n_heads=4, n_kv=2, seed=2)
    result = g2.run_g2(
        {"device": "cpu", "seed": 0, "max_eval": 8, "alphas": [0.0, 1.0]},
        tmp_path / "g2_e2e",
        device="cpu",
        loaded=loaded,
        units=units,
    )
    assert "result" in result
    rows = pd.read_parquet(tmp_path / "g2_e2e" / "rows.parquet")
    assert len(rows) > 0
    for col in ("item_id", "arm", "layer", "alpha", "metric", "clean", "steered"):
        assert col in rows.columns
    assert 0.0 in set(float(a) for a in rows["alpha"].tolist())
    assert (tmp_path / "g2_e2e" / "SHA256SUMS").is_file()
