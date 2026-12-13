"""G2 unit tests (CPU only)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rc.cli import app
from rc.exp.phase1 import g2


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


def test_smoke_and_cli(tmp_path: Path):
    smoke = g2.run_cpu_smoke(tmp_path / "g2")
    assert smoke["sanity_ok"]
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "g2", "--dry-run", "--out", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output
