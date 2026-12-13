"""W1 unit tests (CPU only)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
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
    assert "cosine_dpo_rlvr" in smoke
    assert smoke["overlap"]["n_fetch"] >= 1
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "w1", "--dry-run", "--out", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output
    assert w1.estimate().hours_a100 == 0.0
