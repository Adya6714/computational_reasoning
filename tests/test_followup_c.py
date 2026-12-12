"""Follow-up C: D3 probes, S1 directions, D5/D6 helpers, estimates. CPU only."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rc.cli import app
from rc.exp import exec_status_repr as repr
from rc.gen.schema import Program

ROOT = Path(__file__).resolve().parents[1]


def test_difference_of_means_and_probe_direction_unit_norm():
    live = np.array([[2.0, 0.0], [4.0, 0.0]])
    dead = np.array([[0.0, 0.0], [0.0, 0.0]])
    dom = repr.difference_of_means(live, dead)
    assert dom.shape == (2,)
    assert abs(float(np.linalg.norm(dom)) - 1.0) < 1e-6
    w = repr.probe_weight_direction(np.array([3.0, 4.0]))
    assert abs(float(np.linalg.norm(w)) - 1.0) < 1e-6


def test_transfer_probe_beats_chance_and_reports_selectivity():
    rng = np.random.default_rng(0)
    n, d = 40, 6
    x_train = rng.normal(size=(n, d))
    y_train = np.asarray([1] * (n // 2) + [0] * (n // 2))
    x_train[: n // 2, 0] += 3.0
    fam = [f"f{i // 2}" for i in range(n)]
    x_test = rng.normal(size=(n, d))
    y_test = y_train.copy()
    x_test[: n // 2, 0] += 3.0
    fitted = repr.fit_transfer_probe(x_train, y_train, fam, x_test, y_test, seed=1)
    assert fitted["accuracy"] is not None and fitted["accuracy"] > 0.8
    assert fitted["shuffled_accuracy"] is not None
    assert fitted["control_accuracy"] is not None
    assert "selectivity_hl" in fitted


def test_match_short_v3_and_dead_follow_split():
    prog = Program(
        text="x = 1\nif False: x = 7\nprint(x)\n",
        lines={"condition": 2, "assign": 2, "read": 3},
        query_expr="x",
        answer=1,
    )
    short = [
        repr.ExecUnit("s0", "a", "p0", "dead", "short", "T0", prog, 7, 1, 1),
        repr.ExecUnit("s1", "b", "p1", "dead", "short", "T1", prog, 5, 1, 1),
        repr.ExecUnit("s2", "c", "p2", "live", "short", "T0", prog, 7, 1, 7),
    ]
    v3 = [
        repr.ExecUnit("v0", "a", "q0", "dead", "v3", "T0", prog, 7, 1, 1, gen_value=7),
        repr.ExecUnit("v1", "b", "q1", "dead", "v3", "T1", prog, 5, 1, 1, gen_value=1),
        repr.ExecUnit("v2", "d", "q2", "dead", "v3", "T2", prog, 9, 1, 1, gen_value=9),
    ]
    pairs = repr.match_short_v3_dead(short, v3)
    assert {(d.item_id, r.item_id) for d, r in pairs} == {("s0", "v0"), ("s1", "v1")}
    acts = np.array([[-1.0], [1.0], [-2.0]])
    split = repr.dead_follow_split_accuracy(np.array([1.0]), 0.0, acts, v3)
    assert split["n_follow"] == 2  # gen==v
    assert split["n_ignore"] == 1
    assert split["acc_follow"] == pytest.approx(1.0)  # pred not-executed (logit<0) on follow? 
    # pred = (acts @ w > 0); label for accuracy is 0 (not executed).
    # follow items v0 acts=-1 → pred 0 → hit; v2 acts=-2 → hit; ignore v1 acts=1 → pred 1 → miss
    # Wait: n_follow is gen==v: v0 and v2. v1 gen=1 != 5 so ignore.
    assert split["acc_ignore"] == pytest.approx(0.0)


def test_cpu_smoke_and_cli(tmp_path: Path):
    result = repr.run_cpu_smoke(tmp_path / "smoke")
    assert result["n_probe_rows"] > 0
    assert result["best_short_to_v3"] >= 0.5
    assert result["n_matched"] == 2
    assert result["estimate_hours"] > 0
    assert result["disk_gb"] > 0
    assert (tmp_path / "smoke" / "smoke.json").is_file()
    smoke = CliRunner().invoke(app, ["exec-status", "repr-smoke", "--out", str(tmp_path / "cli_smoke")])
    assert smoke.exit_code == 0, smoke.output
    plan = CliRunner().invoke(app, ["exec-status", "repr-plan", "--n-short-pairs", "40", "--n-v3-pairs", "40"])
    assert plan.exit_code == 0, plan.output
    assert "D3 cache" in plan.output
    assert "activation disk" in plan.output
    assert "18% GST" in plan.output
    help_res = CliRunner().invoke(app, ["exec-status", "--help"])
    for name in ("d3-cache", "d3-probe", "s1-steer", "d5-fetch-veto", "d6-transplant", "repr-plan"):
        assert name in help_res.output


def test_repr_estimates_scale_with_pairs():
    small = repr.repr_estimates(n_short_pairs=10, n_v3_pairs=10, n_layers=8, n_steer_layers=1, n_alphas=2)
    large = repr.repr_estimates(n_short_pairs=100, n_v3_pairs=100, n_layers=8, n_steer_layers=1, n_alphas=2)
    assert large.forwards > small.forwards
    assert large.hours > small.hours
    assert large.rupees_with_gst == pytest.approx(large.rupees_before_gst * 1.18)


def test_campaign_configs_exist():
    for name in (
        "exec_status_repr_qwen3_4b.yaml",
        "exec_status_repr_olmo_dpo.yaml",
        "exec_status_repr_olmo_rlvr.yaml",
    ):
        path = ROOT / "configs" / "campaigns" / name
        assert path.is_file()
        text = path.read_text(encoding="utf-8")
        assert "rupees_per_hour: 84" in text
        assert "gst: 0.18" in text
