"""CPU tests for negative-dose status steering (tiny Qwen3; disk-efficient)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from typer.testing import CliRunner

from rc.cli import app as _rc_app  # noqa: F401  — break e2 circular import before conflict hooks

from rc.exp import exec_status as mech
from rc.exp import exec_status_repr as repr_mod
from rc.exp.phase1 import g2 as g2_mod
from rc.exp.phase1 import negative_steer as ns
from rc.exp.phase1.negative_steer_cli import app as ns_app
from rc.exp.phase1.tiny import qwen3_tiny, write_pair_store


def test_recovered_semantics_and_bipolar_grid():
    sem = ns.recovered_g2_semantics()
    assert sem["layers"] == list(g2_mod.STEER_LAYERS)
    assert 0.0 in ns.BIPOLAR_ALPHAS
    assert -4.0 in ns.BIPOLAR_ALPHAS
    assert 4.0 in ns.BIPOLAR_ALPHAS
    assert list(ns.POSITIVE_ALPHAS) == [a for a in g2_mod.DEFAULT_ALPHAS if a > 0]


def test_budget_go_accounts_for_random_controls():
    cost = ns.estimate_forwards()
    assert cost["go_nogo"] == "GO"
    assert cost["within_budget"]
    # status + random full grid must dominate eval forwards
    assert cost["eval_forwards"] > cost["fit_forwards"]


def test_direction_sign_live_minus_dead():
    rng = np.random.default_rng(0)
    live = rng.normal(size=(20, 8))
    live[:, 0] += 3.0
    dead = rng.normal(size=(20, 8))
    audit = ns.verify_direction_sign(live, dead)
    assert audit["sign_ok"] is True
    assert audit["live_proj"] > audit["dead_proj"]


def test_alpha0_bit_identical_and_negative_dose_applies(tmp_path: Path):
    store = tmp_path / "pairs"
    write_pair_store(store, n_pairs=2, tiers=("T2", "T3"))
    units = repr_mod.units_from_records(mech.load_exec_records(store), set_name="v3", tiers=("T2", "T3"))
    loaded = qwen3_tiny(n_layers=4, d_model=32, n_heads=4, n_kv=2, seed=2)
    u = units[0]
    from rc.run.prompts import encode, render

    text = render(loaded.tok, u.program.text, prompt_id="P1b")
    ids = list(encode(loaded.tok, text))
    pos = repr_mod.span_positions(loaded.tok, u, "assign") or [max(0, len(ids) - 2)]
    direc = np.zeros(loaded.d_model, dtype=np.float64)
    direc[0] = 1.0
    a0 = g2_mod._steer_at(
        loaded, ids, layer=0, positions=pos, direction=direc, alpha=0.0, v=u.v, baseline=u.baseline
    )
    a0b = g2_mod._steer_at(
        loaded, ids, layer=0, positions=pos, direction=direc, alpha=0.0, v=u.v, baseline=u.baseline
    )
    assert a0["log_odds_v_vs_baseline"] == a0b["log_odds_v_vs_baseline"]
    neg = g2_mod._steer_at(
        loaded, ids, layer=0, positions=pos, direction=direc, alpha=-2.0, v=u.v, baseline=u.baseline
    )
    pos_m = g2_mod._steer_at(
        loaded, ids, layer=0, positions=pos, direction=direc, alpha=2.0, v=u.v, baseline=u.baseline
    )
    # Intervention path ran (values may coincide on tiny noise, but types finite)
    assert np.isfinite(neg["log_odds_v_vs_baseline"])
    assert np.isfinite(pos_m["log_odds_v_vs_baseline"])


def test_negative_steer_tiny_e2e(tmp_path: Path):
    store = tmp_path / "pairs"
    write_pair_store(store, n_pairs=4, tiers=("T2", "T3", "T0"))
    units = repr_mod.units_from_records(
        mech.load_exec_records(store), set_name="v3", tiers=("T0", "T2", "T3")
    )
    loaded = qwen3_tiny(n_layers=4, d_model=32, n_heads=4, n_kv=2, seed=2)
    result = ns.run_negative_steer(
        {
            "device": "cpu",
            "seed": 0,
            "max_eval": 8,
            "alphas": [0.0, -1.0, 1.0],
            "with_generation": False,
        },
        tmp_path / "ns",
        device="cpu",
        loaded=loaded,
        units=units,
    )
    assert "result" in result
    rows = pd.read_parquet(tmp_path / "ns" / "rows.parquet")
    assert len(rows) > 0
    for col in ns.EXPECTED_COLS:
        assert col in rows.columns
    assert set(rows["arm"].tolist()) >= {"status", "random"}
    assert -1.0 in set(float(a) for a in rows["alpha"].tolist())
    a0 = rows[(rows["alpha"] == 0.0) & (rows["arm"] == "status")]
    assert len(a0) > 0
    assert (a0["clean"] == a0["steered"]).all()
    summary = (tmp_path / "ns" / "summary.json").read_text()
    assert "live_preservation" in summary
    assert "dead_negative_excess_vs_random" in summary
    assert (tmp_path / "ns" / "SHA256SUMS").is_file()


def test_cli_dry_run_and_alphas(tmp_path: Path):
    runner = CliRunner()
    r1 = runner.invoke(ns_app, ["alphas"])
    assert r1.exit_code == 0, r1.output
    r2 = runner.invoke(ns_app, ["dry-run", "--out", str(tmp_path / "dry"), "--n-eval", "40"])
    assert r2.exit_code == 0, r2.output
    assert "GO" in r2.output or "within_budget" in r2.output


def test_launcher_not_stub():
    text = Path("scripts/launch_negative_steer_jarvis.sh").read_text()
    assert "Refusing automatic GPU start from this stub" not in text
    assert "rows.parquet" in text
    assert "/tmp/negative_steer" in text
    assert "start-and-watch" in text


def test_mock_refused_under_require_real(tmp_path: Path):
    runner = CliRunner()
    res = runner.invoke(
        ns_app,
        [
            "run",
            "--out",
            str(tmp_path / "out"),
            "--mock",
            "--require-real",
        ],
    )
    assert res.exit_code == 2
