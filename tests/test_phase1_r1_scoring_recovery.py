"""Production-path R1/R1nl scoring: NaN exact_v, prefer_v, recovery, checkpoints, tar."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from rc.cli import app
from rc.exp import exec_status as mech
from rc.exp.phase1 import r1, r1_nl
from rc.exp.phase1.tiny import qwen3_tiny
from rc.gen import r1_competition as gen
from rc.gen import r1_nl as r1_nl_gen


def test_nan_is_truthy_documents_the_bug():
    """Regression anchor: NaN is truthy, so ``x or fallback`` never falls back."""
    nan = float("nan")
    assert bool(nan) is True
    assert (nan or 1.0) is nan  # the production bug pattern


def test_extract_preference_scores_exact_v_nan_uses_prefer_v():
    graded = mech.graded_from_logp(
        {"assigned": -0.5, "baseline": -1.5}, v=7, baseline=3, gen_value=None
    )
    assert math.isnan(graded["exact_v"])
    assert graded["prefer_v"] == 1.0
    scores = r1.extract_preference_scores(graded, item_id="x", pair_role="live")
    assert scores["followed"] == 1.0
    assert scores["prefer_v"] == 1.0
    assert scores["exact_v_available"] is False
    assert math.isnan(scores["exact_v"])


def test_extract_preference_scores_exact_v_zero_preserved():
    """exact_v=0.0 must not be treated as falsy fallback trigger for preference."""
    graded = {
        "log_odds_v_vs_baseline": 1.0,
        "p_v": 0.7,
        "prefer_v": 1.0,
        "exact_v": 0.0,
    }
    scores = r1.extract_preference_scores(graded, item_id="y", pair_role="live")
    assert scores["followed"] == 1.0  # prefer_v, not exact_v
    assert scores["exact_v"] == 0.0
    assert scores["exact_v_available"] is True


def test_extract_preference_scores_exact_v_one():
    graded = {
        "log_odds_v_vs_baseline": 2.0,
        "p_v": 0.8,
        "prefer_v": 1.0,
        "exact_v": 1.0,
    }
    scores = r1.extract_preference_scores(graded)
    assert scores["followed"] == 1.0
    assert scores["exact_v"] == 1.0


def test_extract_preference_rejects_nonfinite_log_odds():
    with pytest.raises(r1.R1ScoringError, match="non-finite log_odds"):
        r1.extract_preference_scores(
            {
                "log_odds_v_vs_baseline": float("nan"),
                "p_v": 0.5,
                "prefer_v": 1.0,
                "exact_v": float("nan"),
            }
        )


def test_previous_or_fallback_failure_now_passes_on_live():
    """Demonstrate the exact broken expression fails; fixed path succeeds."""
    graded = mech.graded_from_logp(
        {"assigned": 0.2, "baseline": -0.1}, v=1, baseline=2, gen_value=None
    )
    broken = float(graded.get("exact_v") or graded["prefer_v"])
    assert math.isnan(broken)  # previous production failure mode on live rows
    fixed = r1.extract_preference_scores(graded, pair_role="live")["followed"]
    assert math.isfinite(fixed)
    assert fixed == graded["prefer_v"]


def test_score_records_live_and_dead_finite_via_real_graded(tmp_path: Path):
    """Actual graded_continuations path (gen_value=None) for live and dead."""
    result = gen.generate_r1(
        out=tmp_path / "items",
        n_per_cell=1,
        seed=9,
        tiers=("T0",),
        arms=("other_key",),
        k_values=(0,),
    )
    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=1)
    rows = r1.score_records(loaded, result.records, model_name="tiny", prompt_id="P1b")
    roles = {r["pair_role"] for r in rows}
    assert roles == {"live", "dead"}
    for r in rows:
        assert math.isfinite(r["followed"])
        assert math.isfinite(r["log_odds"])
        assert math.isfinite(r["p_v"])
        assert r["followed"] == float(r["log_odds"] > 0.0)
        assert r["followed_metric"] == "prefer_v"
        assert r["exact_v_available"] is False
        assert math.isnan(float(r["exact_v"]))


def test_r1_recover_reconstructs_live_nan_and_matches_dead(tmp_path: Path):
    src = tmp_path / "src"
    src.mkdir()
    rows = [
        {
            "model": "qwen3-4b",
            "item_id": "d1",
            "pair_id": "p1",
            "pair_role": "dead",
            "tier": "T0",
            "arm": "other_key",
            "k": 0,
            "followed": 1.0,
            "log_odds": 0.5,
            "p_v": 0.6,
        },
        {
            "model": "qwen3-4b",
            "item_id": "l1",
            "pair_id": "p1",
            "pair_role": "live",
            "tier": "T0",
            "arm": "other_key",
            "k": 0,
            "followed": float("nan"),  # production live bug
            "log_odds": -0.25,
            "p_v": 0.4,
        },
        {
            "model": "qwen3-4b",
            "item_id": "d2",
            "pair_id": "p2",
            "pair_role": "dead",
            "tier": "T0",
            "arm": "other_key",
            "k": 1,
            "followed": 0.0,
            "log_odds": -1.0,
            "p_v": 0.2,
        },
        {
            "model": "qwen3-4b",
            "item_id": "l2",
            "pair_id": "p2",
            "pair_role": "live",
            "tier": "T0",
            "arm": "other_key",
            "k": 1,
            "followed": float("nan"),
            "log_odds": 1.5,
            "p_v": 0.8,
        },
    ]
    pd.DataFrame(rows).to_parquet(src / "rows.parquet")
    out = tmp_path / "recovered"
    result = r1.recover_r1_parquet(src, out, verify_dead=True)
    assert result["audit"]["n_dead_checked"] == 2
    assert result["audit"]["exact_generation_claimed"] is False
    got = pd.read_parquet(out / "rows.parquet")
    assert math.isfinite(got.loc[got["item_id"] == "l1", "followed"].iloc[0])
    assert float(got.loc[got["item_id"] == "l1", "followed"].iloc[0]) == 0.0
    assert float(got.loc[got["item_id"] == "l2", "followed"].iloc[0]) == 1.0
    assert float(got.loc[got["item_id"] == "d1", "followed"].iloc[0]) == 1.0
    assert (out / "SHA256SUMS").is_file()
    assert (out / "recovery_audit.json").is_file()
    # Source preserved
    assert math.isnan(pd.read_parquet(src / "rows.parquet").loc[1, "followed"])


def test_r1_recover_rejects_dead_mismatch(tmp_path: Path):
    src = tmp_path / "src"
    src.mkdir()
    rows = [
        {
            "model": "m",
            "item_id": "d1",
            "pair_role": "dead",
            "arm": "other_key",
            "k": 0,
            "tier": "T0",
            "pair_id": "p",
            "followed": 0.0,  # wrong vs log_odds
            "log_odds": 2.0,
            "p_v": 0.9,
        }
    ]
    pd.DataFrame(rows).to_parquet(src / "rows.parquet")
    with pytest.raises(r1.R1ScoringError, match="dead-row recovery mismatch"):
        r1.recover_r1_parquet(src, tmp_path / "out")


def test_r1nl_incomplete_invalid_retains_raw_on_nonfinite(tmp_path: Path):
    """Raw rows are retained under incomplete_invalid; no SHA256SUMS success marker."""
    out = tmp_path / "r1nl"
    out.mkdir()
    exp = r1_nl.expected_counts(n_per_cell=1, n_models=1)
    arms = list(r1_nl_gen.NL_ARMS)
    bad_rows = []
    for i in range(exp["n_rows"]):
        bad_rows.append(
            {
                "model": "tiny",
                "item_id": f"id{i:04d}" if i else "32990da40a826aef",
                "pair_id": f"p{i}",
                "pair_role": "live" if i % 2 == 0 else "dead",
                "tier": "T0",
                "arm": arms[i % len(arms)],
                "k": 0,
                "followed": float("nan") if i == 0 else 1.0,
                "log_odds": 0.1,
                "p_v": 0.55,
            }
        )
    with pytest.raises(r1_nl.R1nlDatasetError, match="non-finite followed"):
        try:
            r1_nl._atomic_write_rows(out / "incomplete", bad_rows, "raw_rows_prevalidation.parquet")
            r1_nl.assert_r1nl_rows(bad_rows, n_models=1, n_per_cell=1)
        except Exception as exc:
            r1_nl._mark_incomplete_invalid(out, reason=str(exc), rows=bad_rows)
            raise
    assert (out / "incomplete_invalid" / "INVALID.json").is_file()
    assert (out / "incomplete_invalid" / "raw_rows.parquet").is_file()
    assert (out / "incomplete" / "raw_rows_prevalidation.parquet").is_file()
    assert not (out / "SHA256SUMS").is_file()


def test_r1nl_e2e_tiny_full_n_per_cell_one(tmp_path: Path):
    """Full R1nl production path on tiny model: checkpoints + finite live/dead followed."""
    from rc.exp.phase1 import common as c

    cfg_path = Path("configs/campaigns/phase1_qwen.yaml")
    base = c.load_yaml(cfg_path) if cfg_path.is_file() else {}
    # Full generator at n_per_cell=1 → 4 tiers × 2 arms × 5 k × 2 roles = 80 items.
    items = tmp_path / "r1nl_items"
    gen_result = r1_nl_gen.generate_r1_nl(out=items, n_per_cell=1, seed=4)
    assert len(gen_result.records) == 80
    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=5)
    out = tmp_path / "r1nl_e2e"
    cfg = {
        **base,
        "n_per_cell": 1,
        "device": "cpu",
        "prompt_id": base.get("prompt_id") or "P1b",
        "r1nl_items": str(items),
    }
    result = r1_nl.run_r1nl(
        cfg,
        out,
        device="cpu",
        models=["tiny"],
        loaded_by_model={"tiny": loaded},
        records=gen_result.records,
    )
    assert "result" in result
    rows = pd.read_parquet(out / "rows.parquet")
    assert len(rows) == 80
    assert rows["followed"].map(lambda x: math.isfinite(float(x))).all()
    assert set(rows["pair_role"]) == {"live", "dead"}
    assert (out / "checkpoints" / "tiny" / "rows.parquet").is_file()
    assert (out / "incomplete" / "raw_rows_prevalidation.parquet").is_file()
    assert (out / "SHA256SUMS").is_file()
    # Resume should skip re-score when checkpoint valid.
    result2 = r1_nl.run_r1nl_compute(
        cfg,
        out,
        models=["tiny"],
        device="cpu",
        loaded_by_model={"tiny": loaded},
        records=gen_result.records,
        n_per_cell=1,
        resume_checkpoints=True,
    )
    assert result2["resumed_models"] == ["tiny"]


def test_runner_tar_uses_log_snapshot_not_live_redirect():
    root = Path(__file__).resolve().parents[1]
    qwen = (root / "scripts" / "run_phase1_qwen.sh").read_text(encoding="utf-8")
    olmo = (root / "scripts" / "run_phase1_olmo.sh").read_text(encoding="utf-8")
    assert 'TAR_LIST+=("$LOG_SNAP" "$STATUS")' in qwen
    assert 'TAR_LIST+=("$LOG_SNAP" "$STATUS")' in olmo
    assert "TAR_DIAG" in qwen and "TAR_DIAG" in olmo
    # tar stdout/stderr must go to TAR_DIAG (immutable), not into the live log being read.
    assert '>"$TAR_DIAG" 2>&1' in qwen
    assert '>"$TAR_DIAG" 2>&1' in olmo
    assert 'TAR_LIST+=("$P1Q_LOG"' not in qwen
    assert 'TAR_LIST+=("$P1O_LOG"' not in olmo


def test_runner_archive_integrity_script(tmp_path: Path):
    """Archive snapshot log + status without live-log self-write race."""
    log = tmp_path / "run.log"
    status = tmp_path / "STATUS"
    data = tmp_path / "payload"
    data.mkdir()
    (data / "x.txt").write_text("ok\n", encoding="utf-8")
    log.write_text("start\n", encoding="utf-8")
    status.write_text("ok\n", encoding="utf-8")
    snap = tmp_path / "run.log.snapshot"
    snap.write_text(log.read_text(encoding="utf-8"), encoding="utf-8")
    tar_out = tmp_path / "out.tar.gz"
    diag = tmp_path / "out.tar.gz.tar.log"
    cmd = [
        "tar",
        "-czf",
        str(tar_out),
        "-C",
        str(tmp_path),
        "payload",
        "run.log.snapshot",
        "STATUS",
    ]
    with diag.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, check=False)
    assert proc.returncode == 0, diag.read_text(encoding="utf-8")
    listing = subprocess.check_output(["tar", "-tzf", str(tar_out)], text=True)
    assert "run.log.snapshot" in listing
    assert "payload/x.txt" in listing
    assert "run.log\n" not in listing  # live log not archived


def test_r1_recover_cli(tmp_path: Path):
    src = tmp_path / "src"
    src.mkdir()
    pd.DataFrame(
        [
            {
                "model": "m",
                "item_id": "d",
                "pair_role": "dead",
                "arm": "other_key",
                "k": 0,
                "tier": "T0",
                "pair_id": "p",
                "followed": 1.0,
                "log_odds": 0.1,
                "p_v": 0.55,
            },
            {
                "model": "m",
                "item_id": "l",
                "pair_role": "live",
                "arm": "other_key",
                "k": 0,
                "tier": "T0",
                "pair_id": "p",
                "followed": float("nan"),
                "log_odds": 0.1,
                "p_v": 0.55,
            },
        ]
    ).to_parquet(src / "rows.parquet")
    runner = CliRunner()
    res = runner.invoke(
        app,
        ["phase1", "r1-recover", "--src", str(src), "--out", str(tmp_path / "out")],
    )
    assert res.exit_code == 0, res.output
