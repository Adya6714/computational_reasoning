"""AG unit + tiny-model non-stub e2e tests (CPU only)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from rc.cli import app
from rc.exp.phase1 import ag
from rc.exp.phase1 import common as c
from rc.exp.phase1.tiny import TinyAgModel, qwen3_tiny


def test_feasibility_and_plan():
    feas = ag.feasibility_report()
    assert feas["download_gb"] == 57.0
    assert feas["min_gpu_gb_practical"] == 80
    assert feas["min_gpu_gb_with_lazy"] == 40
    assert feas["circuit_tracer_pin"] == c.CIRCUIT_TRACER_PIN
    assert feas["does_not_start_campaign"] is True
    assert "--feasibility-run" in feas["feasibility_command"]
    assert "40-graph" in feas["feasibility_command"]
    plan = ag.dry_run(n_graphs=40)
    assert plan["n_cells"] == 7  # 6 buckets + intervene
    assert plan["estimate"]["forwards"] > 0
    assert "primary_contrast" in plan


def test_ag_cli_feasibility_prints_only(tmp_path: Path):
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "ag", "--feasibility", "--out", str(tmp_path / "ag")])
    assert res.exit_code == 0, res.output
    assert "--feasibility-run" in res.output
    assert not (tmp_path / "ag" / "rows.parquet").exists()


def test_build_ag_input_manifest_family_disjoint():
    recs = []
    follow = {}
    for i in range(80):
        pid = f"p{i}"
        fam = f"fam{i}"
        follow[pid] = 1 if i % 4 else 0
        for role in ("dead", "live"):
            recs.append(
                {
                    "pair_id": pid,
                    "pair_role": role,
                    "v": 7,
                    "baseline": 1,
                    "item": {
                        "item_id": f"{pid}_{role}",
                        "family_id": fam,
                        "program": {"text": f"x={i}\nprint(x)\n"},
                    },
                }
            )
    man = ag.build_ag_input_manifest(recs, dpo_follow=follow, n_graphs=12, n_held_out=20)
    assert man["n_graphs"] == 12
    assert man["n_held_out"] == 20
    assert man["family_overlap"] == []
    assert man["synthetic"] is False
    disc = {p["family_id"] for p in man["prompts"]}
    held = {h["family_id"] for h in man["held_out"]}
    assert not (disc & held)
    assert all(h.get("dpo_follow") is not None for h in man["held_out"])


def test_ag_feasibility_only_skips_held_out(tmp_path: Path):
    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=2)
    model = TinyAgModel(loaded)
    prompts = [
        ag.AgPrompt("p0", "short_dead", "x = 1\nprint(x)\n", "famA", {}),
        ag.AgPrompt("p1", "short_live", "x = 2\nprint(x)\n", "famB", {}),
    ]
    result = ag.run_ag_compute(
        {"n_graphs": 2, "feasibility_only": True, "device": "cpu"},
        tmp_path / "ag_feas",
        model=model,
        prompts=prompts,
        held_out=None,
    )
    assert result["feasibility_only"] is True
    assert result["n_graphs"] == 2
    assert json.loads((tmp_path / "ag_feas" / "feasibility_only.json").read_text())["held_out_skipped"] is True


def test_feature_ranking_and_smoke(tmp_path: Path):
    tops = ag.top_features_at_loci(
        {
            "nodes": [
                {"feature_id": "L18F1", "locus": "assign", "activation": 3.0, "layer": 18, "feature_idx": 1},
                {"feature_id": "L18F2", "locus": "assign", "activation": 1.0, "layer": 18, "feature_idx": 2},
            ]
        }
    )
    assert tops["assign"][0]["feature_id"] == "L18F1"
    cands = ag.candidate_features_separating(
        [{"feature_id": "L18F1", "activation": 2.0}],
        [{"feature_id": "L18F1", "activation": 0.1}],
    )
    assert cands[0] == "L18F1"
    smoke = ag.run_cpu_smoke(tmp_path / "ag")
    assert smoke["sanity"]["ok"]
    assert (tmp_path / "ag" / "rows.parquet").is_file()
    assert (tmp_path / "ag" / "graphs" / "index.json").is_file()
    assert len(pd.read_parquet(tmp_path / "ag" / "rows.parquet")) > 0


def test_cli_dry_run_and_smoke(tmp_path: Path):
    runner = CliRunner()
    plan = runner.invoke(app, ["phase1", "ag", "--dry-run", "--out", str(tmp_path / "ag")])
    assert plan.exit_code == 0, plan.output
    smoke = runner.invoke(app, ["phase1", "smoke", "AG", "--out", str(tmp_path / "smoke")])
    assert smoke.exit_code == 0, smoke.output


def test_finish_step_rejects_empty(tmp_path: Path):
    out = tmp_path / "empty"
    out.mkdir()
    from rc.common.manifest import write_manifest

    man = write_manifest(out, {"stage": "AG"})
    with pytest.raises(RuntimeError, match="refused to finish|missing"):
        c.finish_step(out, man, experiment="AG")


def test_ag_tiny_qwen3_e2e_nonstub(tmp_path: Path):
    """Real AG compute path on tiny random Qwen3 (attribute + intervene → non-empty rows)."""
    loaded = qwen3_tiny(n_layers=3, d_model=32, n_heads=4, n_kv=2, seed=3)
    model = TinyAgModel(loaded)
    prompts = [
        ag.AgPrompt("short_live_0", "short_live", "x = 3\nprint(x)\n", "f0", {}),
        ag.AgPrompt("short_dead_0", "short_dead", "x = 1\nif False:\n    x = 7\nprint(x)\n", "f0", {}),
        ag.AgPrompt(
            "embedded_dead_ignored_0",
            "embedded_dead_ignored",
            "x = 1\nif False:\n    x = 7\nprint(x)\n",
            "f1",
            {},
        ),
        ag.AgPrompt(
            "embedded_dead_followed_0",
            "embedded_dead_followed",
            "x = 1\nif False:\n    x = 9\nprint(x)\n",
            "f1",
            {},
        ),
    ]
    held = [
        {"pair_id": "h0", "text": "x = 1\nif False:\n    x = 7\nprint(x)\n", "v": 7, "baseline": 1},
        {"pair_id": "h1", "text": "x = 2\nif False:\n    x = 5\nprint(x)\n", "v": 5, "baseline": 2},
    ]
    result = ag.run_ag(
        {"n_graphs": 4, "n_held_out": 2, "n_features": 2, "device": "cpu"},
        tmp_path / "ag_e2e",
        device="cpu",
        model=model,
        prompts=prompts,
        held_out=held,
    )
    assert "result" in result
    rows = pd.read_parquet(tmp_path / "ag_e2e" / "rows.parquet")
    assert len(rows) > 0
    for col in ("pair_id", "arm", "feature_id", "clean", "intervened", "delta"):
        assert col in rows.columns
    assert (tmp_path / "ag_e2e" / "graphs" / "index.json").is_file()
    assert (tmp_path / "ag_e2e" / "SHA256SUMS").is_file()
    # at least one ablate/clamp arm
    assert set(rows["arm"]) & {"ablate", "clamp", "noop"}


def test_ag_refuses_missing_held_out(tmp_path: Path):
    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=1)
    model = TinyAgModel(loaded)
    prompts = [ag.AgPrompt("p0", "short_dead", "x = 1\nprint(x)\n", "famA", {})]
    with pytest.raises(RuntimeError, match="held_out"):
        ag.run_ag_compute(
            {"n_graphs": 1, "n_held_out": 1, "n_features": 1, "device": "cpu"},
            tmp_path / "ag_no_held",
            model=model,
            prompts=prompts,
            held_out=None,
        )


def test_require_circuit_tracer_loud():
    # When not installed, require_circuit_tracer raises with pin + transcoder hint.
    try:
        import circuit_tracer  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="circuit-tracer"):
            ag.require_circuit_tracer()
