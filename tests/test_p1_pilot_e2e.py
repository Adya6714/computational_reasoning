"""P1 pilot end-to-end CPU tests with architecture-faithful tiny Olmo (no downloads)."""

from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path

import pytest
import zstandard

from rc.exp.phase1 import p1_pilot as pilot
from rc.exp.phase1.p1_backend import (
    CHECKPOINT_SPEC,
    BackendError,
    RealOlmoBackend,
    assert_not_mock_backend,
    load_margins_csv,
    write_margins_csv,
)
from rc.exp.phase1.p1_preflight import run_preflight
from rc.exp.phase1.tiny import make_live_dead_pair, olmo3_tiny

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _write_mini_panel(root: Path, n_pairs: int = 2) -> Path:
    panel = root / "panel_a"
    pilot_dir = panel / "pilot"
    pilot_dir.mkdir(parents=True)
    rows = []
    for i in range(n_pairs):
        pair = make_live_dead_pair(
            pair_id=f"pilot-{i:04d}",
            tier="T0",
            v=5 + i,
            baseline=1 + (i % 3),
            family_id=f"fam{i}",
        )
        rows.append(pair["live"])
        rows.append(pair["dead"])
    raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
    (pilot_dir / "items.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(raw))
    with (pilot_dir / "roster.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", "family_id", "tier"])
        w.writeheader()
        for i in range(n_pairs):
            w.writerow({"pair_id": f"pilot-{i:04d}", "family_id": f"fam{i}", "tier": "T0"})
    return panel


def _patch_expected(monkeypatch: pytest.MonkeyPatch, n_pairs: int) -> None:
    monkeypatch.setattr(pilot, "EXPECTED_PAIRS", n_pairs)
    monkeypatch.setattr(pilot, "EXPECTED_ITEMS", n_pairs * 2)


def _tiny_loader_factory(models: dict[str, object]):
    def loader(model_name: str, *, device: str = "cpu", local_files_only: bool = True):
        del device, local_files_only
        # Map registry names → tiny weights (distinct seeds per stage).
        key = {
            "olmo3-7b-think-sft": "sft",
            "olmo3-7b-think-dpo": "dpo",
            "olmo3-7b-think": "final",
        }[model_name]
        return models[key]

    return loader


@pytest.fixture
def tiny_models():
    # Smallest architecture-faithful Olmo3; no HF download.
    return {
        "sft": olmo3_tiny(n_layers=1, d_model=32, n_heads=4, seed=1),
        "dpo": olmo3_tiny(n_layers=1, d_model=32, n_heads=4, seed=2),
        "final": olmo3_tiny(n_layers=1, d_model=32, n_heads=4, seed=3),
    }


def test_real_forward_generate_and_margin(tiny_models):
    from rc.run import generate, prompts
    from rc.run.score import score

    loaded = tiny_models["dpo"]
    # Give TinyTok a chat template so P1b rendering works.
    loaded.tok.chat_template = "USER\n"
    program = "x = 1\nx = 7\nprint(x)\n"
    text = prompts.render(loaded.tok, program, prompt_id="P1b")
    ids = prompts.encode(loaded.tok, text)
    assert ids
    gen = generate.generate(loaded, ids, {"assigned": 7, "baseline": 1}, max_new_tokens=8)
    assert isinstance(gen.text, str)
    # L1 donor_clean / graded_continuations definition: logP(assigned) − logP(baseline).
    logp = score(loaded, ids, {"assigned": 7, "baseline": 1})
    lo = float(logp["assigned"] - logp["baseline"])
    assert math.isfinite(lo)
    assert math.isfinite(float(logp["assigned"]))
    assert math.isfinite(float(logp["baseline"]))


def test_backend_sequential_one_resident(tiny_models, tmp_path, monkeypatch):
    panel = _write_mini_panel(tmp_path, n_pairs=2)
    _patch_expected(monkeypatch, 2)
    items = pilot.load_pilot_items(panel)
    for m in tiny_models.values():
        m.tok.chat_template = "TMPL\n"
    backend = RealOlmoBackend(
        device="cpu",
        local_files_only=True,
        loader=_tiny_loader_factory(tiny_models),
        chat_template_overrides={"dpo": "DPO_TMPL"},
        production=True,
    )
    # SFT then DPO: loader returns distinct objects; never require simultaneous residency.
    g1 = backend("SFT", items)
    assert len(g1) == 4
    g2 = backend("DPO", items)
    assert len(g2) == 4
    assert backend.last_margins
    assert len([m for m in backend.last_margins if m.pair_role == "dead"]) == 2
    path = tmp_path / "dpo_margins.csv"
    write_margins_csv(path, backend.last_margins)
    margins = load_margins_csv(path)
    assert len(margins) == 2
    assert (tmp_path / "dpo_margins_audit.csv").exists()


def test_three_stages_with_tiny_olmo(tiny_models, tmp_path, monkeypatch):
    panel = _write_mini_panel(tmp_path, n_pairs=2)
    _patch_expected(monkeypatch, 2)
    for m in tiny_models.values():
        m.tok.chat_template = "TMPL\n"

    # Minimal frozen predictors compatible with locked_predictions_template
    pred_dir = tmp_path / "predictors"
    pred_dir.mkdir()
    from rc.analysis.p1.logistic import FrozenPredictor

    models = {
        "rate": FrozenPredictor("rate", [], [], [], [0.0]),
        "prior": FrozenPredictor("prior", ["SFT"], [0.0], [1.0], [0.0, 0.0]),
        "margin": FrozenPredictor("margin", ["margin"], [0.0], [1.0], [0.0, 0.0]),
        "features": FrozenPredictor(
            "features",
            ["tier_T0", "template_x", "consumer_FRESH", "alias_copy", "hq"],
            [0.0] * 5,
            [1.0] * 5,
            [0.0] * 6,
        ),
        "plus": FrozenPredictor(
            "plus",
            ["SFT", "margin", "tier_T0", "template_x", "consumer_FRESH", "alias_copy", "hq"],
            [0.0] * 7,
            [1.0] * 7,
            [0.0] * 8,
        ),
    }
    blob = {
        "models": {k: v.to_dict() for k, v in models.items()},
        "fingerprint_sha256": "test",
    }
    (pred_dir / "predictors.json").write_text(json.dumps(blob))

    backend = RealOlmoBackend(
        device="cpu",
        loader=_tiny_loader_factory(tiny_models),
        chat_template_overrides={"dpo": "DPO_TMPL"},
        production=True,
    )
    out = tmp_path / "run"
    cfg = pilot.PilotConfig(
        panel_dir=panel,
        out_dir=out,
        require_real_backend=True,
        predictor_dir=pred_dir,
        wall_limit_seconds=600,
    )
    result = pilot.run_pilot_pipeline(cfg, backend=backend, stages=("sft_dpo", "lock_predictions", "final_score"))
    assert "sft_dpo" in result["stages"]
    assert "lock_predictions" in result["stages"]
    assert "final_score" in result["stages"]
    assert (out / "dpo_margins.csv").exists()
    assert (out / "dpo_margins_audit.csv").exists()
    assert (out / "stage_lock_predictions" / "locked_predictions.csv").exists()
    assert len(list((out / "stage_final" / "final.jsonl").read_text().splitlines())) == 4
    assert result["production_auto_start"] is False


def test_final_score_refuses_without_lock(tmp_path, monkeypatch):
    panel = _write_mini_panel(tmp_path, n_pairs=2)
    _patch_expected(monkeypatch, 2)
    cfg = pilot.PilotConfig(panel_dir=panel, out_dir=tmp_path / "run", require_real_backend=False)
    with pytest.raises(pilot.PilotGuardError, match="prediction lock"):
        pilot.run_stage_final(cfg, pilot.mock_backend)


def test_mock_rejected_in_production(tmp_path, monkeypatch):
    panel = _write_mini_panel(tmp_path, n_pairs=2)
    _patch_expected(monkeypatch, 2)
    cfg = pilot.PilotConfig(panel_dir=panel, out_dir=tmp_path / "run", require_real_backend=True)
    with pytest.raises(pilot.PilotGuardError, match="mock"):
        pilot.run_pilot_pipeline(cfg, backend=pilot.mock_backend, stages=("sft_dpo",))
    with pytest.raises(BackendError, match="mock"):
        assert_not_mock_backend(pilot.mock_backend)


def test_missing_margin_rejected(tmp_path, monkeypatch):
    panel = _write_mini_panel(tmp_path, n_pairs=2)
    _patch_expected(monkeypatch, 2)
    out = tmp_path / "run"
    cfg = pilot.PilotConfig(panel_dir=panel, out_dir=out, require_real_backend=False)
    # Produce SFT/DPO via mock but delete margins before lock
    pilot.run_stage_sft_dpo(cfg, pilot.mock_backend)
    (out / "dpo_margins.csv").unlink()
    with pytest.raises(pilot.PilotGuardError, match="dpo_margins"):
        pilot.run_stage_lock_predictions(cfg)


def test_nan_infinity_margin_rejected(tmp_path, monkeypatch):
    panel = _write_mini_panel(tmp_path, n_pairs=2)
    _patch_expected(monkeypatch, 2)
    out = tmp_path / "run"
    cfg = pilot.PilotConfig(panel_dir=panel, out_dir=out, require_real_backend=False)
    pilot.run_stage_sft_dpo(cfg, pilot.mock_backend)
    # Corrupt margins
    (out / "dpo_margins.csv").write_text("pair_id,margin\npilot-0000,nan\npilot-0001,1.0\n")
    with pytest.raises(pilot.PilotGuardError, match="non-finite|margin"):
        pilot.run_stage_lock_predictions(cfg)


def test_duplicate_margin_rejected(tmp_path):
    path = tmp_path / "dpo_margins.csv"
    path.write_text("pair_id,margin\na,1.0\na,2.0\n")
    with pytest.raises(BackendError, match="duplicate"):
        load_margins_csv(path)


def test_sha256_verification(tmp_path, monkeypatch):
    panel = _write_mini_panel(tmp_path, n_pairs=2)
    _patch_expected(monkeypatch, 2)
    out = tmp_path / "run"
    cfg = pilot.PilotConfig(panel_dir=panel, out_dir=out, require_real_backend=False)
    pilot.run_stage_sft_dpo(cfg, pilot.mock_backend)
    stage = out / "stage_sft_dpo"
    assert not pilot.verify_sums(stage)
    # Corrupt a file
    (stage / "SFT.jsonl").write_text("corrupt\n")
    problems = pilot.verify_sums(stage)
    assert problems


def test_resume_after_interruption(tiny_models, tmp_path, monkeypatch):
    panel = _write_mini_panel(tmp_path, n_pairs=2)
    _patch_expected(monkeypatch, 2)
    for m in tiny_models.values():
        m.tok.chat_template = "TMPL\n"
    backend = RealOlmoBackend(
        device="cpu",
        loader=_tiny_loader_factory(tiny_models),
        chat_template_overrides={"dpo": "DPO_TMPL"},
        production=True,
    )
    out = tmp_path / "run"
    cfg = pilot.PilotConfig(panel_dir=panel, out_dir=out, require_real_backend=True, resume=True)
    items = pilot.load_pilot_items(panel)
    stage = out / "stage_sft_dpo"
    stage.mkdir(parents=True)
    # Partial SFT: only first item
    partial = [
        {
            "checkpoint": "SFT",
            "item_id": items[0]["item"]["item_id"],
            "pair_id": items[0]["pair_id"],
            "pair_role": items[0]["pair_role"],
            "family_id": items[0]["item"]["family_id"],
            "gen_value": 1,
            "assigned": int(items[0]["v3"]["v"]),
            "baseline": int(items[0]["v3"]["baseline"]),
            "label": "other",
            "n_tokens": 1,
            "n_prompt_tokens": 10,
            "seconds": 0.01,
            "exact_assigned": 0,
            "exact_baseline": 0,
        }
    ]
    (stage / "SFT.jsonl").write_text(json.dumps(partial[0]) + "\n")
    # Resume SFT+DPO
    meta = pilot.run_stage_sft_dpo(cfg, backend, resume=True)
    sft_rows = [json.loads(line) for line in (stage / "SFT.jsonl").read_text().splitlines() if line]
    assert len(sft_rows) == 4
    assert meta["timing"][0]["n_resumed"] == 1


def test_corrupt_checkpoint_rejection_via_missing_snapshot(tmp_path, monkeypatch):
    panel = _write_mini_panel(tmp_path, n_pairs=1)
    _patch_expected(monkeypatch, 1)

    def bad_loader(model_name: str, *, device: str = "cpu", local_files_only: bool = True):
        del device, local_files_only
        raise BackendError(f"missing snapshot for {model_name}")

    backend = RealOlmoBackend(device="cpu", loader=bad_loader, production=True)
    cfg = pilot.PilotConfig(panel_dir=panel, out_dir=tmp_path / "run", require_real_backend=True)
    with pytest.raises(pilot.PilotGuardError, match="missing snapshot"):
        pilot.run_stage_sft_dpo(cfg, backend)


def test_cli_mock_and_preflight(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from rc.exp.phase1.p1_pilot_cli import app

    panel = _write_mini_panel(tmp_path, n_pairs=2)
    _patch_expected(monkeypatch, 2)
    # Also patch EXPECTED in load path used by CLI (same module)
    out = tmp_path / "cli_run"
    runner = CliRunner()
    # Preflight CPU
    result = runner.invoke(
        app,
        ["preflight", "--panel", str(panel), "--out", str(out), "--skip-cuda"],
    )
    assert result.exit_code in {0, 1}  # may fail snapshots locally; report written
    assert (out / "preflight_report.json").exists()

    # Mock three-stage via CLI
    pred_dir = tmp_path / "predictors"
    pred_dir.mkdir()
    from rc.analysis.p1.logistic import FrozenPredictor

    models = {
        "rate": FrozenPredictor("rate", [], [], [], [0.0]),
        "prior": FrozenPredictor("prior", ["SFT"], [0.0], [1.0], [0.0, 0.0]),
        "margin": FrozenPredictor("margin", ["margin"], [0.0], [1.0], [0.0, 0.0]),
        "features": FrozenPredictor("features", ["hq"], [0.0], [1.0], [0.0, 0.0]),
        "plus": FrozenPredictor("plus", ["SFT", "margin", "hq"], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0] * 4),
    }
    (pred_dir / "predictors.json").write_text(
        json.dumps({"models": {k: v.to_dict() for k, v in models.items()}, "fingerprint_sha256": "t"})
    )
    result = runner.invoke(
        app,
        [
            "run",
            "--panel",
            str(panel),
            "--out",
            str(out),
            "--stage",
            "all",
            "--mock",
            "--predictor-dir",
            str(pred_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "pilot_summary.json").exists()

    # Production flag refused
    result = runner.invoke(
        app,
        ["run", "--panel", str(panel), "--out", str(out), "--mock", "--production"],
    )
    assert result.exit_code == 2


def test_preflight_prompt_config_ok():
    report = run_preflight(
        panel_dir=Path("research/p1/outputs/datasets/panel_a"),
        out_dir=Path("/tmp/p1_preflight_test_out"),
        require_cuda=False,
        offline=True,
        allow_download=False,
    )
    names = {c.name: c for c in report.checks}
    assert names["prompt_id"].ok
    assert names["max_new_tokens"].ok
    assert names["prompt_template:SFT"].ok
    assert names["prompt_template:DPO"].ok
    assert names["prompt_template:final"].ok
    # Clean tiny out dir if created empty-ish
    out = Path("/tmp/p1_preflight_test_out")
    if out.exists() and not any(out.iterdir()):
        out.rmdir()


def test_historical_checkpoint_pins():
    assert CHECKPOINT_SPEC["SFT"]["revision"] == "6ff857587e040d6d523a3d5f3a56e918f5401d66"
    assert CHECKPOINT_SPEC["DPO"]["revision"] == "7b18bf927b430ff06376fdfa5610eb3b1b6a5c38"
    assert CHECKPOINT_SPEC["final"]["revision"] == "d97e442d7cc678210054dbcc9b440894d62c89a4"
    assert CHECKPOINT_SPEC["SFT"]["prompt_template"] == "dpo"
    assert CHECKPOINT_SPEC["DPO"]["prompt_template"] is None
    assert CHECKPOINT_SPEC["final"]["prompt_template"] == "native"


def test_disk_safe_temp_usage(tmp_path, tiny_models, monkeypatch):
    """Ensure e2e artifacts stay under tmp_path and stay small."""
    panel = _write_mini_panel(tmp_path, n_pairs=1)
    _patch_expected(monkeypatch, 1)
    for m in tiny_models.values():
        m.tok.chat_template = "T\n"
    backend = RealOlmoBackend(
        device="cpu",
        loader=_tiny_loader_factory(tiny_models),
        chat_template_overrides={"dpo": "D"},
        production=True,
    )
    out = tmp_path / "run"
    cfg = pilot.PilotConfig(panel_dir=panel, out_dir=out, require_real_backend=True)
    pilot.run_stage_sft_dpo(cfg, backend)
    # Rough size bound: tiny outputs should be << 5 MB
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    assert total < 5_000_000
    shutil.rmtree(out)
