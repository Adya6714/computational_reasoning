"""Panel A production runner tests (CPU fixtures; no GPU / JarvisLabs)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import zstandard

from rc.common.hashing import sha256_file
from rc.exp.phase1 import p1_pilot as pilot
from rc.exp.phase1 import p1_production as prod
from rc.exp.phase1.tiny import make_live_dead_pair

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _write_mini_panel_a(root: Path, *, n_main: int = 2, n_pilot: int = 1) -> Path:
    panel = root / "panel_a"
    for part, n, fam_prefix in (("pilot", n_pilot, "pilotfam"), ("main", n_main, "mainfam")):
        d = panel / part
        d.mkdir(parents=True)
        rows = []
        for i in range(n):
            pair = make_live_dead_pair(
                pair_id=f"{part}-{i:04d}",
                tier="T0",
                v=5 + i,
                baseline=1 + (i % 3),
                family_id=f"{fam_prefix}{i}",
            )
            # Ensure Panel A distractors.
            for role in ("live", "dead"):
                pair[role]["item"]["cell"]["distractors"] = i % 2
            rows.append(pair["live"])
            rows.append(pair["dead"])
        raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
        (d / "items.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(raw))
        with (d / "roster.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["pair_id", "family_id", "tier"])
            w.writeheader()
            for i in range(n):
                w.writerow({"pair_id": f"{part}-{i:04d}", "family_id": f"{fam_prefix}{i}", "tier": "T0"})
    return panel


def _patch_production(monkeypatch: pytest.MonkeyPatch, panel: Path, n_main: int) -> dict[str, str]:
    main_items = sha256_file(panel / "main" / "items.jsonl.zst")
    main_roster = sha256_file(panel / "main" / "roster.csv")
    pilot_items = sha256_file(panel / "pilot" / "items.jsonl.zst")
    monkeypatch.setattr(prod, "HASH_MAIN_ITEMS", main_items)
    monkeypatch.setattr(prod, "HASH_MAIN_ROSTER", main_roster)
    monkeypatch.setattr(prod, "HASH_PILOT_ITEMS", pilot_items)
    monkeypatch.setattr(prod, "PRODUCTION_PAIRS", n_main)
    monkeypatch.setattr(prod, "PRODUCTION_ITEMS", n_main * 2)
    return {
        "main_items": main_items,
        "main_roster": main_roster,
        "pilot_items": pilot_items,
    }


def _mini_predictors(pred_dir: Path) -> None:
    from rc.analysis.p1.logistic import FrozenPredictor

    pred_dir.mkdir(parents=True, exist_ok=True)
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
    blob = {"models": {k: v.to_dict() for k, v in models.items()}, "fingerprint_sha256": "test"}
    (pred_dir / "predictors.json").write_text(json.dumps(blob))


def test_production_refuses_panel_b(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    panel = _write_mini_panel_a(tmp_path)
    _patch_production(monkeypatch, panel, 2)
    cfg = prod.make_production_config(
        panel_dir=tmp_path / "panel_b",
        out_dir=tmp_path / "out",
        require_real_backend=False,
        budget_rupees=150,
        dataset_sha256=None,
        predictor_sha256=None,
    )
    # Point at panel_b path name even if missing — guard triggers on path.
    cfg.panel_dir = tmp_path / "panel_b"
    with pytest.raises(prod.ProductionGuardError, match="Panel B"):
        prod.assert_production_dataset(cfg)


def test_production_refuses_family_overlap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    panel = _write_mini_panel_a(tmp_path, n_main=2, n_pilot=1)
    # Force shared family id
    import zstandard as zstd

    raw = zstd.ZstdDecompressor().decompress((panel / "main" / "items.jsonl.zst").read_bytes())
    rows = [json.loads(l) for l in raw.decode().splitlines() if l]
    for r in rows:
        r["item"]["family_id"] = "pilotfam0"
    (panel / "main" / "items.jsonl.zst").write_bytes(
        zstd.ZstdCompressor().compress("".join(json.dumps(r) + "\n" for r in rows).encode())
    )
    digests = _patch_production(monkeypatch, panel, 2)
    cfg = prod.make_production_config(
        panel_dir=panel,
        out_dir=tmp_path / "out",
        require_real_backend=False,
        budget_rupees=150,
        dataset_sha256=digests["main_items"],
        predictor_sha256=None,
    )
    with pytest.raises(prod.ProductionGuardError, match="family overlap"):
        prod.assert_production_dataset(cfg)


def test_production_budget_configurable(tmp_path: Path):
    cfg = prod.make_production_config(
        panel_dir=tmp_path,
        out_dir=tmp_path / "out",
        budget_rupees=150,
        require_real_backend=False,
        dataset_sha256=None,
        predictor_sha256=None,
    )
    assert cfg.pilot_max_rupees == 150.0
    assert cfg.mode == "production"
    assert cfg.expected_pairs == prod.PRODUCTION_PAIRS
    sess = prod.session_budget_seconds(150)
    assert sess == int(round(3600 * 150 / 84.24))
    with pytest.raises(prod.ProductionGuardError, match="ceiling"):
        prod.make_production_config(
            panel_dir=tmp_path,
            out_dir=tmp_path / "out",
            budget_rupees=500,
            require_real_backend=False,
            dataset_sha256=None,
            predictor_sha256=None,
        )


def test_pilot_cli_still_refuses_production_flag():
    from typer.testing import CliRunner

    from rc.exp.phase1.p1_pilot_cli import app

    runner = CliRunner()
    result = runner.invoke(app, ["run", "--panel", ".", "--out", ".", "--production", "--mock"])
    assert result.exit_code == 2
    assert "forbids --production" in (result.stdout + result.stderr)


def test_production_mock_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    panel = _write_mini_panel_a(tmp_path, n_main=2, n_pilot=1)
    digests = _patch_production(monkeypatch, panel, 2)
    pred_dir = tmp_path / "predictors"
    _mini_predictors(pred_dir)
    monkeypatch.setattr(prod, "HASH_PREDICTORS", sha256_file(pred_dir / "predictors.json"))

    cfg = prod.make_production_config(
        panel_dir=panel,
        out_dir=tmp_path / "run",
        predictor_dir=pred_dir,
        budget_rupees=150,
        require_real_backend=False,
        dataset_sha256=digests["main_items"],
        predictor_sha256=sha256_file(pred_dir / "predictors.json"),
    )
    cfg.expected_pairs = 2
    cfg.expected_items = 4

    result = prod.run_production_pipeline(
        cfg, backend=pilot.mock_backend, stages=("sft_dpo", "lock_predictions", "final_score")
    )
    assert result["mode"] == "production"
    assert (tmp_path / "run" / "production_summary.json").exists()
    assert not (tmp_path / "run" / "pilot_summary.json").exists()
    sft = (tmp_path / "run" / "stage_sft_dpo" / "SFT.jsonl").read_text().splitlines()
    assert len(sft) == 4
    assert (tmp_path / "run" / "stage_lock_predictions" / "locked_predictions.csv").exists()
    assert (tmp_path / "run" / "stage_final" / "final.jsonl").exists()
    assert result["production_auto_start"] is False


def test_assert_production_on_frozen_panel_a():
    root = Path(__file__).resolve().parents[1]
    panel = root / "research" / "p1" / "outputs" / "datasets" / "panel_a"
    if not (panel / "main" / "items.jsonl.zst").exists():
        pytest.skip("frozen panel_a not present")
    cfg = prod.make_production_config(
        panel_dir=panel,
        out_dir=root / "store" / "runs" / "_prod_assert_tmp",
        require_real_backend=False,
        budget_rupees=150,
    )
    digests = prod.assert_production_dataset(cfg)
    assert digests["main_items"] == prod.HASH_MAIN_ITEMS
    assert digests["pilot_main_family_overlap"] == "0"
