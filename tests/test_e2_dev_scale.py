"""E2 dev pool size comes from the units file; DAS fits can be reused when inputs match."""
from __future__ import annotations

import json
from pathlib import Path

import e2_fixture as fx
import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from rc.cli import app
from rc.common.hashing import sha256_file
from rc.exp import e2_interchange as e2


def _units(n: int):
    base = fx.dev_triads()
    return [base[i % len(base)].model_copy(update={"triad_id": f"scale{i:04d}"}) for i in range(n)]


def test_load_dev_units_keeps_a_pool_larger_than_cost_n_units(tmp_path):
    path = e2.write_triads(_units(150), tmp_path / "triads_e2.jsonl")
    cfg = e2.merge_config(yaml.safe_load((e2.ROOT / "configs/campaigns/e2_dev_sweep.yaml").read_text()))
    assert cfg["cost"]["n_units"] == 120
    cfg["dev_units"] = str(path)
    loaded = e2.load_dev_units(cfg)
    assert len(loaded) == 150
    assert e2.units_file_count(path) == 150


def test_documented_n_units_default_stays_120():
    cfg = yaml.safe_load((e2.ROOT / "configs/campaigns/e2_dev_sweep.yaml").read_text())
    assert cfg["cost"]["n_units"] == 120
    assert e2.DEFAULTS["cost"]["n_units"] == 120
    merged = e2.merge_config(cfg)
    est = e2.estimate(merged, n_layers=36)
    assert est["assumptions"]["n_units"] == 120


def test_sweep_dry_run_uses_units_file_and_does_not_refuse_a_larger_pool(tmp_path):
    path = e2.write_triads(_units(150), tmp_path / "triads_e2.jsonl")
    cfg = yaml.safe_load((e2.ROOT / "configs/campaigns/e2_dev_sweep.yaml").read_text())
    cfg["dev_units"] = str(path)
    cfg["train_units"] = str(tmp_path / "missing_train.jsonl")
    config = tmp_path / "e2.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    res = CliRunner().invoke(app, ["e2", "sweep", "--config", str(config), "--out", str(tmp_path / "sw"), "--dry-run"])
    assert res.exit_code == 0, res.output
    assert "dev units: 150 from" in res.output
    assert '"n_units": 150' in res.output


def test_sweep_dry_run_keeps_default_when_units_file_is_absent(tmp_path):
    cfg = yaml.safe_load((e2.ROOT / "configs/campaigns/e2_dev_sweep.yaml").read_text())
    cfg["dev_units"] = str(tmp_path / "absent.jsonl")
    cfg["train_units"] = str(tmp_path / "absent_train.jsonl")
    config = tmp_path / "e2.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    res = CliRunner().invoke(app, ["e2", "sweep", "--config", str(config), "--out", str(tmp_path / "sw"), "--dry-run"])
    assert res.exit_code == 0, res.output
    assert "dry-run default cost.n_units=120" in res.output
    assert '"n_units": 120' in res.output


def _source_das(tmp_path: Path, cfg: dict, revision: str, pairs):
    das = tmp_path / "prior" / "das"
    das.mkdir(parents=True)
    for layer, position in pairs:
        for rank in cfg["das"]["ranks"]:
            np.save(das / f"L{layer}.{position}.das{rank}.npy", np.zeros((4, int(rank)), dtype=np.float32))
    train = tmp_path / "train.jsonl"
    e2.write_triads(fx.train_triads()[:2], train)
    cfg = {**cfg, "train_units": str(train)}
    meta = e2.write_das_fit_meta(das, cfg, revision, pairs)
    return das, cfg, meta


def test_das_reuse_copies_matching_fits_and_refuses_mismatches(tmp_path):
    cfg = e2.merge_config({
        "seed": 0,
        "prompt_id": "P1b",
        "das": {"top_sites": 1, "ranks": [1, 4], "lr": 1e-3, "batch_size": 32, "steps": 200},
    })
    pairs = [(3, "pos_read")]
    das, cfg, meta = _source_das(tmp_path, cfg, "rev-a", pairs)
    got = e2.load_reusable_das(das, cfg, "rev-a", pairs)
    assert set(got["files"]) == {"L3.pos_read.das1.npy", "L3.pos_read.das4.npy"}
    assert got["hashes"]["L3.pos_read.das1.npy"] == sha256_file(das / "L3.pos_read.das1.npy")
    assert got["train_units_sha256"] == meta["train_units_sha256"]

    with pytest.raises(ValueError, match="model_revision"):
        e2.load_reusable_das(das, cfg, "rev-b", pairs)
    with pytest.raises(ValueError, match="candidate_sites"):
        e2.load_reusable_das(das, cfg, "rev-a", [(4, "pos_read")])
    changed = {**cfg, "das": {**cfg["das"], "steps": 201}}
    with pytest.raises(ValueError, match="das_config"):
        e2.load_reusable_das(das, changed, "rev-a", pairs)

    other = tmp_path / "other_train.jsonl"
    e2.write_triads(fx.train_triads()[:1], other)
    with pytest.raises(ValueError, match="train_units_sha256"):
        e2.load_reusable_das(das, {**cfg, "train_units": str(other)}, "rev-a", pairs)

    (das / "L3.pos_read.das1.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="sha256"):
        e2.load_reusable_das(das, cfg, "rev-a", pairs)


def test_localize_cli_accepts_das_from(tmp_path):
    res = CliRunner().invoke(app, ["e2", "localize", "--help"])
    assert res.exit_code == 0, res.output
    assert "--das-from" in res.output


def test_record_manifest_fields_keeps_reused_hashes(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    (out / "manifest.json").write_text(json.dumps({"config": {}}) + "\n", encoding="utf-8")
    e2.record_manifest_fields(out, das_reuse={"fits": [{"file": "L3.pos_read.das1.npy", "sha256": "abc"}]})
    saved = json.loads((out / "manifest.json").read_text())
    assert saved["das_reuse"]["fits"][0]["sha256"] == "abc"
