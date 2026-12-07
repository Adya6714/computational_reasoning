"""``rc toy`` commands write a manifest and their outputs, on a tiny config."""
from __future__ import annotations

import json

import pytest
import yaml
from typer.testing import CliRunner

import rc.common.seeds
from rc.cli import app

TINY = {
    "seed": 0,
    "device": "cpu",
    "data": {"source": "builtin"},
    "tokenizer": {"vocab_size": 512, "min_frequency": 2},
    "model": {"vocab_size": 512, "n_layers": 1, "d_model": 32, "n_heads": 4, "d_mlp": 64, "n_ctx": 128},
    "train": {"steps": 3, "batch_size": 2, "warmup_steps": 1, "log_every": 1},
    "plant": {"mode": "mlp", "steps": 3, "batch_size": 2, "warmup_steps": 1, "stale": True},
    "attrib": {"groups": ["QK", "OV", "MLP", "other"], "stale": True},
}


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(rc.common.seeds, "set_all", lambda seed, deterministic=True: None)
    path = tmp_path / "toy.yaml"
    path.write_text(yaml.safe_dump(TINY))
    return path


def _run(*args):
    result = CliRunner().invoke(app, ["toy", *map(str, args)])
    assert result.exit_code == 0, result.output
    return result


def test_toy_commands_end_to_end(tmp_path, config):
    _run("tokenizer", "--config", config, "--out", tmp_path / "tok")
    assert (tmp_path / "tok" / "tokenizer.json").is_file()

    _run("train", "--config", config, "--out", tmp_path / "base")
    base = tmp_path / "base" / "checkpoint"
    assert json.loads((base / "checkpoint.json").read_text())["meta"]["kind"] == "base"

    _run("plant", "--config", config, "--out", tmp_path / "plant", "--base", base, "--mode", "qk")
    manifest = json.loads((tmp_path / "plant" / "manifest.json").read_text())
    assert manifest["config"]["plant"]["mode"] == "qk"
    assert manifest["config"]["inputs"]["base"]["files"]["model.safetensors"]
    assert manifest["end_utc"] is not None

    out = _run("attrib", "--config", config, "--out", tmp_path / "attrib", "--base", base,
               "--tuned", tmp_path / "plant" / "checkpoint")
    report = json.loads((tmp_path / "attrib" / "attribution.json").read_text())
    assert set(report["groups"]) == {"QK", "OV", "MLP", "other"}
    assert report["groups"]["OV"]["shapley"] == 0.0 and report["groups"]["MLP"]["shapley"] == 0.0
    assert report["groups"]["other"]["shapley"] == 0.0
    assert "shapley_sum" in out.output


def test_unknown_data_source_is_refused(tmp_path, config):
    config.write_text(yaml.safe_dump({**TINY, "data": {"source": "generator"}}))
    result = CliRunner().invoke(app, ["toy", "tokenizer", "--config", str(config), "--out", str(tmp_path / "o")])
    assert result.exit_code != 0
