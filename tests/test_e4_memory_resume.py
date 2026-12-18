"""E4 campaign memory release between runs, and --resume skip / redo behaviour."""
from __future__ import annotations

import copy
import json
import weakref
from pathlib import Path

import pytest
import yaml

from rc.common.hashing import sha256_file
from rc.exp import e4_train as e4

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "configs" / "campaigns" / "e4_smoke.yaml"
PYTHIA = "EleutherAI/pythia-70m-deduped"
PYTHIA_REV = "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"


def pythia_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(PYTHIA, "config.json", revision=PYTHIA_REV), str)


needs_pythia = pytest.mark.skipif(not pythia_cached(), reason="Pythia-70M not in the local Hugging Face cache")


def _tiny_config() -> dict:
    cfg = e4.resolve_config(yaml.safe_load(SMOKE.read_text(encoding="utf-8")))
    cfg = copy.deepcopy(cfg)
    cfg["data_arms"] = ["BIND", "NEUTRAL"]
    cfg["module_arms"] = ["FULL"]
    cfg["seeds"] = [0]
    cfg["train"]["max_steps"] = 2
    cfg["train"]["batch_size"] = 4
    cfg["checkpoint_fractions"] = [0.0, 1.0]
    cfg["local_files_only"] = True
    cfg["device"] = "cpu"
    cfg["gate"]["min_parse_rate"] = 0.0
    return cfg


def _write_tiny_yaml(path: Path) -> Path:
    cfg = yaml.safe_load(SMOKE.read_text(encoding="utf-8"))
    cfg["data_arms"] = ["BIND", "NEUTRAL"]
    cfg["module_arms"] = ["FULL"]
    cfg["seeds"] = [0]
    cfg["train"]["max_steps"] = 2
    cfg["train"]["batch_size"] = 4
    cfg["checkpoint_fractions"] = [0.0, 1.0]
    cfg["local_files_only"] = True
    cfg["device"] = "cpu"
    cfg["gate"]["min_parse_rate"] = 0.0
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def _run_hashes(run_dir: Path) -> dict[str, str]:
    return {
        str(p.relative_to(run_dir)): sha256_file(p)
        for p in sorted(run_dir.rglob("*"))
        if p.is_file()
    }


@needs_pythia
def test_run1_model_released_before_run2_builds(tmp_path, monkeypatch):
    """Two tiny CPU runs: run 1's model must be gone before run 2 builds."""
    cfg = _tiny_config()
    held: dict[str, object] = {"ref": None, "checked": False, "loads": 0}
    orig_load = e4._load_base
    orig_train = e4.train_run

    def load(config):
        held["loads"] = int(held["loads"]) + 1
        ref = held["ref"]
        if isinstance(ref, weakref.ReferenceType):
            assert ref() is None, "run 1 model still alive before the next run builds"
            held["checked"] = True
        return orig_load(config)

    def train(loaded, *args, **kwargs):
        model, rec = orig_train(loaded, *args, **kwargs)
        if held["ref"] is None:
            held["ref"] = weakref.ref(model)
        return model, rec

    monkeypatch.setattr(e4, "_load_base", load)
    monkeypatch.setattr(e4, "train_run", train)
    summary = e4.run_campaign(cfg, tmp_path / "campaign", echo=lambda _s: None)
    assert [r["name"] for r in summary["runs"]] == ["BIND-FULL-s0", "NEUTRAL-FULL-s0"]
    assert held["checked"] is True
    assert held["ref"] is not None
    for rec in summary["runs"]:
        assert "max_memory_allocated" in rec
        assert isinstance(rec["max_memory_allocated"], int)
        metrics = json.loads((tmp_path / "campaign" / "runs" / rec["name"] / "metrics.json").read_text())
        assert metrics["max_memory_allocated"] == rec["max_memory_allocated"]


@needs_pythia
def test_resume_skips_complete_redoes_partial_and_refuses_hash_mismatch(tmp_path):
    from typer.testing import CliRunner

    from rc.cli import app

    config = _write_tiny_yaml(tmp_path / "tiny.yaml")
    out = tmp_path / "out"
    runner = CliRunner()
    first = runner.invoke(app, ["e4", "train", "--config", str(config), "--out", str(out)])
    assert first.exit_code == 0, first.output

    run1 = out / "runs" / "BIND-FULL-s0"
    run2 = out / "runs" / "NEUTRAL-FULL-s0"
    before = _run_hashes(run1)
    manifest_before = json.loads((out / "manifest.json").read_text(encoding="utf-8"))

    # Make run 2 partial: drop metrics and leave a marker that a redo must remove.
    (run2 / "metrics.json").unlink()
    (run2 / "partial.marker").write_text("partial\n", encoding="utf-8")
    assert not e4.run_outputs_complete(run2)

    resumed = runner.invoke(app, ["e4", "train", "--config", str(config), "--out", str(out), "--resume"])
    assert resumed.exit_code == 0, resumed.output
    assert "skip BIND-FULL-s0 (complete)" in resumed.output
    assert _run_hashes(run1) == before
    assert not (run2 / "partial.marker").exists()
    assert e4.run_outputs_complete(run2)
    manifest_after = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_after["config_sha256"] == manifest_before["config_sha256"]
    assert manifest_after["start_utc"] == manifest_before["start_utc"]

    other = yaml.safe_load(config.read_text(encoding="utf-8"))
    other["train"]["lr"] = 2.0e-4
    other_path = tmp_path / "other.yaml"
    other_path.write_text(yaml.safe_dump(other), encoding="utf-8")
    refused = runner.invoke(app, ["e4", "train", "--config", str(other_path), "--out", str(out), "--resume"])
    assert refused.exit_code != 0
    assert "config hash" in refused.output
    assert _run_hashes(run1) == before
