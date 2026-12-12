"""Prep commands that write race_rows.jsonl and neuron_attr.npz from an E0 cache."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from rc.cli import app
from rc.exp import e0_competence as e0
from rc.repr import prep

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "e0_items.jsonl"
REPR_QWEN = ROOT / "configs" / "campaigns" / "repr_qwen3_4b.yaml"


@pytest.fixture(scope="module")
def pythia():
    pytest.importorskip("torch")
    from rc.run import model

    try:
        return model.load("pythia-70m-deduped", local_files_only=True)
    except OSError as e:
        pytest.skip(f"pythia-70m-deduped not in the local Hugging Face cache: {e}")


@pytest.fixture(scope="module")
def e0_run(pythia, tmp_path_factory):
    out = tmp_path_factory.mktemp("e0prep")
    cfg = yaml.safe_load((ROOT / "configs" / "campaigns" / "e0_round1.yaml").read_text())
    cfg.update(model="pythia-70m-deduped", device="cpu", deterministic=False, requires_freeze=None)
    monkey = pytest.MonkeyPatch()
    monkey.setattr(e0, "load_model", lambda cfg, local_files_only=False: pythia)
    try:
        e0.run(cfg, out, FIXTURE, n=6, echo=lambda s: None)
    finally:
        monkey.undo()
    return out


def test_prep_dry_runs_print_cost():
    runner = CliRunner()
    race = runner.invoke(app, ["repr", "prep-race", "--dry-run", "--config", str(REPR_QWEN)])
    assert race.exit_code == 0, race.output
    assert "prep-race" in race.output and "gpu_hours" in race.output
    neurons = runner.invoke(app, ["repr", "prep-neurons", "--dry-run", "--config", str(REPR_QWEN)])
    assert neurons.exit_code == 0, neurons.output
    assert "prep-neurons" in neurons.output and "gpu_hours" in neurons.output
    cost = prep.neuron_attr_dry_run_cost(n_items=400)
    assert cost["gpu_hours"] > 0 and cost["rupees_with_gst"] > 0
    race_cost = prep.race_rows_dry_run_cost()
    assert race_cost["gpu_hours"] == 0.0 and race_cost["rupees_with_gst"] == 0.0


def test_prep_race_writes_rows_from_cache(e0_run, tmp_path):
    dest = e0_run / "race_rows.jsonl"
    if dest.exists():
        dest.unlink()
    path = prep.write_race_rows(e0_run, dest=dest, echo=lambda s: None)
    assert path.is_file()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert rows, "expected stale_wrong race rows from the fixture cache"
    row = rows[0]
    for key in ("h", "true_token", "stale_token", "trial", "family", "true_value", "stale_value"):
        assert key in row
    assert isinstance(row["h"], list) and isinstance(row["h"][0], list)
    again = prep.write_race_rows(e0_run, dest=dest, echo=lambda s: None)
    assert again == dest


def test_prep_neurons_writes_attr_and_rank_reads_it(e0_run):
    dest = e0_run / "neuron_attr.npz"
    if dest.exists():
        dest.unlink()
    path = prep.write_neuron_attr(
        e0_run, dest=dest, model_name="pythia-70m-deduped", device="cpu", n_items=2,
        prompt_id="P1", echo=lambda s: None,
    )
    data = np.load(path)
    attr_keys = [k for k in data.files if k.startswith("attr_")]
    assert attr_keys
    assert data[attr_keys[0]].ndim == 2
    runner = CliRunner()
    out = e0_run / "rank_out"
    result = runner.invoke(
        app,
        ["repr", "neurons-rank", "--config", str(REPR_QWEN), "--out", str(out),
         "--runs", str(e0_run), "--top-k", "5"],
    )
    assert result.exit_code == 0, result.output
    assert (out / "neurons_ranked.jsonl").is_file()
