"""E0 on Pythia writes cache.npz.zst logs; E1 reads that layout (not the provisional acts.npy)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from rc.cli import app
from rc.exp import e0_competence as e0
from rc.exp import e1_probes as e1

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "e0_items.jsonl"


@pytest.fixture(scope="module")
def pythia():
    pytest.importorskip("torch")
    from rc.run import model

    try:
        return model.load("pythia-70m-deduped", local_files_only=True)
    except OSError as e:
        pytest.skip(f"pythia-70m-deduped not in the local Hugging Face cache: {e}")


def test_e0_pythia_then_e1_on_its_logs(pythia, tmp_path, monkeypatch):
    monkeypatch.setattr(e0, "load_model", lambda cfg, local_files_only=False: pythia)
    cfg = yaml.safe_load((ROOT / "configs" / "campaigns" / "e0_round1.yaml").read_text())
    cfg.update(model="pythia-70m-deduped", device="cpu", deterministic=False, requires_freeze=None)
    out = tmp_path / "e0"
    e0.run(cfg, out, FIXTURE, n=6, echo=lambda s: None)
    cache = out / "cache"
    assert (cache / "index.parquet").is_file()
    assert list(cache.glob("*.npz.zst"))

    data = e1.load_cache(cache)
    assert len(data.items) == 6
    assert data.acts.shape[0] == 6 and data.acts.ndim == 4
    assert set(e1.ITEM_COLUMNS) <= set(data.items.columns)

    # Tiny probe run: few families may force fewer folds.
    n_families = data.items["family_id"].nunique()
    scores = e1.run_probes(
        data, e1.ProbeConfig(probes=("value",), n_folds=min(5, n_families), top_k=3, n_jobs=1),
    )
    assert len(scores) > 0 and set(scores.probe) == {"value"}

    config = tmp_path / "e1.yaml"
    config.write_text(yaml.safe_dump({
        "seed": 0, "cache_dir": str(cache), "probes": ["value"], "n_folds": min(5, n_families), "top_k": 2,
    }))
    result = CliRunner().invoke(app, ["e1", "probes", "--config", str(config), "--out", str(tmp_path / "e1")])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "e1" / "scores.parquet").is_file()
    manifest = json.loads((tmp_path / "e1" / "manifest.json").read_text())
    assert manifest["end_utc"] is not None
