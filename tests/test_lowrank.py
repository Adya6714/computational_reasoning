"""Direction 12 SVD stand-in: LoRA-delta singular values, step alignment, dry-run cost, Pythia smoke."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from rc.analysis import lowrank as lr
from rc.cli import app
from rc.exp import e4_train as e4

ROOT = Path(__file__).resolve().parents[1]
E4_QWEN = ROOT / "configs" / "campaigns" / "e4_qwen.yaml"
PYTHIA = "EleutherAI/pythia-70m-deduped"
PYTHIA_REV = "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"


def pythia_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(PYTHIA, "config.json", revision=PYTHIA_REV), str)


needs_pythia = pytest.mark.skipif(not pythia_cached(), reason="Pythia-70M not in the local Hugging Face cache")


def _write_adapter(path: Path, modules: dict[str, tuple[np.ndarray, np.ndarray]]) -> Path:
    from safetensors.numpy import save_file

    path.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for stem, (a, b) in modules.items():
        tensors[f"{stem}.lora_A.default.weight"] = np.asarray(a, dtype=np.float32)
        tensors[f"{stem}.lora_B.default.weight"] = np.asarray(b, dtype=np.float32)
    save_file(tensors, str(path / "adapter_model.safetensors"))
    (path / "adapter_config.json").write_text("{}\n", encoding="utf-8")
    return path


def test_dense_fractions_and_campaign_override():
    assert lr.dense_fractions(0.02)[0] == 0.0
    assert lr.dense_fractions(0.02)[-1] == 1.0
    assert len(lr.dense_fractions(0.02)) == 51
    cfg = yaml.safe_load(E4_QWEN.read_text(encoding="utf-8"))
    dense = cfg["checkpoint_dense"]
    assert dense["data_arm"] == "BIND" and dense["module_arm"] == "FULL" and dense["seed"] == 0
    assert dense["every"] == 0.02 and dense["eval_n"] == 200
    assert cfg["checkpoint_fractions"] == [0.0, 0.10, 0.25, 0.50, 1.0]
    assert e4.fractions_for_run(cfg, "BIND", "FULL", 0) == e4.dense_fractions(0.02)
    assert e4.fractions_for_run(cfg, "BIND", "FULL", 1) == cfg["checkpoint_fractions"]
    assert e4.fractions_for_run(cfg, "NEUTRAL", "FULL", 0) == cfg["checkpoint_fractions"]
    assert e4.fractions_for_run(cfg, "BIND", "QK", 0) == cfg["checkpoint_fractions"]


def test_effective_rank_and_delta_svd():
    # Rank-1 delta: B is outer scale of a single direction.
    a = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    b = np.array([[2.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    svd = lr.delta_svd(a, b)
    assert svd["effective_rank"] == pytest.approx(1.0)
    assert svd["top_share"] == pytest.approx(1.0)
    assert lr.effective_rank([3.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert lr.effective_rank([1.0, 1.0]) == pytest.approx(2.0)


def test_step_alignment_detects_joint_jump(tmp_path):
    rng = np.random.default_rng(0)
    paths = []
    # Early checkpoints: diffuse low-rank updates; late: one dominant jump with recovery.
    for i, scale in enumerate([0.1, 0.12, 0.15, 1.0, 1.05]):
        a = rng.normal(size=(4, 8)).astype(np.float32) * 0.01
        b = rng.normal(size=(8, 4)).astype(np.float32) * 0.01
        if i >= 3:
            a[0] = 1.0
            b[:, 0] = scale
            b[:, 1:] = 0.0
            a[1:] = 0.0
        paths.append(_write_adapter(tmp_path / f"c{i}", {"mod": (a, b)}))
    recoveries = [0.20, 0.21, 0.22, 0.55, 0.56]
    report = lr.analyse_run([{"path": p, "step": i} for i, p in enumerate(paths)], recoveries=recoveries)
    assert report["step_alignment"]["aligned"] is True
    assert "stand-in" in report["spd_stand_in"].lower() or "SPD" in report["spd_stand_in"]
    assert report["checkpoints"][1]["alignment_with_prev"]["n_shared_modules"] == 1


def test_dry_run_cost_extra_checkpoints():
    est = lr.dry_run_cost(config_path=E4_QWEN)
    assert est["dense_checkpoints"] == 51
    assert est["base_checkpoints"] == 5
    assert est["extra_checkpoints"] == 46
    assert est["eval_n"] == 200
    assert est["extra_eval_items"] == (51 - 5) * 200
    assert est["gpu_hours"] > 0
    assert "SPD" in est["spd_stand_in"]
    text = lr.format_dry_run(est)
    assert "Direction 12" in text and "Rs" in text


def test_analyse_lowrank_cli_dry_run():
    res = CliRunner().invoke(app, ["analyse", "lowrank", "--dry-run", "--config", str(E4_QWEN)])
    assert res.exit_code == 0, res.output
    assert "Direction 12" in res.output
    assert "51" in res.output


@needs_pythia
def test_lowrank_pythia_smoke_reads_real_adapter(tmp_path):
    """Train a tiny Pythia LoRA a few steps, then SVD the saved adapter on CPU."""
    smoke = ROOT / "configs" / "campaigns" / "e4_smoke.yaml"
    cfg = e4.resolve_config(yaml.safe_load(smoke.read_text(encoding="utf-8")))
    cfg["train"] = {**cfg["train"], "max_steps": 2}
    loaded = e4._load_base(cfg)
    plan = e4.plan_for(loaded, cfg, arms=["FULL"])["FULL"]
    rows = e4.build_arm(cfg["items"], "BIND", loaded.tok, seed=0)
    _, rec = e4.train_run(
        loaded, rows, plan, cfg["train"], [0.0, 1.0], tmp_path / "run", seed=0, echo=lambda _s: None,
    )
    final = Path(rec["checkpoints"][-1]["path"])
    summary = lr.analyse_checkpoint(final)
    assert summary["n_modules"] >= 1
    assert summary["mean_effective_rank"] >= 1.0
    report = lr.analyse_run(rec["checkpoints"], recoveries=[0.1, 0.2])
    lr.write_report(report, tmp_path / "out")
    assert (tmp_path / "out" / "lowrank.json").is_file()
    data = json.loads((tmp_path / "out" / "lowrank.json").read_text(encoding="utf-8"))
    assert data["n_checkpoints"] == 2
