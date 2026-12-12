"""Method 1 arm shares, agreement with E5 method 2, the Qwen E4 dry run, and a Pythia CPU smoke."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from rc.analysis import arms
from rc.cli import app
from rc.exp.e5_attrib import GROUPS as E5_GROUPS

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "configs" / "campaigns" / "e4_qwen.yaml"
SMOKE = ROOT / "configs" / "campaigns" / "e4_smoke.yaml"
PYTHIA_REV = "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"


def pythia_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache("EleutherAI/pythia-70m-deduped", "config.json", revision=PYTHIA_REV), str)


needs_pythia = pytest.mark.skipif(not pythia_cached(), reason="Pythia-70M not in the local Hugging Face cache")


def rec(data, module, seed, recovery, trainable=None, rank=None, alpha=None):
    return {
        "data_arm": data, "module_arm": module, "seed": seed, "recovery": recovery,
        "trainable_params": trainable, "rank": rank, "alpha": alpha,
    }


def paired(module, seed, bind, neutral, **kw):
    return [rec("BIND", module, seed, bind, **kw), rec("NEUTRAL", module, seed, neutral, **kw)]


def summary(runs):
    return {"runs": runs}


def test_groups_match_e5_method2():
    assert arms.GROUPS == E5_GROUPS == ("QK", "OV", "MLP", "other")


def test_share_is_ratio_of_mean_gains_and_intervals_are_paired_seeds():
    # Full gains 0.20 and 0.40. QK gains 0.10 and 0.40.
    # Ratio of means is 0.25/0.30. Mean of the per-seed shares is 0.75.
    runs = [
        *paired("FULL", 0, 0.40, 0.20, trainable=10000, rank=16, alpha=32),
        *paired("FULL", 1, 0.70, 0.30, trainable=10000, rank=16, alpha=32),
        *paired("QK", 0, 0.30, 0.20, trainable=9800, rank=20, alpha=40),
        *paired("QK", 1, 0.70, 0.30, trainable=9800, rank=20, alpha=40),
        *paired("OV", 0, 0.24, 0.20, trainable=11000, rank=8, alpha=16),
        *paired("OV", 1, 0.34, 0.30, trainable=11000, rank=8, alpha=16),
        *paired("MLP", 0, 0.22, 0.20, trainable=10000, rank=12, alpha=24),
        *paired("MLP", 1, 0.32, 0.30, trainable=10000, rank=12, alpha=24),
        rec("SHUF", "FULL", 0, 0.30, trainable=10000, rank=16, alpha=32),
        rec("SHUF", "FULL", 1, 0.40, trainable=10000, rank=16, alpha=32),
    ]
    report = arms.analyse(summary(runs))
    qk = report["arms"]["QK"]
    assert qk["share"] == pytest.approx(0.25 / 0.30)
    assert qk["share_ci"]["mean"] == pytest.approx(0.75)
    assert qk["share_ci"]["lo"] < qk["share_ci"]["mean"] < qk["share_ci"]["hi"]
    assert qk["gain"]["mean"] == pytest.approx(0.25)
    assert qk["gain"]["n"] == 2
    assert qk["matched"] is True and qk["ratio_to_full"] == pytest.approx(0.98)
    ov = report["arms"]["OV"]
    assert ov["matched"] is False and ov["ratio_to_full"] == pytest.approx(1.1)
    assert ov["share"] == pytest.approx(0.04 / 0.30)
    assert report["arms"]["MLP"]["matched"] is True
    assert report["arms"]["other"]["trained"] is False
    assert report["arms"]["other"]["share"] is None
    assert report["arms"]["other"]["matched"] is None
    assert report["method1_top"] == "QK"
    assert report["full"]["gain"]["mean"] == pytest.approx(0.30)
    # BIND minus SHUF: seed 0 is 0.40-0.30, seed 1 is 0.70-0.40.
    assert report["full"]["bind_minus_shuf"]["mean"] == pytest.approx(0.20)
    assert report["verdict"] == "incomplete"
    assert report["component_claim"] is None
    text = arms.format_report(report)
    assert "verdict: incomplete" in text and "QK" in text


def test_agreement_agree_and_disagree(tmp_path):
    runs = []
    for seed, full_b, qk_b, ov_b, mlp_b in ((0, 0.50, 0.44, 0.26, 0.23), (1, 0.60, 0.54, 0.36, 0.33)):
        neut = 0.20 if seed == 0 else 0.30
        runs += paired("FULL", seed, full_b, neut, trainable=1000, rank=4, alpha=8)
        runs += paired("QK", seed, qk_b, neut, trainable=1000, rank=8, alpha=16)
        runs += paired("OV", seed, ov_b, neut, trainable=1000, rank=6, alpha=12)
        runs += paired("MLP", seed, mlp_b, neut, trainable=1000, rank=5, alpha=10)
    base = summary(runs)
    agree = {
        "checkpoints": [
            {"data_arm": "BIND", "module_arm": "FULL", "seed": 0, "step": 5, "fractions": [0.5],
             **{f"tf_margin_share_{g}": 0.1 for g in arms.GROUPS}, "tf_margin_share_QK": 0.2},
            {"data_arm": "BIND", "module_arm": "FULL", "seed": 0, "step": 10, "fractions": [1.0],
             "tf_margin_share_QK": 0.70, "tf_margin_share_OV": 0.20, "tf_margin_share_MLP": 0.10,
             "tf_margin_share_other": 0.00},
            {"data_arm": "BIND", "module_arm": "FULL", "seed": 1, "step": 10,
             "tf_margin_share_QK": 0.50, "tf_margin_share_OV": 0.30, "tf_margin_share_MLP": 0.20,
             "tf_margin_share_other": 0.00},
            {"data_arm": "NEUTRAL", "module_arm": "FULL", "seed": 0, "step": 10,
             "tf_margin_share_QK": 0.00, "tf_margin_share_OV": 0.00, "tf_margin_share_MLP": 1.00,
             "tf_margin_share_other": 0.00},
        ]
    }
    report = arms.analyse(base, agree)
    assert report["method1_top"] == "QK"
    assert report["method2_top"] == "QK"
    assert report["method2_shares"]["QK"] == pytest.approx(0.60)
    assert report["method2_n"] == 2
    assert report["verdict"] == "agree"
    assert report["n_methods_agreeing"] == 2
    assert report["component_claim"] is None

    disagree = {
        "checkpoints": [{
            "checkpoint": {"data_arm": "BIND", "module_arm": "FULL", "seed": 0, "step": 4},
            "attribution": {"tf_margin": {"groups": {
                "QK": {"share": 0.10}, "OV": {"share": 0.20}, "MLP": {"share": 0.60}, "other": {"share": 0.10},
            }}},
        }]
    }
    path = tmp_path / "e5" / "summary.json"
    path.parent.mkdir()
    path.write_text(json.dumps(disagree))
    report = arms.analyse(base, tmp_path / "e5")
    assert report["method2_top"] == "MLP"
    assert report["verdict"] == "disagree"
    assert "disagree" in arms.format_report(report)


def test_method2_other_top_disagrees_when_method1_cannot_name_it():
    runs = [
        *paired("FULL", 0, 0.50, 0.20, trainable=100),
        *paired("QK", 0, 0.40, 0.20, trainable=100),
    ]
    e5 = {"checkpoints": [{
        "data_arm": "BIND", "module_arm": "FULL", "seed": 0, "step": 1,
        "tf_margin_share_QK": 0.10, "tf_margin_share_OV": 0.10, "tf_margin_share_MLP": 0.10,
        "tf_margin_share_other": 0.70,
    }]}
    report = arms.analyse(summary(runs), e5)
    assert report["method1_top"] == "QK"
    assert report["method2_top"] == "other"
    assert report["verdict"] == "disagree"


def test_zero_full_gain_has_no_share_and_one_seed_has_no_interval():
    runs = [*paired("FULL", 0, 0.40, 0.40, trainable=10), *paired("QK", 0, 0.50, 0.40, trainable=10)]
    report = arms.analyse(summary(runs))
    assert report["arms"]["QK"]["gain"]["mean"] == pytest.approx(0.10)
    assert report["arms"]["QK"]["gain"]["lo"] is None
    assert report["arms"]["QK"]["share"] is None
    assert report["method1_top"] is None
    assert report["verdict"] == "incomplete"


def test_recovery_comes_from_the_scorer_not_clean_accuracy():
    stale = {"s1", "s2"}
    outputs = [
        {"id": "s1", "correct": True},
        {"id": "s2", "correct": False},
        {"id": "clean", "correct": True},
    ]
    assert arms.recovery_on(outputs, stale) == pytest.approx(0.5)
    runs = [
        {"data_arm": "BIND", "module_arm": "FULL", "seed": 0, "eval": {"accuracy": 0.9, "outputs": outputs}},
        {"data_arm": "NEUTRAL", "module_arm": "FULL", "seed": 0, "eval": {"accuracy": 0.9}},
    ]
    with pytest.raises(ValueError, match="recovery"):
        arms.analyse(summary(runs))
    for run in runs:
        run["recovery"] = arms.recovery_on(run["eval"]["outputs"], stale) if "outputs" in run["eval"] else 0.25
    report = arms.analyse(summary(runs))
    assert report["full"]["gain"]["mean"] == pytest.approx(0.25)


def test_unpaired_seed_and_duplicate_are_refused():
    with pytest.raises(ValueError, match="unpaired"):
        arms.analyse(summary([
            rec("BIND", "FULL", 0, 0.5), rec("NEUTRAL", "FULL", 0, 0.2), rec("BIND", "FULL", 1, 0.5),
        ]))
    with pytest.raises(ValueError, match="duplicate"):
        arms.analyse(summary([
            rec("BIND", "FULL", 0, 0.5), rec("BIND", "FULL", 0, 0.6), rec("NEUTRAL", "FULL", 0, 0.2),
        ]))


def test_qwen_campaign_records_the_design_grid_and_prices_it():
    cfg = yaml.safe_load(CAMPAIGN.read_text())
    assert cfg["item_split"] == "train"
    assert cfg["data_arms"] == ["BIND", "SHUF", "NEUTRAL"]
    assert cfg["module_arms"] == ["FULL", "QK", "OV", "MLP"]
    assert cfg["seeds"] == [0, 1, 2, 3, 4]
    # Campaign grid: 15 FULL x {BIND,SHUF,NEUTRAL} x seeds 0-4 + 18 {QK,OV,MLP} x {BIND,NEUTRAL} x seeds 0-2 = 33.
    # Method-1 gain per arm = BIND minus NEUTRAL within arm and seed.
    assert cfg["grid"]["restricted"]["data_arms"] == ["BIND", "NEUTRAL"]
    assert cfg["grid"]["restricted"]["seeds"] == [0, 1, 2]
    assert "SHUF" not in cfg["grid"]["restricted"]["data_arms"]
    assert cfg["reference"]["s9_12_runs"] == 33
    assert cfg["shuf"] == {"scheme": "uniform", "n_keys": 3}
    assert cfg["train"]["optimizer"] == "AdamW"
    assert cfg["train"]["warmup_fraction"] == 0.03
    assert cfg["train"]["lr_schedule"] == "cosine"
    assert cfg["train"]["grad_clip"] == 1.0
    assert cfg["train"]["weight_decay"] == 0.01
    assert cfg["lora"]["alpha"] == 2 * cfg["lora"]["rank"]
    assert cfg["lora"]["alpha_rule"] == "ratio"
    assert "--split train" in cfg["items_gen"] and "--split dev" not in cfg["items_gen"]
    path = arms.validate_items_source(cfg, CAMPAIGN.parent)
    assert path.parts[-3:] == ("store", "train_v2", "e4_items.jsonl")
    assert "store/train/e4_items.jsonl" not in cfg["items"]
    est = arms.estimate(cfg, base_dir=CAMPAIGN.parent)
    steps = 1125
    tpi = est["assumptions"]["tokens_per_item"]
    if not path.is_file():
        assert tpi == 600
    tokens = steps * 16 * tpi
    hours_one = tokens * 6 * 4.02e9 / (312e12 * 0.35) / 3600
    assert est["n_runs"] == 33 and est["n_full_runs"] == 15 and est["n_restricted_runs"] == 18
    assert est["cartesian_runs"] == 60
    assert est["steps_per_run"] == steps
    assert est["hours_per_run_train"] == pytest.approx(hours_one)
    assert est["hours_per_run"] == pytest.approx(hours_one + est["gate_eval_hours_per_run"])
    total = hours_one * 33 + est["gate_eval_hours"] + est["dense_eval_hours"] + 0.17
    assert est["gpu_hours"] == pytest.approx(total)
    assert est["n_gate_evals"] == 34
    assert est["gate_n"] == 500 or est["assumptions"]["eval_tokens_measured"]
    assert est["dense_checkpoints"] == 51
    assert est["dense_eval_n"] == 200
    assert est["rupees_with_gst"] == pytest.approx(total * 84 * 1.18)
    assert est["design_gpu_hours"] == pytest.approx(33 * 0.25 + 0.17)
    text = arms.format_estimate(est)
    assert "Rs" in text and "GPU hours" in text and "S9.12" in text
    bad = dict(cfg)
    bad["items"] = "../../store/dev/e4_items.jsonl"
    bad["item_split"] = "dev"
    with pytest.raises(ValueError, match="train"):
        arms.validate_items_source(bad, CAMPAIGN.parent)
    from rc.analysis.sealed import SEALED_DIR

    sealed = dict(cfg, items=f"../../store/train/{SEALED_DIR.name}/e4_items.jsonl")
    with pytest.raises(ValueError, match=SEALED_DIR.name):
        arms.validate_items_source(sealed, CAMPAIGN.parent)
    gen = dict(cfg, items_gen="uv run rc gen items --split train --split dev --out store/dev")
    with pytest.raises(ValueError, match="dev"):
        arms.validate_items_source(gen, CAMPAIGN.parent)


def test_cli_dry_run_prints_hours_and_rupees(tmp_path):
    runner = CliRunner()
    res = runner.invoke(app, ["analyse", "arms", "--config", str(CAMPAIGN), "--dry-run", "--out", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert "GPU hours" in res.output and "Rs" in res.output
    est = json.loads((tmp_path / "estimate.json").read_text())
    assert est["n_runs"] == 33 and est["rupees_with_gst"] > 0 and est["gpu_hours"] > 0
    refused = runner.invoke(app, ["analyse", "arms", "--dry-run"])
    assert refused.exit_code == 1


@needs_pythia
def test_pythia_cpu_smoke_two_arms_two_seeds(tmp_path):
    """FULL and QK, seeds 0 and 1, each paired with its NEUTRAL twin. One optimiser step, two stale items.

    Recovery is the scorer's correct rate on those items. Eight runs: 2 module arms x 2 data arms x 2 seeds.
    """
    from rc.exp import e4_train as e4

    cfg = yaml.safe_load(SMOKE.read_text())
    items = [it for it in cfg["items"] if it["answer"].strip() == "A"][:2]
    assert len(items) == 2
    cfg.update(
        items=items, seeds=[0, 1], data_arms=["BIND", "NEUTRAL"], module_arms=["FULL", "QK"],
        checkpoint_fractions=[1.0], local_files_only=True, device="cpu",
    )
    cfg["train"] = {**cfg["train"], "max_steps": 1, "batch_size": 2}
    out = tmp_path / "e4"
    summary_e4 = e4.run_campaign(cfg, out, echo=lambda _line: None)
    assert len(summary_e4["runs"]) == 8
    stale = [it["id"] for it in items]
    for run in summary_e4["runs"]:
        run["recovery"] = arms.recovery_on(run["eval"]["outputs"], stale)
        assert run["recovery"] in (0.0, 0.5, 1.0)
    (out / "summary.json").write_text(json.dumps(summary_e4) + "\n")
    report = arms.analyse(out)
    print(arms.format_report(report))
    assert report["arms"]["QK"]["trained"] is True
    assert report["arms"]["QK"]["matched"] is True
    assert report["arms"]["QK"]["gain"]["n"] == 2
    assert report["full"]["gain"]["n"] == 2
    assert report["arms"]["OV"]["trained"] is False
    assert report["arms"]["MLP"]["trained"] is False
    assert report["arms"]["other"]["trained"] is False
    e5 = {"checkpoints": [{
        "data_arm": "BIND", "module_arm": "FULL", "seed": 0, "step": 1,
        "tf_margin_share_QK": 0.80, "tf_margin_share_OV": 0.10, "tf_margin_share_MLP": 0.10,
        "tf_margin_share_other": 0.00,
    }]}
    both = arms.analyse(out, e5)
    assert both["method2_top"] == "QK"
    if both["method1_top"] == "QK":
        assert both["verdict"] == "agree"
    elif both["method1_top"] is None:
        assert both["verdict"] == "disagree"
    else:
        assert both["verdict"] == "disagree"
