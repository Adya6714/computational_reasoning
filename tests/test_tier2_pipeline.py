"""Tier 2 Step 2 pipeline: gen items (oracle, rivals, distinctness, align, triads, splits, family_id).

Also checks the depth factor on cells and prints E0/E2 dry-run cost estimates for Tier 2.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from rc.gen.align import load_tokenizer
from rc.gen.factors import load_config
from rc.gen.items import format_rates, generate_items
from rc.gen.render import git_commit
from rc.gen.schema import family_id_of
from rc.gen.splits import split_of_family
from rc.gen.templates import TIER2_FAMILIES, is_tier2

ROOT = Path(__file__).resolve().parents[1]
TIER2_CFG = ROOT / "configs" / "gen" / "tier2.yaml"
MODEL_CFG = ROOT / "configs" / "models" / "qwen3-4b.yaml"
TOKENIZER_REV = "1cfa9a7208912126459214e8b04321603b3df60c"


@pytest.fixture(scope="module")
def tier2_cfg():
    cfg = load_config(TIER2_CFG)
    assert cfg["tier"] == 2 and cfg["families"] == list(TIER2_FAMILIES)
    return cfg


@pytest.fixture(scope="module")
def qwen_tok():
    return load_tokenizer(str(MODEL_CFG))


def test_tier2_gen_items_pipeline(tier2_cfg, qwen_tok, tmp_path):
    """``rc gen items --config configs/gen/tier2.yaml`` path: accept triads, no leakage, depth set."""
    result = generate_items(
        tier2_cfg,
        "dev",
        tok=qwen_tok,
        out_dir=tmp_path,
        n_families=6,
        per_family=1,
        seed=0,
        commit=git_commit(),
        traces=False,
        tokenizer_revision=TOKENIZER_REV,
    )
    assert len(result.triads) >= 3, (len(result.triads), format_rates(result.stats))
    assert result.leakage == []
    assert (tmp_path / "items.jsonl.zst").is_file()
    assert (tmp_path / "triads.jsonl.zst").is_file()
    assert (tmp_path / "rejection_rates.json").is_file()

    rates = json.loads((tmp_path / "rejection_rates.json").read_text(encoding="utf-8"))
    assert rates["templates"]
    for row in rates["templates"]:
        assert row["rejection_rate"] < 0.95, row
        assert is_tier2(row["template_id"])

    depths = set()
    for built in result.triads:
        triad = built.triad
        assert triad.token_aligned
        assert triad.family_id == family_id_of(triad.recipient.cell) == triad.donors["D1"].family_id
        assert split_of_family(triad.family_id) == "dev"
        cell = triad.recipient.cell
        assert cell.depth is not None
        assert cell.depth == cell.params["depth"] == cell.params["difficulty"]
        assert cell.consumer == "FRESH"
        depths.add(cell.depth)
    assert depths, "depth factor must appear on Tier 2 items"


def test_tier2_depth_is_a_cell_field(tier2_cfg):
    """E0/E2 can filter and balance by ``depth`` (FactorCell field)."""
    from rc.gen.schema import FactorCell

    assert "depth" in FactorCell.model_fields
    cfg = yaml.safe_load(TIER2_CFG.read_text(encoding="utf-8"))
    assert cfg["factors"]["depth_factor"] == "difficulty"


def test_tier2_e0_e2_dry_run_costs(tier2_cfg):
    """Dry-run cost estimates for E0 and E2 on Tier 2 (no model load, no GPU)."""
    from rc.exp import e0_competence as e0
    from rc.exp import e2_interchange as e2

    e0_cfg = {
        "experiment": "e0",
        "name": "e0_tier2_dry",
        "model": "qwen3-4b",
        "device": "cuda",
        "seed": 0,
        "max_new_tokens": 8,
        "enable_thinking": False,
        "items": {
            "path": "store/tier2_dev",
            "split": "dev",
            "n": 600,
            "balance_by": ["family", "depth"],
            "filter": {"family": list(TIER2_FAMILIES), "depth": [1, 2, 3, 4, 5]},
        },
        "per_item": {"generate": True, "score": True, "log_pass": True},
        "budget": {
            "line": "E0 Tier 2 dry-run",
            "line_rupees": 200,
            "stop_fraction": 0.8,
            "gpu": "A100-40GB",
            "rupees_per_hour": 84,
            "gst": 0.18,
            "n_params": 4.02e9,
            "peak_tflops": 312,
            "mfu": 0.35,
            "seconds_per_pass_overhead": 0.03,
            "log_seconds_per_item": 0.3,
            "default_prompt_tokens": 900,
            "answer_tokens": 4,
            "default_rivals": 8,
            "setup_hours": 0.5,
        },
    }
    est0 = e0.dry_run(e0_cfg, n=600, echo=print)
    assert est0.hours > 0 and est0.rupees_gst > 0

    e2_cfg = {
        **e2.DEFAULTS,
        "experiment": "e2",
        "model": "qwen3-4b",
        "device": "cuda",
        "cost": {
            **e2.DEFAULTS["cost"],
            "prompt_tokens": 900,
            "n_units": 240,
            "n_test_units": 120,
            "n_train_units": 60,
            "instances": 1,
            "suffix_fraction": {"pos_update": 0.4, "pos_read": 0.15, "pos_pre_answer": 0.02},
        },
    }
    try:
        n_layers = e2._model_layers(e2_cfg)
    except Exception:  # noqa: BLE001
        n_layers = 36
    est2 = e2.estimate(e2_cfg, n_layers)
    assert est2["gpu_hours"] > 0 and est2["rupees_with_gst"] > 0

    # Surface the numbers in pytest -s output for the lane report.
    print("E0 Tier 2 dry-run hours", round(est0.hours, 3), "Rs_gst", round(est0.rupees_gst, 0))
    print(
        "E2 Tier 2 dry-run gpu_h", est2["gpu_hours"],
        "setup_h", est2["setup_hours"],
        "Rs_gst", est2["rupees_with_gst"],
    )
    assert est0.hours > 0
