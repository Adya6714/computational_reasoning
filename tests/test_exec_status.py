"""exec_status pairs, sensitivity, model pins, and mechanism helpers. CPU only."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from typer.testing import CliRunner

from rc.analysis.exec_status import analyse_runs, format_report, sensitivity_table
from rc.cli import app
from rc.exp import e0_competence as e0
from rc.exp.exec_status import (
    fit_executed_probe,
    graded_from_logp,
    knockout_mask,
    mechanism_cost,
    mechanism_forwards,
    model_facts,
    select_head_cells,
)
from rc.gen.exec_status import (
    TIERS,
    execute,
    generate_exec_status,
    label_execution,
    try_count_tokenizer,
)
from rc.gen.factors import load_config
from rc.run.model import PINNED_SHA, load_cfg

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "configs" / "gen" / "exec_status.yaml"


def test_oracle_labels_every_tier_and_single_digit(tmp_path: Path):
    cfg = load_config(GEN)
    result = generate_exec_status(
        cfg, out_dir=tmp_path, n_per_tier=2, seed=7, split="dev", commit="test", single_digit=True,
    )
    assert len(result.records) == 2 * len(TIERS) * 2
    by_pair: dict[str, dict[str, dict]] = {}
    for row in result.records:
        by_pair.setdefault(row["pair_id"], {})[row["pair_role"]] = row
    assert len(by_pair) == 2 * len(TIERS)
    for pair in by_pair.values():
        live, dead = pair["live"], pair["dead"]
        assert live["item"]["family_id"] == dead["item"]["family_id"]
        assert live["item"]["cell"]["family"] == "E0"
        assert live["v3"]["executed"] is True and dead["v3"]["executed"] is False
        assert 0 <= live["v3"]["v"] <= 9 and 0 <= live["v3"]["baseline"] <= 9
        assert live["v3"]["v"] != live["v3"]["baseline"]
        query, value = live["v3"]["query_expr"], live["v3"]["v"]
        live_text = live["item"]["program"]["text"]
        dead_text = dead["item"]["program"]["text"]
        assert f"{query} = {value}" in live_text and f"{query} = {value}" in dead_text
        live_hit, live_printed = execute(live_text)
        dead_hit, dead_printed = execute(dead_text)
        assert live["item"]["program"]["lines"]["assign"] in live_hit
        assert dead["item"]["program"]["lines"]["assign"] not in dead_hit
        assert live_printed == value and dead_printed == live["v3"]["baseline"]
        assert live["rivals"]["none"] == value
        assert dead["rivals"]["none"] == live["v3"]["baseline"]
        assert label_execution(
            live_text, live["item"]["program"]["lines"]["assign"],
            live=True, value=value, baseline=live["v3"]["baseline"],
        )


def test_default_values_are_two_digit(tmp_path: Path):
    cfg = load_config(GEN)
    result = generate_exec_status(
        cfg, out_dir=tmp_path, n_per_tier=1, seed=3, split="dev", commit="test", single_digit=False,
    )
    for row in result.records:
        assert 10 <= row["v3"]["v"] <= 89
        assert 10 <= row["v3"]["baseline"] <= 89


def test_token_counts_match_on_cached_qwen_tokenizer(tmp_path: Path):
    tok, note = try_count_tokenizer()
    if tok is None:
        pytest.skip(note)
    cfg = load_config(GEN)
    result = generate_exec_status(
        cfg, out_dir=tmp_path, n_per_tier=4, seed=11, split="dev", commit="test",
        tok=tok, tokenizer_note=note,
    )
    report = result.token_report
    assert report["n_token_mismatches"] == 0
    assert report["mean_prompt_tokens_live"] is not None
    by = {row["pair_id"]: row for row in result.records if row["pair_role"] == "live"}
    # T4 swaps lines, so index-aligned counts differ. Totals and role spans match.
    t4 = [row for row in by.values() if row["v3"]["tier"] == "T4"]
    assert t4 and all(row["v3"]["token_total_match"] and row["v3"]["token_role_match"] for row in t4)
    assert any(not row["v3"]["token_line_match"] for row in t4)
    others = [row for row in by.values() if row["v3"]["tier"] != "T4"]
    assert others and all(row["v3"]["token_line_match"] for row in others)


def test_sensitivity_by_tier_with_family_clusters(tmp_path: Path):
    rows = []
    for tier_i, tier in enumerate(["T0", "T1", "T2", "T3", "T4", "T5"]):
        for fam in range(6):
            for role, hit in (("live", True), ("dead", False)):
                # Half the dead rows still emit v, so sensitivity is 0.5 on every tier.
                value = 4
                gen = value if hit or fam % 2 == 0 else 1
                rows.append({
                    "item_id": f"{tier}-{fam}-{role}",
                    "family_id": f"fam-{tier_i}-{fam}",
                    "pair_id": f"{tier}-{fam}",
                    "pair_role": role,
                    "gen_value": gen,
                    "v3": {"tier": tier, "v": value, "role": role, "baseline": 1},
                })
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    report = analyse_runs([path], seed=0, n_boot=200)
    assert report["n_pairs"] == 36
    for row in report["by_tier"]:
        assert row["sensitivity"]["estimate"] == pytest.approx(0.5)
        assert row["sensitivity"]["interval_ok"] is True
        assert row["p_live"]["estimate"] == pytest.approx(1.0)
    text = "\n".join(format_report(report))
    assert "sensitivity" in text and "T0" in text
    empty = sensitivity_table([], n_boot=10)
    assert empty["n_pairs"] == 0


def test_graded_score_prefers_the_higher_continuation():
    high = graded_from_logp({"assigned": 0.0, "baseline": -2.0}, v=7, baseline=3, gen_value=7)
    assert high["prefer_v"] == 1.0
    assert high["exact_v"] == 1.0
    assert high["p_v"] > 0.5
    assert high["log_odds_v_vs_baseline"] == pytest.approx(2.0)
    missing = graded_from_logp({}, v=7, baseline=3)
    assert math.isnan(missing["exact_v"])
    assert math.isnan(missing["p_v"])


def test_mechanism_cost_uses_gst_and_forward_counts():
    counts = mechanism_forwards(144, 36, 32)
    assert counts["capture"] == 288
    assert counts["patch"] == 144 * 36 * 2 * 2 * 2
    assert counts["heads"] == 144 * 2 * 36 * 32
    assert counts["probe"] == 0
    assert counts["total"] == counts["capture"] + counts["patch"] + counts["heads"]
    cost = mechanism_cost(n_pairs=144, n_layers=36, n_heads=32, n_params=4.0e9, prompt_tokens=70)
    assert cost["rupees_with_gst"] == pytest.approx(cost["rupees_before_gst"] * 1.18)
    assert cost["hours"] > 0
    skipped = mechanism_forwards(120, 12, 0, n_sites=2, n_directions=1, n_loci=2)
    assert skipped["heads"] == 0
    assert skipped["patch"] == 120 * 12 * 2 * 1 * 2
    cells = mechanism_forwards(120, 12, 32, n_sites=2, n_directions=1, n_loci=2, head_cells=True)
    assert cells["heads"] == 120 * 2 * 32
    assert cells["total"] < mechanism_forwards(120, 12, 32, n_sites=2, n_directions=1, n_loci=2)["total"]


def _total_hours(output: str) -> float:
    found = re.findall(r"total (\d+\.\d+)", output)
    assert found, output
    return float(found[-1])


def test_select_head_cells_ranks_inside_the_layer_window(tmp_path: Path):
    frame = pd.DataFrame({
        "layer": [19, 20, 30, 22, 19],
        "head": [0, 1, 2, 3, 0],
        "effect": [0.9, -0.4, 5.0, 0.2, 0.9],
    })
    path = tmp_path / "cells.parquet"
    frame.to_parquet(path)
    # Layer 30 is outside 16-27. The two layer-19 rows average |effect| to 0.9, ahead of layer 20.
    chosen = select_head_cells(path, k=2, layers=list(range(16, 28)), n_model_heads=32)
    assert chosen == [(19, 0), (20, 1)]


def test_shrunk_mechanism_plan_is_under_two_hours(tmp_path: Path):
    full = CliRunner().invoke(app, ["exec-status", "plan", "--models", "qwen3-4b"])
    assert full.exit_code == 0, full.output
    assert _total_hours(full.output) > 10

    base = [
        "exec-status", "plan", "--models", "qwen3-4b",
        "--layers", "16-27", "--sites", "resid,attn", "--loci", "condition,assign",
        "--directions", "live_into_dead", "--n-pairs", "120",
    ]
    patches = CliRunner().invoke(app, [*base, "--heads", "none"])
    assert patches.exit_code == 0, patches.output
    assert "heads 0" in patches.output
    assert "no head knockout" in patches.output
    assert _total_hours(patches.output) < 2
    assert "--layers 16-27" in patches.output
    assert "--heads none" in patches.output
    assert "--n-pairs 120" in patches.output
    assert "--directions live_into_dead" in patches.output
    assert "--offline" not in patches.output

    missing = tmp_path / "e2_conflict_heads" / "cells.parquet"
    counted = CliRunner().invoke(app, [*base, "--heads", str(missing), "--heads-k", "32"])
    assert counted.exit_code == 0, counted.output
    assert "not found" in counted.output
    assert "heads 7,680" in counted.output
    assert "heads 32 cells" in counted.output
    assert _total_hours(counted.output) < 2
    assert "--heads-k 32" in counted.output

    frame = pd.DataFrame({
        "layer": list(range(19, 25)) * 8,
        "head": [h for h in range(8) for _ in range(6)],
        "effect": [float(i + 1) for i in range(48)],
    })
    # 6 layers x 8 heads. Top 3 by |effect| are the last three rows of the construction.
    path = tmp_path / "cells.parquet"
    frame.to_parquet(path)
    top = select_head_cells(path, k=3, layers=list(range(16, 28)), n_model_heads=32)
    assert len(top) == 3
    present = CliRunner().invoke(app, [*base, "--heads", str(path), "--heads-k", "3"])
    assert present.exit_code == 0, present.output
    assert "heads 720" in present.output  # 120 pairs * 2 programs * 3 cells
    assert _total_hours(present.output) < 2

    refused = CliRunner().invoke(app, ["exec-status", "plan", "--models", "qwen3-4b", "--directions", "sideways"])
    assert refused.exit_code != 0


def test_probe_separates_executed_from_not():
    rng = np.random.default_rng(0)
    rows = []
    families = []
    labels = []
    for fam in range(6):
        for label in (0, 1):
            rows.append(rng.normal(loc=3.0 * label, size=4))
            families.append(f"f{fam}")
            labels.append(label)
    fitted = fit_executed_probe(np.stack(rows), np.asarray(labels), families, seed=0, n_boot=50)
    assert fitted["accuracy"] == pytest.approx(1.0)
    assert fitted["interval_ok"] is True
    assert fitted["shuffled_accuracy"] < 0.9


def test_knockout_mask_blocks_only_the_named_head_and_queries():
    mask = torch.zeros(1, 4, 6, 6)
    edited = knockout_mask(mask, query_positions=[2], key_positions=[0, 1], head=1, n_heads=4)
    assert edited[0, 1, 2, 0] < -1e30
    assert edited[0, 1, 2, 1] < -1e30
    assert torch.equal(edited[0, 0], mask[0, 0])
    assert edited[0, 1, 3, 0] == 0
    assert edited[0, 1, 2, 4] == 0


def test_model_pins_and_olmo_stage_spacing():
    expected = {
        "qwen3-4b-base": ("Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539", 36, 32),
        "qwen3-0.6b": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", 28, 16),
        "qwen3-1.7b": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", 28, 16),
        "qwen3-8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", 36, 32),
        "olmo3-7b-base": ("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f", 32, 32),
        "llama3.1-8b-instruct": (
            "meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659", 32, 32,
        ),
    }
    for name, (hf_id, revision, n_layers, n_heads) in expected.items():
        facts = model_facts(name)
        cfg = load_cfg(name)
        assert facts["hf_id"] == hf_id
        assert cfg.revision == revision
        assert PINNED_SHA.match(cfg.revision)
        assert cfg.tokenizer_revision == revision
        assert facts["n_layers"] == n_layers and facts["n_heads"] == n_heads
    raw = yaml.safe_load((ROOT / "configs" / "models" / "olmo3-7b-base.yaml").read_text(encoding="utf-8"))
    pins = raw["pretrain_checkpoints"]
    assert len(pins) == 6
    steps = [int(row["step"]) for row in pins]
    assert steps == sorted(set(steps))
    assert steps[0] == 0 and steps[-1] == 1413814
    assert raw["pretrain_stage_counts"]["stage1"] == 1421
    for row in pins:
        assert PINNED_SHA.match(row["revision"])
        stage_cfg = load_cfg(f"olmo3-7b-base-s1-step{row['step']}")
        assert stage_cfg.revision == row["revision"]
        assert stage_cfg.hf_id == "allenai/Olmo-3-1025-7B"


def test_campaigns_are_e0_and_plan_prints_rupees():
    campaigns = sorted((ROOT / "configs" / "campaigns").glob("exec_status_*.yaml"))
    score = [p for p in campaigns if "mech" not in p.name and "repr" not in p.name]
    assert len(score) == 22  # 16 base/stage campaigns + 6 RLVR step checkpoints
    assert len([p for p in campaigns if "repr" in p.name]) == 3  # follow-up C D3/S1/D5/D6
    for path in score:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        e0.check_campaign(cfg)
        assert cfg["enable_thinking"] is False
        assert cfg["items"]["n"] == 960
        assert cfg["items"]["path"] == "store/exec_status_v3"
        assert cfg["items"].get("filter") in ({}, None)
        assert cfg["requires_freeze"] == "G0-v2"
        assert "--offline" not in path.read_text(encoding="utf-8")
        facts = model_facts(cfg["model"])
        assert facts["hf_id"]
    think = yaml.safe_load((ROOT / "configs/models/olmo3-7b-think.yaml").read_text(encoding="utf-8"))
    rlvr_pins = think["rlvr_checkpoints"]
    assert len(rlvr_pins) == 6
    assert [int(row["step"]) for row in rlvr_pins] == [25, 300, 575, 825, 1100, 1375]
    for row in rlvr_pins:
        assert PINNED_SHA.match(row["revision"])
        stage_cfg = load_cfg(f"olmo3-7b-think-rlvr-{row['branch']}")
        assert stage_cfg.revision == row["revision"]
        assert stage_cfg.hf_id == "allenai/Olmo-3-7B-Think"
    sft = yaml.safe_load((ROOT / "configs/campaigns/exec_status_olmo3-7b-think-sft.yaml").read_text())
    dpo = yaml.safe_load((ROOT / "configs/campaigns/exec_status_olmo3-7b-think-dpo.yaml").read_text())
    rlvr = yaml.safe_load((ROOT / "configs/campaigns/exec_status_olmo3-7b-think.yaml").read_text())
    qwen = yaml.safe_load((ROOT / "configs/campaigns/exec_status_qwen3-4b.yaml").read_text())
    assert sft["prompt_template"] == "dpo" and sft["model"] == "olmo3-7b-think-sft"
    assert dpo.get("prompt_template") in (None, "native") and dpo["model"] == "olmo3-7b-think-dpo"
    assert rlvr["prompt_template"] == "native" and rlvr["model"] == "olmo3-7b-think"
    assert qwen["model"] == "qwen3-4b"
    assert load_cfg("qwen3-4b").revision.startswith("1cfa9a72")
    result = CliRunner().invoke(app, ["exec-status", "plan", "--models", "qwen3-4b"])
    assert result.exit_code == 0, result.output
    assert "Rs" in result.output and "forwards" in result.output
    assert "scripts/run_exec_status_stage1.sh" in result.output
    assert "uv run rc exec-status run" in result.output
    assert "--offline" not in result.output
    switched = CliRunner().invoke(
        app, ["exec-status", "plan", "--models", "qwen3-4b-base", "--model", "qwen3-4b-base"],
    )
    assert switched.exit_code == 0, switched.output
    assert "--model qwen3-4b-base" in switched.output


def test_embedded_pairs_use_v3_families_and_execution(tmp_path: Path):
    from rc.gen.exec_status_v3 import generate_exec_status_v3

    result = generate_exec_status_v3(
        {}, out_dir=tmp_path, n_per_tier=1, seed=11, split="dev", commit="test", single_digit=True,
    )
    assert len(result.records) == 12
    by_pair: dict[str, dict[str, dict]] = {}
    for row in result.records:
        by_pair.setdefault(row["pair_id"], {})[row["pair_role"]] = row
        assert row["item"]["cell"]["family"] in {"R1", "R2", "R3"}
        assert row["v3"]["set"] == "exec_status_v3"
        assert row["v3"]["note_position"] == "before_read"
    for pair in by_pair.values():
        live, dead = pair["live"], pair["dead"]
        assert live["item"]["family_id"] == dead["item"]["family_id"]
        query, value = live["v3"]["query_expr"], live["v3"]["v"]
        assert f"{query} = {value}" in live["item"]["program"]["text"]
        assert f"{query} = {value}" in dead["item"]["program"]["text"]
        live_hit, live_printed = execute(live["item"]["program"]["text"])
        dead_hit, dead_printed = execute(dead["item"]["program"]["text"])
        assert live["item"]["program"]["lines"]["assign"] in live_hit
        assert dead["item"]["program"]["lines"]["assign"] not in dead_hit
        assert live_printed == value and dead_printed == live["v3"]["baseline"]


def test_stage1_runner_downloads_pinned_revisions():
    script = (ROOT / "scripts" / "run_exec_status_stage1.sh").read_text(encoding="utf-8")
    assert "--offline" not in script
    order = "\n".join(
        f"  {name}" for name in (
            "qwen3-4b", "qwen3-4b-base", "olmo3-7b-think-sft", "olmo3-7b-think-dpo",
            "olmo3-7b-think", "olmo3-7b-base", "qwen3-0.6b", "qwen3-1.7b", "qwen3-8b",
            "llama3.1-8b-instruct",
        )
    )
    assert order in script
    assert "STAGE1_DONE" in script and "access denied" in script
    assert "--offline" not in (ROOT / "scripts" / "exec_status_gpu.sh").read_text(encoding="utf-8")


def test_cli_rejects_the_sealed_split(tmp_path: Path):
    result = CliRunner().invoke(
        app,
        ["gen", "exec-status", "--split", "test", "--n-per-tier", "1", "--out", str(tmp_path / "no")],
    )
    assert result.exit_code != 0
    assert "sealed" in result.output.lower() or "test" in result.output.lower()
