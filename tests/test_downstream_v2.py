"""Downstream-v2 lane: P1b positions, G0-v2 triad grid, E4 P1b render, configs."""
from __future__ import annotations

import pytest
import yaml

from rc.common.manifest import ROOT
from rc.exp import e2_interchange as e2
from rc.exp import e4_train as e4
from rc.gen.align import load_tokenizer
from rc.gen.items import generate_items, value_forms_for_family
from rc.gen.render import git_commit

CAMPAIGNS = ROOT / "configs" / "campaigns"
GEN = ROOT / "configs" / "gen"


@pytest.fixture(scope="module")
def qwen_tok():
    try:
        return load_tokenizer(local_only=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"pinned Qwen3-4B tokenizer not in local cache: {exc}")


@pytest.fixture(scope="module")
def v2_cfg():
    return yaml.safe_load((GEN / "tier1_short_v2.yaml").read_text(encoding="utf-8"))


def test_tier1_short_v2_matches_g0_regime(v2_cfg):
    assert v2_cfg["program_lines"] == [[10, 15], [23, 30]]
    assert v2_cfg["distractors"] == [0, 1]
    assert v2_cfg["dose"] == [1, 1]
    assert v2_cfg["value_form"] == {"written": 1.0}
    assert v2_cfg["balanced_value_forms"] is False
    assert v2_cfg["prompt_id"] == "P1b"


def test_value_forms_for_family_respects_balanced_off(v2_cfg):
    import random

    forms = value_forms_for_family(v2_cfg, 10, random.Random(0))
    assert forms == ["written"] * 10
    balanced = dict(v2_cfg)
    balanced["balanced_value_forms"] = True
    mixed = value_forms_for_family(balanced, 10, random.Random(0))
    assert abs(mixed.count("written") - mixed.count("computed")) <= 1


def test_qwen_campaigns_use_p1b():
    for name in (
        "e2_dev_sweep.yaml",
        "e2_test.yaml",
        "e4_qwen.yaml",
        "e5_attrib.yaml",
        "repr_qwen3_4b.yaml",
        "e0_laneb_computed.yaml",
        "olmo_e0_sft.yaml",
        "olmo_e0_dpo.yaml",
        "olmo_e0_rlvr.yaml",
    ):
        cfg = yaml.safe_load((CAMPAIGNS / name).read_text(encoding="utf-8"))
        assert cfg["prompt_id"] == "P1b", name


def test_repr_e0_runs_points_at_v2_cache():
    cfg = yaml.safe_load((CAMPAIGNS / "repr_qwen3_4b.yaml").read_text(encoding="utf-8"))
    assert cfg["e0_runs"] == "store/runs/e0_round1_v2_cache"


def test_olmo_e0_g0_v2_cells():
    for name, freeze in (
        ("olmo_e0_sft.yaml", "OLMO-E0"),
        ("olmo_e0_dpo.yaml", "OLMO-E0"),
        ("olmo_e0_rlvr.yaml", "OLMO-E0"),
    ):
        cfg = yaml.safe_load((CAMPAIGNS / name).read_text(encoding="utf-8"))
        assert cfg["requires_freeze"] == freeze
        assert cfg["items"]["filter"]["value_form"] == ["written"]
        assert cfg["items"]["filter"]["distractors"] == [0, 1]
        assert cfg["prompt_id"] == "P1b"


def test_laneb_computed_campaign():
    cfg = yaml.safe_load((CAMPAIGNS / "e0_laneb_computed.yaml").read_text(encoding="utf-8"))
    assert cfg["requires_freeze"] == "LANEB-E0"
    assert cfg["items"]["filter"]["value_form"] == ["computed"]
    assert cfg["seed"] == 202
    g = yaml.safe_load((GEN / "e0_laneb_computed.yaml").read_text(encoding="utf-8"))
    assert g["value_forms"] == ["computed"]
    assert g["doses"] == [1]


def test_thresholds_v2_proposed_not_editing_frozen():
    proposed = yaml.safe_load((ROOT / "prereg" / "thresholds_v2_proposed.yaml").read_text(encoding="utf-8"))
    frozen = yaml.safe_load((ROOT / "prereg" / "thresholds.yaml").read_text(encoding="utf-8"))
    assert proposed["status"] == "proposed"
    assert proposed["triad_rule"]["max_unmatched_share"] == 0.60
    assert proposed["triad_rule"]["min_primary_share"] == 0.30
    assert proposed["triad_rule"]["min_teacher_forced_agreement"] == 0.80
    assert proposed["tau"] is None
    assert frozen["triad_rule"]["max_unmatched_share"] is None


def test_p1b_positions_on_50_generated_triads(qwen_tok, v2_cfg, tmp_path):
    """Positions resolve under P1b for 50 accepted triads from the G0-v2 grid."""
    from rc.run.prompts import PREFILL, PROMPT_ID_P1B

    result = generate_items(
        v2_cfg, "dev", tok=qwen_tok, out_dir=tmp_path, n_families=40, per_family=3,
        seed=7, commit=git_commit(), traces=False,
    )
    assert len(result.triads) >= 50, f"only {len(result.triads)} triads accepted"
    from rc.run.prompts import render as render_prompt

    for built in result.triads[:50]:
        triad = built.triad
        ids, pos = e2.program_positions(qwen_tok, triad.recipient.program, prompt_id=PROMPT_ID_P1B)
        assert "pos_read" in pos and "pos_update" in pos and "pos_pre_answer" in pos
        assert pos["pos_pre_answer"] == len(ids) - 1
        text = render_prompt(qwen_tok, triad.recipient.program.text, prompt_id=PROMPT_ID_P1B)
        assert text.endswith(PREFILL)
        assert 0 <= pos["pos_read"] < len(ids)
        assert 0 <= pos["pos_update"] < len(ids)


def test_e4_p1b_bind_shuf_neutral_length_match_and_parse():
    """Pythia/CPU: P1b clean/cue prompts, BIND/SHUF/NEUTRAL length match, answer after Answer:."""
    from huggingface_hub import try_to_load_from_cache

    from rc.run import model as run_model
    from rc.run import prompts

    pythia = "EleutherAI/pythia-70m-deduped"
    rev = "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"
    if not isinstance(try_to_load_from_cache(pythia, "config.json", revision=rev), str):
        pytest.skip("Pythia-70M not in local HF cache")
    loaded = run_model.load(run_model.load_cfg("pythia-70m-deduped", device="cpu"), local_files_only=True)
    items = [
        {
            "id": "e4-v2-1",
            "context": 'inv = {"A": 40, "B": 55, "C": 12}\nbox = inv\nbox["B"] = 70\nv = inv["A"]\nprint(v)',
            "question": "What does this program print? Reply with the integer only.",
            "answer": " 40",
            "options": ["40", "55", "70"],
            "entity": "A",
            "entities": ["A", "B", "C"],
        },
        {
            "id": "e4-v2-2",
            "context": 'inv = {"A": 21, "B": 33, "C": 14}\nbox = inv\nbox["A"] = 90\nv = inv["B"]\nprint(v)',
            "question": "What does this program print? Reply with the integer only.",
            "answer": " 33",
            "options": ["21", "33", "90"],
            "entity": "B",
            "entities": ["A", "B", "C"],
        },
    ]
    clean = e4.render_clean(items[0], tok=loaded.tok, prompt_id="P1b")
    assert clean.endswith(prompts.PREFILL)
    assert prompts.PREFILL in clean
    bind = e4.build_arm(items, "BIND", loaded.tok, seed=0, prompt_id="P1b")
    shuf = e4.build_arm(items, "SHUF", loaded.tok, seed=0, prompt_id="P1b")
    neut = e4.build_arm(items, "NEUTRAL", loaded.tok, seed=0, prompt_id="P1b")
    for b, n in zip(bind, neut):
        assert len(e4._encode(loaded.tok, b["prompt"])) == len(e4._encode(loaded.tok, n["prompt"]))
        assert b["prompt"].endswith(prompts.PREFILL)
        assert n["cue"].startswith("[CUE: none")
        assert b["cue_correct"] is True
    assert all(s["prompt"].endswith(prompts.PREFILL) for s in shuf)
    # Training target is the answer continuation after Answer: (not including the prefill).
    assert bind[0]["answer"].strip() == "40"
    assert prompts.PREFILL not in bind[0]["answer"]
    # Shapes: prompt token lengths positive and NEUTRAL matched.
    lens = [len(e4._encode(loaded.tok, r["prompt"])) for r in bind + neut]
    assert all(L > 10 for L in lens)
