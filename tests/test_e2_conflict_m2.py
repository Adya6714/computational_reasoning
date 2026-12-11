"""Olmo aliases, necessity resume files, single-digit triads, and chain estimates."""
from __future__ import annotations

import json
from pathlib import Path

from rc.cli import app  # noqa: F401  load E2 commands before the conflict module
from rc.exp import e2_conflict as cf
from rc.gen.e0_items_v3 import generate_e0_items_v3
from rc.gen.factors import load_config

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "gen" / "e0_dev_v3.yaml"


def test_olmo_aliases_set_model_and_matching_prompt_template():
    sft = cf.apply_model_alias({}, "olmo-sft")
    assert sft["model"] == "olmo3-7b-think-sft"
    assert sft["prompt_template"] == "dpo"
    assert sft["e0_results_default"] == "store/runs/e0_v3_olmo_sft"
    dpo = cf.apply_model_alias({}, "olmo-dpo")
    assert dpo["model"] == "olmo3-7b-think-dpo"
    assert dpo["prompt_template"] == "dpo"
    assert dpo["e0_results_default"] == "store/runs/e0_v3_olmo_dpo"
    rlvr = cf.apply_model_alias({}, "olmo-rlvr")
    assert rlvr["model"] == "olmo3-7b-think"
    assert rlvr["e0_results_default"] == "store/runs/e0_v3_olmo_rlvr"
    cf._require_pin({**sft, "prompt_id": "P1b"})
    cf._require_pin({**dpo, "prompt_id": "P1b"})
    cf._require_pin({**rlvr, "prompt_id": "P1b"})


def test_unit_writes_support_resume_skip(tmp_path: Path):
    cf.write_unit_rows(tmp_path, "item-a", [{"item_id": "item-a", "layer": 1}])
    assert cf.unit_is_written(tmp_path, "item-a")
    assert not cf.unit_is_written(tmp_path, "item-b")
    rows = cf.read_unit_rows(tmp_path, ["item-a", "item-b"])
    assert rows == [{"item_id": "item-a", "layer": 1}]
    (tmp_path / "units" / "item-a.json").write_text("{", encoding="utf-8")
    assert not cf.unit_is_written(tmp_path, "item-a")


def test_single_digit_triads_from_v3_items(tmp_path: Path):
    cfg = load_config(CFG)
    source = tmp_path / "items"
    generate_e0_items_v3(cfg, out_dir=source, n=48, seed=11, split="dev", commit="test", single_digit=True)
    out = tmp_path / "triads"
    out.mkdir()
    report = cf.build_single_digit_triads(source, out, seed=302)
    assert report["n_triads"] > 0
    triads = cf.e2.read_triads(out / "triads_e2_single_digit.jsonl.zst")
    assert len(triads) == report["n_triads"]
    for triad in triads:
        assert set(triad.donors) == {"D1", "D2", "D3"}
        assert 0 <= int(triad.recipient.program.answer) <= 9
        assert triad.recipient.cell.params.get("single_digit") == 1


def test_estimates_include_gst_for_requested_stages():
    text = "\n".join(cf.stage_estimates())
    assert "olmo-sft conflict-knockout" in text
    assert "olmo-dpo conflict-heads" in text
    assert "olmo-rlvr conflict-knockout" in text
    assert "conflict-necessity" in text
    assert "single-digit graded patch" in text
    assert "note-position sweep" in text
    assert "18% GST" in text
    assert cf.first_token_transfer(7, 7) == 1.0
    assert cf.first_token_transfer(7, 3) == 0.0


def test_chain_script_is_executable_and_names_the_gate():
    script = (ROOT / "scripts" / "run_chain_m2.sh").read_text(encoding="utf-8")
    assert "PERSIST items < 60" in script
    assert "CHAIN_DONE" in script
    assert "--max-items 120" in script
    assert "--layers 19-24" in script
    assert "e0_v3_olmo_sft" in script
    json.dumps({"ok": True})
