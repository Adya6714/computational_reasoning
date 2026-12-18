"""Architecture-faithful SFT≠DPO chat_template + per-transition resume (CPU)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import rc.exp.e2_interchange  # noqa: F401 — break e2_flow ↔ e2_interchange cycle before exec_status
from rc.exp import exec_status as mech
from rc.exp import exec_status_repr as repr_mod
from rc.exp.phase1 import l1
from rc.exp.phase1 import l1_pipeline as pipe
from rc.exp.phase1 import l1_transitions as l1t
from rc.exp.phase1 import tokenizer_align as talign
from rc.exp.phase1.tiny import TinyTok, olmo3_tiny, write_pair_store


def _units(tmp_path: Path, n_pairs: int = 2):
    store = tmp_path / "pairs"
    write_pair_store(store, n_pairs=n_pairs, tiers=("T0", "T2"))
    return repr_mod.units_from_records(mech.load_exec_records(store), set_name="v3")


def _stage_models(*, n_layers: int = 3, d_model: int = 32, n_heads: int = 4):
    """Four named stages; SFT vs DPO differ only in chat_template (same TinyTok vocab)."""
    sft = olmo3_tiny(n_layers=n_layers, d_model=d_model, n_heads=n_heads, seed=1)
    dpo = olmo3_tiny(n_layers=n_layers, d_model=d_model, n_heads=n_heads, seed=2)
    rlvr = olmo3_tiny(n_layers=n_layers, d_model=d_model, n_heads=n_heads, seed=3)
    final = olmo3_tiny(n_layers=n_layers, d_model=d_model, n_heads=n_heads, seed=4)
    # Mutate in place so encode/digit behaviour matches other L1 tiny e2e tests.
    sft.tok.chat_template = "SFT_NATIVE_TEMPLATE_V1"
    sft.tok.name_or_path = "tiny-sft"
    dpo.tok.chat_template = "DPO_NATIVE_TEMPLATE_V1"
    dpo.tok.name_or_path = "tiny-dpo"
    rlvr.tok.chat_template = "DPO_NATIVE_TEMPLATE_V1"
    rlvr.tok.name_or_path = "tiny-rlvr"
    final.tok.chat_template = "DPO_NATIVE_TEMPLATE_V1"
    final.tok.name_or_path = "tiny-final"
    return {
        "olmo3-7b-think-sft": sft,
        "olmo3-7b-think-dpo": dpo,
        "olmo3-7b-think-rlvr-step_0825": rlvr,
        "olmo3-7b-think": final,
    }


def test_core_equal_content_differs_on_chat_template_only():
    sft = TinyTok(chat_template="SFT_TMPL", name_or_path="sft")
    dpo = TinyTok(chat_template="DPO_TMPL", name_or_path="dpo")
    a = talign.tokenizer_content_fingerprint(sft)
    b = talign.tokenizer_content_fingerprint(dpo)
    assert a["core_fingerprint"] == b["core_fingerprint"]
    assert a["content_fingerprint"] != b["content_fingerprint"]
    assert a["components"]["chat_template"] != b["components"]["chat_template"]


def test_native_sft_dpo_mismatch_fails_before_gpu(tmp_path: Path):
    units = _units(tmp_path, n_pairs=2)
    stages = _stage_models()
    sft_tok, dpo_tok = stages["olmo3-7b-think-sft"].tok, stages["olmo3-7b-think-dpo"].tok
    with pytest.raises(pipe.L1PipelineError, match="content fingerprints differ"):
        talign.assert_tokenizers_content_compatible(
            sft_tok, dpo_tok, error_cls=pipe.L1PipelineError, mode="native"
        )
    native = talign.compare_alignment_units(sft_tok, dpo_tok, units)
    assert native["aligned"] is False
    assert native["mismatches"]["prompt_token_ids"] == len(units)


def test_common_template_mode_aligns_sft_dpo(tmp_path: Path):
    units = _units(tmp_path, n_pairs=2)
    stages = _stage_models()
    sft_tok, dpo_tok = stages["olmo3-7b-think-sft"].tok, stages["olmo3-7b-think-dpo"].tok
    common = str(dpo_tok.chat_template)
    compat = talign.assert_tokenizers_content_compatible(
        sft_tok,
        dpo_tok,
        error_cls=pipe.L1PipelineError,
        mode="common_template",
        common_template=common,
    )
    assert compat["mode"] == "common_template"
    assert compat["original_donor_template_fp"] != compat["original_recip_template_fp"]
    assert compat["effective_template_fp"] == talign._sha256_text(common)
    aligned = talign.compare_alignment_units(sft_tok, dpo_tok, units, chat_template=common)
    assert aligned["aligned"] is True
    assert all(v == 0 for v in aligned["mismatches"].values())


def test_preflight_selects_common_template_for_sft_dpo(tmp_path: Path):
    units = _units(tmp_path, n_pairs=1)
    stages = _stage_models()
    report = l1t.preflight_transition_alignment(
        "olmo3-7b-think-sft",
        "olmo3-7b-think-dpo",
        units,
        cfg={"sft_dpo_common_template": True},
        donor_tok=stages["olmo3-7b-think-sft"].tok,
        recip_tok=stages["olmo3-7b-think-dpo"].tok,
    )
    assert report["selected_mode"] == "common_template"
    assert report["native"]["compatible"] is False
    assert report["proposed_common_template"]["compatible"] is True
    assert report["selected_compatible"] is True


def test_interrupted_transition_resumes(tmp_path: Path):
    """First transition persists; resume skips it and completes remaining."""
    units = _units(tmp_path, n_pairs=2)
    stages = _stage_models()
    out = tmp_path / "l1_resume"
    # Seed a completed DPO→RLVR transition artifact (as if GPU finished then crashed).
    fake_rows = [
        {
            "arm": "assign_resid",
            "item_id": str(u.item_id),
            "layer": 0,
            "src": "olmo3-7b-think-dpo",
            "dst": "olmo3-7b-think-rlvr-step_0825",
            "effect": 0.0,
        }
        for u in units
    ]
    l1t.write_transition_rows(
        out,
        "olmo3-7b-think-dpo",
        "olmo3-7b-think-rlvr-step_0825",
        fake_rows,
        meta={"alignment_mode": "native", "n_units": len(units), "n_resid_layers": 0},
    )
    assert l1t.transition_complete(out, "olmo3-7b-think-dpo", "olmo3-7b-think-rlvr-step_0825")

    dead_units = [u for u in units if u.pair_role == "dead"]
    f5_rows = []
    for i, u in enumerate(dead_units):
        f5_rows.append(
            {
                "pair_id": u.pair_id,
                "family_id": u.family_id,
                "tier": u.tier,
                "SFT": 0,
                "DPO": 1 if i % 2 == 0 else 0,
                "final": 0,
                "hq": 0,
                "template": "R1",
                "consumer": "SNAPSHOT",
                "alias": "copy",
            }
        )
    f5p = tmp_path / "f5.csv"
    pd.DataFrame(f5_rows).to_csv(f5p, index=False)

    result = l1.run_l1(
        {
            "n_pairs": 2,
            "device": "cpu",
            "top_k": 2,
            "f5_trajectories": str(f5p),
            "sft_dpo_common_template": True,
            "resume_transitions": True,
            "patch_layers": [0, 2],
        },
        out,
        resume=True,
        device="cpu",
        loaded_by_stage=stages,
        units=units,
    )
    assert "result" in result
    trans = {t["slug"]: t for t in result["result"]["transitions"]}
    assert trans["dpo_to_rlvr0825"]["status"] == "resumed"
    assert (out / "transitions" / "dpo_to_final" / "rows.parquet").is_file()
    assert (out / "transitions" / "sft_to_dpo" / "rows.parquet").is_file()
    assert (out / "SHA256SUMS").is_file()
    # D5 kept separate from intervention transition parquets
    assert (out / "d5" / "rows.parquet").is_file()


def test_coverage_constants():
    assert l1t.N_INTERVENTION_ROWS_PER_TRANSITION == 10880
    assert l1t.N_INTERVENTION_ROWS_ALL == 32640
    assert l1t.expected_intervention_rows(n_units=640, n_resid_layers=16) == 10880
