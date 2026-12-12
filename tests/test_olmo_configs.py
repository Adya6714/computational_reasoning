"""Olmo 3 7B Think stage configs, tokenizer CPU checks, site mapping, developmental analysis."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from rc.analysis import developmental as dev
from rc.run import model

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "configs" / "models"
CAMPAIGNS = ROOT / "configs" / "campaigns"


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(p) for p in str(text).split(".")[:3])

OLMO_YAMLS = (
    "olmo3-7b-think-sft.yaml",
    "olmo3-7b-think-dpo.yaml",
    "olmo3-7b-think.yaml",
)
EXPECTED = {
    "olmo3-7b-think-sft": {
        "hf_id": "allenai/Olmo-3-7B-Think-SFT",
        "stage": "sft",
        "revision": "6ff857587e040d6d523a3d5f3a56e918f5401d66",
        "tokenizer_revision": "6ff857587e040d6d523a3d5f3a56e918f5401d66",
    },
    "olmo3-7b-think-dpo": {
        "hf_id": "allenai/Olmo-3-7B-Think-DPO",
        "stage": "dpo",
        "revision": "7b18bf927b430ff06376fdfa5610eb3b1b6a5c38",
        "tokenizer_revision": "7b18bf927b430ff06376fdfa5610eb3b1b6a5c38",
    },
    "olmo3-7b-think": {
        "hf_id": "allenai/Olmo-3-7B-Think",
        "stage": "rlvr",
        "revision": "d97e442d7cc678210054dbcc9b440894d62c89a4",
        "tokenizer_revision": "d97e442d7cc678210054dbcc9b440894d62c89a4",
    },
}


def _load_yaml(name: str) -> dict:
    return yaml.safe_load((MODELS / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("fname", OLMO_YAMLS)
def test_olmo_model_yaml_fields(fname):
    cfg = _load_yaml(fname)
    exp = EXPECTED[cfg["name"]]
    assert cfg["hf_id"] == exp["hf_id"]
    assert cfg["revision"] == exp["revision"]
    assert cfg["tokenizer_revision"] == exp["tokenizer_revision"]
    assert len(cfg["revision"]) == 40 and len(cfg["tokenizer_revision"]) == 40
    assert model.PINNED_SHA.match(str(cfg["revision"]))
    assert cfg["stage"] == exp["stage"]
    assert cfg["family"] == "olmo3"
    assert cfg["n_layers"] == 32 and cfg["hidden_size"] == 4096
    assert cfg["layers_path"] == "model.layers"
    assert _version_tuple(cfg["min_transformers"]) >= (4, 57, 0)
    assert cfg["digit_tokenization"] == "whole_integer_bpe"


def test_installed_transformers_meets_olmo_minimum():
    import transformers

    assert _version_tuple(transformers.__version__) >= (4, 57, 0)


@pytest.mark.parametrize("name", list(EXPECTED))
def test_olmo_weight_revision_is_pinned(name):
    """Weight revisions are 40-char shas (pinned at first GPU load); load_cfg accepts them."""
    cfg = model.load_cfg(name)
    assert model.PINNED_SHA.match(str(cfg.revision))
    assert cfg.revision == EXPECTED[name]["revision"]


@pytest.mark.gpu
@pytest.mark.parametrize("name", list(EXPECTED))
def test_olmo_weight_loading_gpu(name):
    """Full weight load on GPU at the pinned revision."""
    cfg = model.load_cfg(name)
    assert model.PINNED_SHA.match(str(cfg.revision))
    loaded = model.load(cfg)
    assert loaded.n_layers == 32 and loaded.d_model == 4096
    assert len(loaded.layers) == 32


@pytest.fixture(scope="module")
def olmo_tok():
    """Olmo Think tokenizer from the local HF cache (tokenizer only; no weights)."""
    from transformers import AutoTokenizer

    path = MODELS / "olmo3-7b-think.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        return AutoTokenizer.from_pretrained(
            cfg["hf_id"], revision=cfg["tokenizer_revision"], local_files_only=True
        )
    except OSError as e:
        pytest.skip(f"Olmo tokenizer not in local cache: {e}")


@pytest.mark.parametrize("number,n_tokens", [("7", 1), ("40", 1), ("75", 1), ("100", 1), ("225", 1)])
def test_olmo_digits_are_whole_integer_tokens(olmo_tok, number, n_tokens):
    """Documented digit behaviour: whole integers, not one token per digit (unlike Qwen3)."""
    ids = olmo_tok(number, add_special_tokens=False)["input_ids"]
    assert len(ids) == n_tokens
    assert olmo_tok.decode(ids).strip() == number


def test_olmo_reference_triad_aligns(olmo_tok):
    from rc.gen.align import check_alignment
    from rc.gen.render import render_program
    from rc.gen.schema import FactorCell

    reference = {
        "family": "R1", "template_id": "R1.alias_chain_fn", "start": 40, "target": "B", "inc": 15,
        "alias": "alias", "consumer": "FRESH", "note": "stale_wrong", "note_value": 32, "dose": 2,
        "value_form": "computed", "distractors": 5, "alias_hops": 2, "via_call": True, "operator": "v*3",
        "names_pool": "dev", "keys": ("A", "B", "C"),
    }
    cases = {
        "recipient": {"start": 40, "target": "B", "inc": 15},
        "D1": {"start": 50, "target": "A", "inc": 25},
        "D2": {"start": 53, "target": "A", "inc": 22},
        "D3": {"start": 44, "target": "A", "inc": 25},
    }
    programs = {n: render_program(FactorCell(**{**reference, **change})) for n, change in cases.items()}
    result = check_alignment(olmo_tok, programs["recipient"], {d: programs[d] for d in ("D1", "D2", "D3")})
    assert result.ok and result.reason is None


def test_olmo_step2_align_rejection_rate_is_zero_on_probe(olmo_tok, tmp_path):
    """Step-2 alignment passes on Olmo: align rejections are 0 on a small generate_items probe."""
    from rc.gen.items import generate_items

    cfg = yaml.safe_load((ROOT / "configs" / "gen" / "tier1.yaml").read_text(encoding="utf-8"))
    rev = _load_yaml("olmo3-7b-think.yaml")["tokenizer_revision"]
    gen = generate_items(
        cfg, "dev", tok=olmo_tok, out_dir=tmp_path, n_families=6, per_family=2, seed=1,
        commit="olmo-probe", traces=False, tokenizer_revision=rev,
    )
    assert len(gen.triads) == 12
    align = sum(gen.stats.reasons[t].get("align", 0) for t in gen.stats.attempts)
    assert align == 0
    # Collision-only rejections are allowed; record the rate for the handoff.
    for row in gen.stats.table():
        assert row["align"] == 0


def test_campaign_yamls_exist_and_name_olmo_models():
    for path, model_name in (
        (CAMPAIGNS / "olmo_e0_sft.yaml", "olmo3-7b-think-sft"),
        (CAMPAIGNS / "olmo_e0_dpo.yaml", "olmo3-7b-think-dpo"),
        (CAMPAIGNS / "olmo_e0_rlvr.yaml", "olmo3-7b-think"),
        (CAMPAIGNS / "olmo_e2_dev.yaml", "olmo3-7b-think"),
    ):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert cfg["model"] == model_name
        block = cfg.get("budget") or cfg.get("cost") or {}
        assert "dry_run_hours" in block
        assert "dry_run_rupees_with_gst" in block


def test_e2_site_mapping_relative_depth_and_sweep():
    mapped = dev.map_site_layer(18, 36, 32)  # Qwen mid -> Olmo
    assert mapped["relative_depth"] == pytest.approx(0.5)
    assert mapped["target_layer"] == 16
    assert mapped["used_fallback"] is False
    assert dev.local_sweep(16, 32) == [14, 15, 16, 17, 18]

    fb = dev.map_site_layer(None, 36, 32, fallback_relative_depth=0.5)
    assert fb["used_fallback"] is True and fb["target_layer"] == 16

    edge = dev.map_site_layer(0, 36, 32)
    assert edge["target_layer"] == 0
    assert dev.local_sweep(0, 32) == [0, 1, 2]


def test_e2_campaign_site_mapping_block():
    cfg = yaml.safe_load((CAMPAIGNS / "olmo_e2_dev.yaml").read_text(encoding="utf-8"))
    sm = cfg["site_mapping"]
    center = dev.map_site_layer(
        sm["source_layer"], sm["source_n_layers"], sm["target_n_layers"],
        fallback_relative_depth=sm["fallback_relative_depth"],
    )["target_layer"]
    layers = dev.local_sweep(center, sm["target_n_layers"], sm["local_sweep_offsets"])
    assert layers == [14, 15, 16, 17, 18]


def test_developmental_e0_e1_e2_and_ordering():
    e0_rows = [
        {"checkpoint": "sft", "attempted": 10, "clean_correct": 7, "persist": 2, "justified_update": 2,
         "other_integer": 1, "format_failure": 0},
        {"checkpoint": "dpo", "attempted": 10, "clean_correct": 8, "persist": 2, "justified_update": 3,
         "other_integer": 0, "format_failure": 0},
        {"checkpoint": "rlvr", "attempted": 10, "clean_correct": 8, "persist": 1, "justified_update": 4,
         "other_integer": 0, "format_failure": 0},
    ]
    rates = dev.e0_rates_by_checkpoint(e0_rows)
    assert rates["sft"]["clean_acc"] == pytest.approx(0.7)
    assert rates["rlvr"]["persist_rate"] == pytest.approx(0.1)

    e1_rows = [
        {"checkpoint": ck, "family": f"f{i}", "accuracy": acc}
        for i in range(6)
        for ck, acc in (("sft", 0.3), ("dpo", 0.6), ("rlvr", 0.7))
    ]
    e1 = dev.e1_accuracy_by_checkpoint(e1_rows, n_boot=200, seed=0)
    assert e1["dpo"]["estimate"] == pytest.approx(0.6)
    assert e1["dpo"]["interval_ok"] is True

    e2_rows = [
        {"checkpoint": ck, "family": f"f{i}", "label": lab}
        for i in range(6)
        for ck, lab in (("sft", "none"), ("dpo", "none"), ("rlvr", "value"))
    ]
    e2 = dev.e2_labels_by_checkpoint(e2_rows)
    assert e2["rlvr"]["shares"]["value"] == pytest.approx(1.0)
    assert e2["sft"]["shares"]["none"] == pytest.approx(1.0)

    # Readability crosses at DPO (index 1); use crosses at RLVR (index 2) => lag 1.
    e1_fam = {f"f{i}": {"sft": 0.3, "dpo": 0.6, "rlvr": 0.7} for i in range(6)}
    e2_fam = {f"f{i}": {"sft": 0.1, "dpo": 0.1, "rlvr": 0.4} for i in range(6)}
    order = dev.readability_before_use(e1_fam, e2_fam, e1_threshold=0.5, e2_threshold=0.25, n_boot=200, seed=0)
    assert order["estimate"] == pytest.approx(1.0)
    assert order["share_readability_first"] == pytest.approx(1.0)
    assert order["interval_ok"] is True


def test_dry_run_cost_hours_and_rupees():
    cost = dev.dry_run_cost()
    assert cost["total_hours"] == pytest.approx(15.0)
    assert cost["rupees_before_gst"] == pytest.approx(15.0 * 84.0)
    assert cost["rupees_with_gst"] == pytest.approx(15.0 * 84.0 * 1.18)
    assert cost["gpu"] == "A100-40GB"


def test_prereg_developmental_is_proposed():
    text = (ROOT / "prereg" / "developmental.md").read_text(encoding="utf-8")
    assert "status: proposed" in text
    assert "PI prediction" in text
    assert "empty" in text.lower() or "(empty" in text
