"""Downstream-v2-fix: E2 thresholds wiring, sealed v2 test name, Olmo shared items."""
from __future__ import annotations

import pytest
import yaml

from rc.analysis import triad_rule
from rc.common.manifest import ROOT
from rc.exp import e2_interchange as e2

CAMPAIGNS = ROOT / "configs" / "campaigns"
V2_THRESHOLDS = "prereg/thresholds_v2_proposed.yaml"


@pytest.mark.parametrize("name", ["e2_dev_sweep.yaml", "e2_dev_sweep_computed.yaml", "e2_test.yaml"])
def test_e2_configs_resolve_v2_thresholds_and_verdict_computes(name):
    cfg = yaml.safe_load((CAMPAIGNS / name).read_text(encoding="utf-8"))
    assert cfg["thresholds_file"] == V2_THRESHOLDS
    assert e2.cfg_thresholds_path(cfg) == V2_THRESHOLDS
    thresholds = triad_rule.load_thresholds(path=e2.cfg_thresholds_path(cfg))
    assert thresholds["max_unmatched_share"] == 0.60
    assert thresholds["min_primary_share"] == 0.30
    labels = ["value"] * 24 + ["instruction"] * 6 + ["binding"] * 4 + ["none"] * 3 + ["unmatched"] * 3
    families = [f"f{i % 8}" for i in range(len(labels))]
    verdict = triad_rule.decide(labels, families, thresholds, teacher_forced=labels, n_boot=200, n_perm=100, seed=0)
    assert verdict["label"] in {"value", "instruction", "binding", "none", "mixed", "unmatched"}
    assert "shares" in verdict


def test_e2_test_opens_v2_sealed_name_and_refuses_legacy():
    cfg = yaml.safe_load((CAMPAIGNS / "e2_test.yaml").read_text(encoding="utf-8"))
    assert cfg["triads_file"] == e2.V2_TEST_TRIADS
    assert e2.require_v2_test_file(cfg) == "short_v2_triads.jsonl.zst"
    with pytest.raises(ValueError, match="refuses"):
        e2.require_v2_test_file({"triads_file": "triads_e2.jsonl.zst"})
    with pytest.raises(ValueError, match="refuses"):
        e2.require_v2_test_file({"triads_file": "triads.jsonl.zst"})
    gen = yaml.safe_load((ROOT / "configs" / "gen" / "tier1_short_v2.yaml").read_text(encoding="utf-8"))
    assert gen["sealed_prefix"] == "short_v2_"


def test_olmo_e0_uses_frozen_g0_v2_items():
    for name in ("olmo_e0_sft.yaml", "olmo_e0_dpo.yaml", "olmo_e0_rlvr.yaml"):
        cfg = yaml.safe_load((CAMPAIGNS / name).read_text(encoding="utf-8"))
        assert cfg["items"]["path"] == "store/e0_dev_v2"
        assert "gen_config" not in cfg
        assert "gen_seed" not in cfg


def test_e4_items_path_is_train_v2():
    cfg = yaml.safe_load((CAMPAIGNS / "e4_qwen.yaml").read_text(encoding="utf-8"))
    assert cfg["items"].endswith("store/train_v2/e4_items.jsonl")
    assert "store/train/e4_items.jsonl" not in cfg["items_gen"]
    assert "store/train_v2/e4_items.jsonl" in cfg["items_gen"]
