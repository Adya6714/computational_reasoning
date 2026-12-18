"""CPU integration against production campaign YAML (no GPU)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rc.cli import app as _cli_app  # noqa: F401
from rc.exp import exec_status as mech
from rc.exp import exec_status_repr as repr_mod
from rc.exp.phase1 import common as c
from rc.exp.phase1 import g2, g2_n1, r1_nl
from rc.exp.phase1 import g2_split as split_mod
from rc.exp.phase1.tiny import qwen3_tiny, write_pair_store
from rc.gen import r1_nl as gen

ROOT = Path(__file__).resolve().parents[1]
V3_CANDIDATES = [
    ROOT / "store" / "exec_status_v3",
    Path("/Users/adya/Projects/cr-exec-status-v3/store/exec_status_v3"),
]


def _load_qwen_cfg(**overrides):
    cfg = c.load_yaml(ROOT / "configs" / "campaigns" / "phase1_qwen.yaml")
    cfg.update(overrides)
    return cfg


def _real_v3() -> Path | None:
    for p in V3_CANDIDATES:
        if (p / "items.jsonl.zst").is_file() or (p / "items.jsonl").is_file():
            return p
    return None


def test_r1nl_campaign_yaml_never_uses_items(tmp_path: Path):
    cfg = _load_qwen_cfg()
    v3 = _real_v3() or (tmp_path / "exec_status_v3")
    if not ((v3 / "items.jsonl.zst").is_file() or (v3 / "items.jsonl").is_file()):
        write_pair_store(v3, n_pairs=4, tiers=("T0", "T2"))
    cfg["items"] = str(v3)
    cfg["exec_items"] = str(v3)
    out = tmp_path / "r1nl"
    assert r1_nl.resolve_r1nl_items_dir(cfg, out) == out / "items"
    with pytest.raises(r1_nl.R1nlDatasetError):
        r1_nl.assert_r1nl_records(mech.load_exec_records(v3))
    n_per = int(cfg["n_per_cell"])
    n_models = len(cfg["models"])
    exp = r1_nl.expected_counts(n_per_cell=n_per, n_models=n_models)
    assert exp["n_items"] == 4800 and exp["n_rows"] == 19200
    result = gen.generate_r1_nl(out=out / "items", n_per_cell=1, seed=int(cfg.get("seed") or gen.DEFAULT_SEED))
    meta = r1_nl.assert_r1nl_records(result.records, n_per_cell=1)
    assert meta["dataset_fingerprint"]
    assert meta["n_records"] == 80


def test_g2_g2n1_full_holdout_counts_and_matched_tiny_e2e(tmp_path: Path):
    cfg = _load_qwen_cfg(max_eval="all", seed=0, device="cpu")
    real = _real_v3()
    if real is not None:
        units = repr_mod.units_from_records(mech.load_exec_records(real), set_name="v3")
        split = split_mod.family_disjoint_status_split(units, seed=0, max_eval=None)
        n_eval = len(split.eval)
        n_train = len(split.train)
        # Production expected rows at 5 layers
        g2_rows = n_eval * 5 * len(g2.DEFAULT_ALPHAS) + n_eval * 5
        g2n1_rows = n_eval * 5 * 4 * len(g2_n1.ALPHAS)
        report = {
            "dataset": str(real),
            "n_units_early": len(units),
            "n_train": n_train,
            "n_eval_full_holdout": n_eval,
            "split_fingerprint": split.split_fingerprint,
            "eval_item_id_fingerprint": split.audit_counts()["eval_item_id_fingerprint"],
            "g2_expected_rows": g2_rows,
            "g2n1_expected_rows_default_sites": g2n1_rows,
            "g2n1_expected_rows_proposed_matched_all": int(g2n1_rows * 1.5),
            "matched_site_default": g2_n1.site_policy_from_cfg(cfg),
            "control_set_default": "legacy",
            "proposed_control_set": "v2",
            "proposed_random_seed_mode": "item",
        }
        assert n_train == 156  # known production seed=0
        assert n_eval == 198
        assert report["eval_item_id_fingerprint"]
    else:
        report = {"dataset": None, "note": "real exec_status_v3 unavailable; skipped production counts"}

    # Tiny matched e2e on a small fixture (not full 198 — too slow on CPU tiny)
    store = tmp_path / "pairs"
    write_pair_store(store, n_pairs=8, tiers=("T0", "T2", "T3"))
    units_f = repr_mod.units_from_records(mech.load_exec_records(store), set_name="v3")
    loaded = qwen3_tiny(n_layers=4, d_model=32, n_heads=4, n_kv=2, seed=2)
    run_cfg = {**cfg, "max_eval": "all", "alphas": [0.0, 1.0], "device": "cpu", "n_fit": 4, "items": str(store), "exec_items": str(store)}
    g2.run_g2(run_cfg, tmp_path / "g2", loaded=loaded, units=units_f, device="cpu")
    g2_n1.run_g2n1(run_cfg, tmp_path / "g2n1", loaded=loaded, units=units_f, device="cpu")
    s2 = json.loads((tmp_path / "g2" / "summary.json").read_text(encoding="utf-8"))
    s2n1 = json.loads((tmp_path / "g2n1" / "summary.json").read_text(encoding="utf-8"))
    assert s2["eval_item_id_fingerprint"] == s2n1["eval_item_id_fingerprint"]
    assert s2["n_eval"] == s2n1["n_eval"]
    assert s2["train_eval_family_overlap"] == 0
    assert s2n1["control_set"] == "legacy"
    report["tiny_n_eval"] = s2["n_eval"]
    report["tiny_split_fingerprint"] = s2["split_fingerprint"]
    (tmp_path / "campaign_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
