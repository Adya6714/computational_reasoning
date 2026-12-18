"""Append-only / skip-complete resume for E4, E5, repr, and the E2 TEST-ONLY filter gate."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from rc.common.resume import (
    append_jsonl,
    e4_run_complete,
    filter_pending_rows,
    read_jsonl_ids,
    write_e4_metrics,
)
from rc.exp import e2_interchange as e2
from rc.exp import e4_train as e4

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "configs" / "campaigns" / "e4_smoke.yaml"
PYTHIA = "EleutherAI/pythia-70m-deduped"
PYTHIA_REV = "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"


def pythia_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(PYTHIA, "config.json", revision=PYTHIA_REV), str)


needs_pythia = pytest.mark.skipif(not pythia_cached(), reason="Pythia-70M not in the local Hugging Face cache")


def test_jsonl_append_only_no_duplicates(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [{"unit_id": "a", "v": 1}, {"unit_id": "b", "v": 2}, {"unit_id": "a", "v": 3}]
    first = filter_pending_rows(rows, set())
    append_jsonl(path, first)
    done = read_jsonl_ids(path)
    assert done == {"a", "b"}
    second = filter_pending_rows(rows, done)
    assert second == []
    append_jsonl(path, second)
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    ids = [json.loads(ln)["unit_id"] for ln in lines]
    assert ids == ["a", "b"]


def test_e2_filter_bypass_requires_preflight_experiment():
    with pytest.raises(ValueError, match="recipient-filter bypass refused"):
        e2.resolve_filter_recipients({"filter_recipients": False, "experiment": "e2"})
    with pytest.raises(ValueError, match="recipient-filter bypass refused"):
        e2.resolve_filter_recipients({
            "filter_recipients": False,
            "experiment": e2.PREFLIGHT_EXPERIMENT,
            "test_only": {"bypass_recipient_filter": False},
        })
    with pytest.raises(ValueError, match="recipient-filter bypass refused"):
        e2.merge_config({"filter_recipients": False, "experiment": "e2"})
    logs: list[str] = []
    assert e2.resolve_filter_recipients({
        "filter_recipients": False,
        "experiment": e2.PREFLIGHT_EXPERIMENT,
        "test_only": {"bypass_recipient_filter": True},
    }, log=logs.append) is False
    assert any("TEST-ONLY" in line for line in logs)
    assert e2.resolve_filter_recipients({"filter_recipients": True, "experiment": "e2"}) is True


@needs_pythia
def test_e4_kill_and_rerun_identical_metrics(tmp_path):
    """Simulate kill mid-run then resume; a second full pass skips complete runs with identical metrics."""
    base_cfg = e4.resolve_config(yaml.safe_load(SMOKE.read_text(encoding="utf-8")))
    cfg = copy.deepcopy(base_cfg)
    cfg["data_arms"] = ["BIND"]
    cfg["module_arms"] = ["FULL"]
    cfg["seeds"] = [0]
    cfg["train"]["max_steps"] = 4
    cfg["train"]["batch_size"] = 4
    cfg["checkpoint_fractions"] = [0.0, 0.5, 1.0]
    cfg["gate"]["min_parse_rate"] = 0.0  # Pythia cannot parse; do not fail the gate for plumbing

    out = tmp_path / "e4"
    loaded = e4._load_base(cfg)
    plan = e4.plan_for(loaded, cfg, arms=["FULL"])["FULL"]
    rows = e4.build_arm(cfg["items"], "BIND", loaded.tok, seed=0)
    # Partial run: stop after writing the mid checkpoint by training then deleting metrics.
    model, rec = e4.train_run(
        loaded, rows, plan, cfg["train"], cfg["checkpoint_fractions"], out / "runs" / "BIND-FULL-s0",
        seed=0, dropout=float(cfg["lora"]["dropout"]), echo=lambda _s: None, resume=False,
    )
    assert len(rec["checkpoints"]) >= 2
    # Drop the final checkpoint + metrics to simulate a kill after the mid step.
    run_dir = out / "runs" / "BIND-FULL-s0"
    final = rec["checkpoints"][-1]
    import shutil

    shutil.rmtree(final["path"])
    ckpts = [c for c in rec["checkpoints"] if c["step"] != final["step"]]
    (run_dir / "checkpoints.json").write_text(json.dumps(ckpts, indent=2) + "\n", encoding="utf-8")
    assert not e4_run_complete(run_dir)

    # Resume from the latest remaining checkpoint.
    loaded2 = e4._load_base(cfg)
    _, rec2 = e4.train_run(
        loaded2, rows, plan, cfg["train"], cfg["checkpoint_fractions"], run_dir,
        seed=0, dropout=float(cfg["lora"]["dropout"]), echo=lambda _s: None, resume=True,
    )
    assert rec2.get("resumed_from_step", 0) > 0
    write_e4_metrics(run_dir, {**rec2, "name": "BIND-FULL-s0", "gate": {"passed": True},
                               "eval": {"n": 1, "parse_rate": 0.0, "accuracy": 0.0}})
    assert e4_run_complete(run_dir)
    metrics1 = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

    # Second pass via campaign skip: identical metrics, no extra checkpoint dirs.
    before_dirs = sorted(p.name for p in (run_dir / "checkpoints").iterdir() if p.is_dir())
    summary = e4.run_campaign(cfg, out, echo=lambda _s: None)
    assert summary["skipped_complete"] == 1
    metrics2 = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics2 == metrics1
    after_dirs = sorted(p.name for p in (run_dir / "checkpoints").iterdir() if p.is_dir())
    assert after_dirs == before_dirs
    del model


@needs_pythia
def test_e5_kill_and_rerun_no_duplicate_checkpoint_json(tmp_path):
    from rc.exp import e5_attrib as e5
    from rc.run import model as run_model
    from tests.e5_common import tiny_lora_run

    e4_out = tmp_path / "e4"
    tiny_lora_run(e4_out, run_model.load("pythia-70m-deduped", local_files_only=True), steps=(0, 2), scale=0.05)
    cfg = e5.resolve_config({
        "model": "pythia-70m-deduped", "device": "cpu", "local_files_only": True,
        "e4_out": str(e4_out), "module_arms": ["FULL"],
        "triads": str(ROOT / "configs" / "campaigns" / "e5_smoke_triads.jsonl"),
        "site": {"layer": 1, "kind": "resid", "position": "pos_read"},
        "max_new_tokens": 3, "free_generation": False,
        "stitch": {"modes": ["single"], "groups": ["all"], "fractions": [1.0]},
        "check_tuned": False,
    })
    out = tmp_path / "e5"
    e5.run_campaign(cfg, out, base_dir=ROOT, echo=lambda _s: None,
                    base=run_model.load("pythia-70m-deduped", local_files_only=True))
    paths = sorted(out.glob("checkpoints/**/*.json"))
    assert paths
    contents = {p: p.read_text(encoding="utf-8") for p in paths}
    summary1 = json.loads((out / "summary.json").read_text(encoding="utf-8"))

    # Kill-and-rerun: every unit id already on disk is skipped; files unchanged.
    summary2 = e5.run_campaign(cfg, out, base_dir=ROOT, echo=lambda _s: None,
                               base=run_model.load("pythia-70m-deduped", local_files_only=True))
    assert summary2["skipped_complete"] == len(paths)
    assert summary2["checkpoints"] == summary1["checkpoints"] or len(summary2["checkpoints"]) == len(summary1["checkpoints"])
    for p, text in contents.items():
        assert p.read_text(encoding="utf-8") == text
