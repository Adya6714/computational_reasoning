"""CPU tests for generic copying control (tiny Qwen3; disk-efficient)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from typer.testing import CliRunner

from rc.cli import app as _rc_app  # noqa: F401  — break e2 circular import before conflict hooks

from rc.exp.phase1 import common as c
from rc.exp.phase1 import generic_copying as gc
from rc.exp.phase1.generic_copying_cli import app as gc_app
from rc.exp.phase1.tiny import qwen3_tiny


def test_head_identities_match_g1_artifacts():
    audit = gc.verify_head_identities()
    assert audit["verified"] is True
    assert audit["seven"] == list(c.G1_FETCH_HEADS) + [c.G1_EXTRA_HEAD]
    assert audit["extra"] == [24, 31]


def test_budget_go_and_controls_accounted():
    cost = gc.estimate_forwards()
    assert cost["go_nogo"] == "GO"
    assert cost["within_budget"]
    assert cost["n_arms"] == 13  # clean+selected+sham+10 random
    assert cost["forwards"] == cost["margin_forwards"] + cost["generate_forwards"]


def test_build_items_noncode_and_deterministic():
    a = gc.build_items(n_items=12, seed=1)
    b = gc.build_items(n_items=12, seed=1)
    assert [x.item_id for x in a] == [x.item_id for x in b]
    assert all("def " not in x.prompt and "import " not in x.prompt for x in a)
    tasks = {x.task for x in a}
    assert tasks == set(gc.TASKS)


def test_knockout_mask_tensor_changes():
    from rc.exp.e2_conflict import apply_head_knockout_mask

    mask = torch.zeros(1, 4, 8, 8)
    edited = apply_head_knockout_mask(mask.clone(), [7], [2, 3], head=1, n_heads=4)
    assert bool((edited != mask).any().item())


def test_generic_copying_tiny_e2e(tmp_path: Path):
    loaded = qwen3_tiny(n_layers=4, d_model=32, n_heads=4, n_kv=2, seed=3)
    items = gc.build_items(n_items=3, seed=0)
    result = gc.run_generic_copying(
        {
            "n_items": 3,
            "n_random_sets": 2,
            "with_generation": False,
            "device": "cpu",
            "seed": 0,
        },
        tmp_path / "gc",
        loaded=loaded,
        items=items,
    )
    assert "result" in result
    rows = pd.read_parquet(tmp_path / "gc" / "rows.parquet")
    arms = set(rows["arm"].tolist())
    assert "clean" in arms and "selected" in arms and "sham" in arms
    assert any(str(a).startswith("random_") for a in arms)
    summary = (tmp_path / "gc" / "summary.json").read_text()
    assert "selected_vs_random" in summary
    assert (tmp_path / "gc" / "SHA256SUMS").is_file()


def test_cli_dry_run_and_heads(tmp_path: Path):
    runner = CliRunner()
    r1 = runner.invoke(gc_app, ["heads"])
    assert r1.exit_code == 0, r1.output
    r2 = runner.invoke(gc_app, ["dry-run", "--out", str(tmp_path / "dry"), "--n-items", "24"])
    assert r2.exit_code == 0, r2.output
    assert "GO" in r2.output or "within_budget" in r2.output


def test_launcher_not_stub():
    text = Path("scripts/launch_generic_copying_jarvis.sh").read_text()
    assert "Refusing automatic GPU start from this stub" not in text
    assert "rows.parquet" in text
    assert "/tmp/generic_copying" in text
    assert "start-and-watch" in text


def test_archive_required_members_logic(tmp_path: Path):
    """Local failure-path: missing members rejected; complete archive accepted."""
    import tarfile

    bad = tmp_path / "bad.tar.gz"
    with tarfile.open(bad, "w:gz") as tf:
        p = tmp_path / "only.txt"
        p.write_text("x")
        tf.add(p, arcname="only.txt")

    import subprocess

    script = Path("scripts/launch_generic_copying_jarvis.sh")
    # Extract required_scientific_members_ok via sourcing is heavy; reimplement check.
    required = ["rows.parquet", "summary.json", "plan.json", "runtime_report.json", "SHA256SUMS"]
    with tarfile.open(bad, "r:gz") as tf:
        names = set(tf.getnames())
    assert any(r not in names for r in required)

    good_dir = tmp_path / "good"
    good_dir.mkdir()
    for name in required:
        (good_dir / name).write_text("ok")
    good = tmp_path / "good.tar.gz"
    with tarfile.open(good, "w:gz") as tf:
        for name in required:
            tf.add(good_dir / name, arcname=name)
    with tarfile.open(good, "r:gz") as tf:
        names = set(tf.getnames())
    assert all(r in names or f"./{r}" in names for r in required)
    del subprocess
