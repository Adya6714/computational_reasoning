"""Panel B production runner tests (CPU; no GPU / JarvisLabs)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import zstandard

from rc.common.hashing import sha256_file
from rc.exp.phase1 import p1_panel_b as pb
from rc.exp.phase1 import p1_pilot as pilot
from rc.exp.phase1 import p1_production as prod
from rc.exp.phase1.tiny import make_live_dead_pair

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _write_mini_panel_b(root: Path, *, n_main: int = 2, n_pilot: int = 1) -> Path:
    panel = root / "panel_b"
    for part, n, fam_prefix in (("pilot", n_pilot, "bpilot"), ("main", n_main, "bmain")):
        d = panel / part
        d.mkdir(parents=True)
        rows = []
        for i in range(n):
            pair = make_live_dead_pair(
                pair_id=f"{part}-{i:04d}",
                tier="T0",
                v=5 + i,
                baseline=1 + (i % 3),
                family_id=f"{fam_prefix}{i}",
            )
            for role in ("live", "dead"):
                pair[role]["item"]["cell"]["distractors"] = 2 + (i % 4)  # 2..5
            rows.append(pair["live"])
            rows.append(pair["dead"])
        raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
        (d / "items.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(raw))
        with (d / "roster.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["pair_id", "family_id", "tier"])
            w.writeheader()
            for i in range(n):
                w.writerow({"pair_id": f"{part}-{i:04d}", "family_id": f"{fam_prefix}{i}", "tier": "T0"})
    return panel


def _patch_panel_b(monkeypatch: pytest.MonkeyPatch, panel: Path, n_main: int) -> None:
    monkeypatch.setattr(pb, "HASH_MAIN_ITEMS", sha256_file(panel / "main" / "items.jsonl.zst"))
    monkeypatch.setattr(pb, "HASH_MAIN_ROSTER", sha256_file(panel / "main" / "roster.csv"))
    monkeypatch.setattr(pb, "HASH_PILOT_ITEMS", sha256_file(panel / "pilot" / "items.jsonl.zst"))
    monkeypatch.setattr(pb, "PRODUCTION_PAIRS", n_main)
    monkeypatch.setattr(pb, "PRODUCTION_ITEMS", n_main * 2)
    # load_main_items uses production module constants for expected counts via cfg
    monkeypatch.setattr(prod, "PRODUCTION_PAIRS", n_main)
    monkeypatch.setattr(prod, "PRODUCTION_ITEMS", n_main * 2)


def test_panel_a_runner_still_refuses_panel_b(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    panel = _write_mini_panel_b(tmp_path)
    monkeypatch.setattr(prod, "HASH_MAIN_ITEMS", sha256_file(panel / "main" / "items.jsonl.zst"))
    cfg = prod.make_production_config(
        panel_dir=panel,
        out_dir=tmp_path / "out",
        require_real_backend=False,
        budget_rupees=150,
        dataset_sha256=None,
        predictor_sha256=None,
    )
    with pytest.raises(prod.ProductionGuardError, match="Panel B"):
        prod.assert_production_dataset(cfg)


def test_panel_b_accepts_valid_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    panel = _write_mini_panel_b(tmp_path, n_main=2, n_pilot=1)
    _patch_panel_b(monkeypatch, panel, 2)
    cfg = pb.make_panel_b_config(
        panel_dir=panel,
        out_dir=tmp_path / "out",
        require_real_backend=False,
        budget_rupees=150,
        dataset_sha256=None,
        predictor_sha256=None,
    )
    digests = pb.assert_panel_b_dataset(cfg)
    assert digests["pilot_main_family_overlap"] == "0"
    assert digests["n_main_pairs"] == "2"


def test_panel_b_refuses_distractor_01(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    panel = _write_mini_panel_b(tmp_path, n_main=2)
    # Force distractor 0 on main
    raw = zstandard.ZstdDecompressor().decompress((panel / "main" / "items.jsonl.zst").read_bytes())
    rows = [json.loads(line) for line in raw.decode().splitlines() if line]
    for r in rows:
        r["item"]["cell"]["distractors"] = 0
    (panel / "main" / "items.jsonl.zst").write_bytes(
        zstandard.ZstdCompressor().compress("".join(json.dumps(r) + "\n" for r in rows).encode())
    )
    _patch_panel_b(monkeypatch, panel, 2)
    cfg = pb.make_panel_b_config(
        panel_dir=panel,
        out_dir=tmp_path / "out",
        require_real_backend=False,
        budget_rupees=150,
        dataset_sha256=None,
        predictor_sha256=None,
    )
    with pytest.raises(pb.PanelBGuardError, match="distractors"):
        pb.assert_panel_b_dataset(cfg)


def test_panel_b_refuses_budget_over_ceiling():
    with pytest.raises(pb.PanelBGuardError, match="ceiling"):
        pb.make_panel_b_config(
            panel_dir=Path("/tmp/panel_b"),
            out_dir=Path("/tmp/out"),
            budget_rupees=999,
            require_real_backend=False,
            dataset_sha256=None,
            predictor_sha256=None,
        )


def test_write_sums_excludes_state(tmp_path: Path):
    out = tmp_path / "run"
    (out / "STATE").mkdir(parents=True)
    (out / "dpo_margins.csv").write_text("pair_id,margin\n")
    (out / "STATE" / "current_stage.txt").write_text("lock\n")
    pilot.write_sums(out)
    text = (out / "SHA256SUMS").read_text()
    assert "dpo_margins.csv" in text
    assert "STATE/" not in text
    # Mutate STATE; verify_sums must still pass
    (out / "STATE" / "current_stage.txt").write_text("READY\n")
    assert pilot.verify_sums(out) == []


def test_frozen_panel_b_hashes_match_repo():
    root = Path(__file__).resolve().parents[1]
    panel = root / "research" / "p1" / "outputs" / "datasets" / "panel_b"
    if not (panel / "main" / "items.jsonl.zst").exists():
        pytest.skip("panel_b dataset not present")
    assert sha256_file(panel / "main" / "items.jsonl.zst") == pb.HASH_MAIN_ITEMS
    assert sha256_file(panel / "main" / "roster.csv") == pb.HASH_MAIN_ROSTER
    assert sha256_file(panel / "pilot" / "items.jsonl.zst") == pb.HASH_PILOT_ITEMS
