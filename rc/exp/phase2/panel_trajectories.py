"""Reconstruct trajectory groups for historical / Panel A / Panel B (retrospective).

Uses existing confirmatory dead_labels CSVs + roster metadata. Does not pool
panels for confirmatory statistical inference.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from rc.exp.phase2.trajectories import (
    breakdown_by,
    from_wide_frame,
    load_historical_dead_labels,
    rows_to_frame,
    summary_table,
)

ROOT = Path(__file__).resolve().parents[3]  # repo root (rc/exp/phase2 → ../../..)
DEFAULT_HIST = ROOT / "research/p1/outputs/persistence/dead_labels.csv"
DEFAULT_PANEL_A_LABELS = ROOT / "research/p1/outputs/confirmatory_analysis/dead_labels_1000.csv"
DEFAULT_PANEL_B_LABELS = ROOT / "research/p1/outputs/panel_b_analysis/dead_labels_1000.csv"
DEFAULT_PANEL_A_ROSTER = ROOT / "research/p1/outputs/datasets/panel_a/main/roster.csv"
DEFAULT_PANEL_B_ROSTER = ROOT / "research/p1/outputs/datasets/panel_b/main/roster.csv"


def _attach_roster(labels: pd.DataFrame, roster: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ("pair_id", "tier", "template", "distractors", "split", "live_id", "dead_id") if c in roster.columns]
    r = roster[cols].drop_duplicates("pair_id")
    out = labels.merge(r, on="pair_id", how="left", suffixes=("", "_roster"))
    return out


def load_panel_dead(
    labels_path: Path,
    roster_path: Path | None,
    *,
    source: str,
) -> list:
    df = pd.read_csv(labels_path)
    if roster_path is not None and roster_path.is_file():
        df = _attach_roster(df, pd.read_csv(roster_path))
    meta = [c for c in ("tier", "template", "distractors", "split", "consumer", "alias", "hq") if c in df.columns]
    return from_wide_frame(df, source=source, meta_cols=meta)


def reconstruct_all(
    *,
    hist_path: Path = DEFAULT_HIST,
    panel_a_labels: Path = DEFAULT_PANEL_A_LABELS,
    panel_b_labels: Path = DEFAULT_PANEL_B_LABELS,
    panel_a_roster: Path = DEFAULT_PANEL_A_ROSTER,
    panel_b_roster: Path = DEFAULT_PANEL_B_ROSTER,
) -> dict[str, Any]:
    """Build per-panel trajectory inventories. Panels never pooled for inference."""
    hist = load_historical_dead_labels(hist_path) if hist_path.is_file() else []
    a = load_panel_dead(panel_a_labels, panel_a_roster, source="panel_a_retrospective")
    b = load_panel_dead(panel_b_labels, panel_b_roster, source="panel_b_retrospective")

    def pack(name: str, rows: list) -> dict[str, Any]:
        if not rows:
            return {"panel": name, "available": False}
        summary = summary_table(rows)
        return {
            "panel": name,
            "available": True,
            "summary": summary,
            "by_tier": breakdown_by(rows, keys=("tier",)) if any("tier" in r.meta for r in rows) else [],
            "by_template": breakdown_by(rows, keys=("template",)) if any("template" in r.meta for r in rows) else [],
            "by_tier_template": breakdown_by(rows, keys=("tier", "template"))
            if any("tier" in r.meta and "template" in r.meta for r in rows)
            else [],
            "verify": {
                "true_recurrence": summary.get("true_recurrence_among_dpo_correct"),
                "newly_introduced_assigned_error": summary.get(
                    "newly_introduced_assigned_error_among_dpo_correct"
                ),
            },
            "claim_boundary": (
                "retrospective reconstruction; not pooled confirmatory inference; "
                "not fresh confirmation for Phase-2 mechanistic hypotheses"
            ),
        }

    hist_pack = pack("historical", hist)
    if hist and hist_pack.get("available"):
        summary = hist_pack["summary"]
        hist_pack["matches_expected"] = {
            "true_recurrence_n31": summary["true_recurrence_among_dpo_correct"] == 31,
            "newly_introduced_n6": summary["newly_introduced_assigned_error_among_dpo_correct"] == 6,
        }
    return {
        "historical": hist_pack,
        "panel_a": pack("panel_a", a),
        "panel_b": pack("panel_b", b),
        "pooling_policy": "FORBIDDEN for confirmatory statistical inference",
        "expected_historical_dpo_correct": {
            "true_recurrence": 31,
            "newly_introduced_assigned_error": 6,
        },
    }


def write_reconstruction(out_dir: Path, report: dict[str, Any] | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = report or reconstruct_all()
    path = out_dir / "trajectory_reconstruction.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    # Also write per-panel wide CSVs (compact).
    for name, labels_path, roster_path, source in (
        ("historical", DEFAULT_HIST, None, "historical_dead_labels"),
        ("panel_a", DEFAULT_PANEL_A_LABELS, DEFAULT_PANEL_A_ROSTER, "panel_a_retrospective"),
        ("panel_b", DEFAULT_PANEL_B_LABELS, DEFAULT_PANEL_B_ROSTER, "panel_b_retrospective"),
    ):
        if name == "historical":
            if not labels_path.is_file():
                continue
            rows = load_historical_dead_labels(labels_path)
        else:
            if not labels_path.is_file():
                continue
            rows = load_panel_dead(labels_path, roster_path, source=source)
        rows_to_frame(rows).to_csv(out_dir / f"trajectories_{name}.csv", index=False)
    return path
