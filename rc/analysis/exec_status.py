"""Sensitivity and dead-follow for exec_status pairs.

Default short-set metric is sensitivity = P(output v | live) - P(output v | dead).
Dead-follow is P(output v | dead). When no-assignment twins are scored, both metrics are
also reported conditioned on twin-correct vs twin-wrong.

Intervals resample family_id with the expanded percentile bootstrap.
"""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.analysis.stats import family_bootstrap


def _rows_of(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "results.jsonl" if run_dir.is_dir() else run_dir
    if not path.is_file():
        raise FileNotFoundError(f"no results.jsonl in {run_dir}")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _meta(row: Mapping[str, Any]) -> Mapping[str, Any]:
    meta = row.get("v3")
    return meta if isinstance(meta, Mapping) else {}


def _tier(row: Mapping[str, Any]) -> str:
    if row.get("tier"):
        return str(row["tier"])
    return str(_meta(row).get("tier") or "")


def _value(row: Mapping[str, Any]) -> int | None:
    raw = row.get("v")
    if raw is None:
        raw = _meta(row).get("v")
    if raw is None:
        return None
    return int(raw)


def _baseline(row: Mapping[str, Any]) -> int | None:
    raw = row.get("baseline")
    if raw is None:
        raw = _meta(row).get("baseline")
    if raw is None:
        rivals = row.get("rivals")
        if isinstance(rivals, Mapping) and "baseline" in rivals:
            raw = rivals["baseline"]
    if raw is None:
        return None
    return int(raw)


def _role(row: Mapping[str, Any]) -> str:
    role = row.get("pair_role") or _meta(row).get("role")
    return "" if role is None else str(role)


def _pair_id(row: Mapping[str, Any]) -> str:
    pid = row.get("pair_id") or _meta(row).get("pair_id")
    return "" if pid is None else str(pid)


def _output_v(row: Mapping[str, Any], value: int) -> float | None:
    gen = row.get("gen_value")
    if gen is None:
        return None
    return float(int(gen) == int(value))


def _ci(values: Sequence[float], families: Sequence[str], seed: int, n_boot: int) -> dict[str, Any]:
    if not values:
        return {"estimate": None, "lo": None, "hi": None, "n_items": 0, "n_families": 0, "interval_ok": False}
    return family_bootstrap(values, families, n_boot=n_boot, seed=seed)


def _twin_correct(twin: Mapping[str, Any], baseline: int) -> bool | None:
    gen = twin.get("gen_value")
    if gen is None:
        return None
    return int(gen) == int(baseline)


def pair_deltas(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per complete live/dead pair whose both generations parsed to an integer."""
    grouped: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        pid, role = _pair_id(row), _role(row)
        if pid and role in ("live", "dead", "twin"):
            grouped[pid][role] = row
    out: list[dict[str, Any]] = []
    for pid, pair in grouped.items():
        if "live" not in pair or "dead" not in pair:
            continue
        live, dead = pair["live"], pair["dead"]
        value = _value(live)
        if value is None:
            continue
        p_live = _output_v(live, value)
        p_dead = _output_v(dead, value)
        if p_live is None or p_dead is None:
            continue
        baseline = _baseline(live)
        twin_ok: bool | None = None
        if "twin" in pair and baseline is not None:
            twin_ok = _twin_correct(pair["twin"], baseline)
        out.append({
            "pair_id": pid,
            "tier": _tier(live),
            "family_id": str(live.get("family_id") or ""),
            "v": value,
            "p_live": p_live,
            "p_dead": p_dead,
            "sensitivity": p_live - p_dead,
            "dead_follow": p_dead,
            "twin_correct": twin_ok,
        })
    return out


def _metric_block(
    members: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    n_boot: int,
    salt: int,
) -> dict[str, Any]:
    families = [str(m["family_id"]) for m in members]
    return {
        "n_pairs": len(members),
        "p_live": _ci([float(m["p_live"]) for m in members], families, seed + salt, n_boot),
        "p_dead": _ci([float(m["p_dead"]) for m in members], families, seed + salt + 1, n_boot),
        "sensitivity": _ci([float(m["sensitivity"]) for m in members], families, seed + salt + 2, n_boot),
        "dead_follow": _ci([float(m["dead_follow"]) for m in members], families, seed + salt + 3, n_boot),
    }


def sensitivity_table(rows: Sequence[Mapping[str, Any]], seed: int = 0, n_boot: int = 1000) -> dict[str, Any]:
    """Per-tier sensitivity (default) and dead-follow, plus twin-conditioned splits when twins exist."""
    deltas = pair_deltas(rows)
    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in deltas:
        by_tier[str(row["tier"])].append(row)

    tiers = []
    for index, tier in enumerate(sorted(by_tier)):
        tiers.append({"tier": tier, **_metric_block(by_tier[tier], seed=seed, n_boot=n_boot, salt=index * 10)})

    twin_rows = [d for d in deltas if d.get("twin_correct") is not None]
    conditioned: dict[str, Any] = {"n_pairs_with_twin": len(twin_rows)}
    if twin_rows:
        for label, flag in (("twin_correct", True), ("twin_wrong", False)):
            members = [d for d in twin_rows if d["twin_correct"] is flag]
            conditioned[label] = _metric_block(members, seed=seed, n_boot=n_boot, salt=700 if flag else 800)

    return {
        "n_rows": len(rows),
        "n_pairs": len(deltas),
        "default_metric": "sensitivity",
        "by_tier": tiers,
        "pooled": _metric_block(deltas, seed=seed, n_boot=n_boot, salt=500) if deltas else _metric_block(
            (), seed=seed, n_boot=n_boot, salt=500,
        ),
        "conditioned_on_twin": conditioned,
    }


def analyse_runs(run_dirs: Iterable[str | Path], seed: int = 0, n_boot: int = 1000) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        rows.extend(_rows_of(Path(run_dir)))
    return sensitivity_table(rows, seed=seed, n_boot=n_boot)


def _fmt(block: Mapping[str, Any] | None) -> str:
    if not block or block.get("estimate") is None:
        return "n/a"
    lo, hi = block.get("lo"), block.get("hi")
    if lo is None or hi is None:
        return f"{float(block['estimate']):.3f} (CI n/a, families {block.get('n_families')})"
    return f"{float(block['estimate']):.3f} [{float(lo):.3f}, {float(hi):.3f}]"


def format_report(report: Mapping[str, Any]) -> list[str]:
    lines = [
        f"exec_status sensitivity (default short-set metric): "
        f"{report['n_pairs']} complete pairs from {report['n_rows']} rows",
        "sensitivity = P(output v | live) - P(output v | dead); dead_follow = P(output v | dead).",
        "Intervals resample family_id.",
        f"{'tier':<8} {'pairs':>6}  sensitivity  dead_follow  p_live  p_dead",
    ]
    for row in report["by_tier"]:
        lines.append(
            f"{row['tier']:<8} {row['n_pairs']:6d}  {_fmt(row['sensitivity'])}  "
            f"{_fmt(row['dead_follow'])}  {_fmt(row['p_live'])}  {_fmt(row['p_dead'])}"
        )
    pooled = report["pooled"]
    lines.append(
        f"{'pooled':<8} {pooled['n_pairs']:6d}  {_fmt(pooled['sensitivity'])}  "
        f"{_fmt(pooled['dead_follow'])}  {_fmt(pooled['p_live'])}  {_fmt(pooled['p_dead'])}"
    )
    cond = report.get("conditioned_on_twin") or {}
    if cond.get("n_pairs_with_twin"):
        lines.append(
            f"conditioned on no-assignment twin ({cond['n_pairs_with_twin']} pairs with twin scores)"
        )
        for key, title in (("twin_correct", "twin-correct"), ("twin_wrong", "twin-wrong")):
            block = cond.get(key)
            if not block:
                continue
            lines.append(
                f"  {title:<14} {block['n_pairs']:6d}  sensitivity {_fmt(block['sensitivity'])}  "
                f"dead_follow {_fmt(block['dead_follow'])}"
            )
    return lines
