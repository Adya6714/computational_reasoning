"""Denominator waterfall: how many units survive each filtering stage, from generated items to analysed triads.

A run folder may hold ``waterfall.json``: a list of stages in order, each ``{"stage": str, "n": int}``
(or ``[stage, n]``). Counts must not increase from one stage to the next.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at module top level.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

FILENAME = "waterfall.json"


def denominator_waterfall(stages: Iterable[Mapping[str, Any] | Sequence[Any]]) -> list[dict[str, Any]]:
    """Return one row per stage with n, dropped (from the previous stage), pct_of_start and pct_of_previous."""
    rows: list[dict[str, Any]] = []
    for s in stages:
        stage, n = (s["stage"], s["n"]) if isinstance(s, Mapping) else (s[0], s[1])
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError(f"stage {stage!r}: n must be a non-negative integer")
        prev = rows[-1]["n"] if rows else None
        if prev is not None and n > prev:
            raise ValueError(f"stage {stage!r}: n={n} is larger than the previous stage ({prev})")
        start = rows[0]["n"] if rows else n
        rows.append(dict(
            stage=str(stage), n=n,
            dropped=0 if prev is None else prev - n,
            pct_of_start=100.0 * n / start if start else float("nan"),
            pct_of_previous=100.0 if prev is None else (100.0 * n / prev if prev else float("nan")),
        ))
    if not rows:
        raise ValueError("no stages")
    return rows


def load(path: str | Path) -> list[dict[str, Any]]:
    """Read a waterfall.json file (or the one inside a run folder) and return its rows."""
    p = Path(path)
    if p.is_dir():
        p = p / FILENAME
    return denominator_waterfall(json.loads(p.read_text(encoding="utf-8")))


def to_markdown(rows: Sequence[Mapping[str, Any]]) -> str:
    """Render rows as a markdown table."""
    lines = ["| Stage | n | Dropped | % of start | % of previous |", "|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['stage']} | {r['n']} | {r['dropped']} | {r['pct_of_start']:.1f} | {r['pct_of_previous']:.1f} |")
    return "\n".join(lines)
