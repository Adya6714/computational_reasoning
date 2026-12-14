"""CLI scaffolding for the generic copying control (CPU dry-run only until GPU start)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from rc.exp.phase1 import common as c

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command("heads")
def show_heads() -> None:
    """Print frozen G1 six-head and seven-head sets."""
    six = list(c.G1_FETCH_HEADS)
    seven = six + [c.G1_EXTRA_HEAD]
    typer.echo(json.dumps({"six": six, "seven": seven, "extra": list(c.G1_EXTRA_HEAD)}, indent=2))


@app.command("dry-run")
def dry_run(
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/generic_copying_dry"),
    n_items: Annotated[int, typer.Option("--n-items")] = 24,
) -> None:
    """CPU plan only: item counts, forward estimate, head sets. No model load."""
    out.mkdir(parents=True, exist_ok=True)
    six = list(c.G1_FETCH_HEADS)
    seven = six + [c.G1_EXTRA_HEAD]
    n_random = 10
    arms = 1 + 1 + n_random + 1  # clean + selected + random + sham
    forwards = n_items * arms * 2  # margin + optional generate
    plan = {
        "n_items": n_items,
        "heads_seven": seven,
        "n_random_sets": n_random,
        "estimated_forwards": forwards,
        "budget_ceiling_rupees": 40,
        "note": "Dry-run only. Do not claim GPU results. See research/p1/GENERIC_COPYING_SPEC.md",
    }
    (out / "dry_run_plan.json").write_text(json.dumps(plan, indent=2))
    typer.echo(json.dumps(plan, indent=2))


if __name__ == "__main__":
    app()
