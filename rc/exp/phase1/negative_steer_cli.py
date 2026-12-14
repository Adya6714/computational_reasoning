"""CLI scaffolding for negative-dose status steering (CPU dry-run only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from rc.exp.phase1.g2 import DEFAULT_ALPHAS

app = typer.Typer(no_args_is_help=True, add_completion=False)

NEGATIVE_ALPHAS = (0.0, -0.5, -1.0, -2.0, -4.0)


@app.command("alphas")
def show_alphas() -> None:
    """Print positive (G2) and proposed negative alpha grids."""
    typer.echo(
        json.dumps(
            {"g2_default_positive": list(DEFAULT_ALPHAS), "negative_grid": list(NEGATIVE_ALPHAS)},
            indent=2,
        )
    )


@app.command("dry-run")
def dry_run(
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/negative_steer_dry"),
    n_eval: Annotated[int, typer.Option("--n-eval")] = 80,
    n_layers: Annotated[int, typer.Option("--n-layers")] = 5,
) -> None:
    """CPU plan: alpha grids, forward estimate. No model load / no layer selection on data."""
    out.mkdir(parents=True, exist_ok=True)
    pos = [a for a in DEFAULT_ALPHAS if a > 0]
    alphas = list(NEGATIVE_ALPHAS) + pos
    arms = ("status", "random")
    forwards = n_eval * n_layers * len(alphas) * len(arms)
    plan = {
        "n_eval_units": n_eval,
        "n_layers": n_layers,
        "alphas": alphas,
        "arms": list(arms),
        "estimated_forwards": forwards,
        "budget_ceiling_rupees": 40,
        "success_rule": (
            "DEAD improvement under negative status must exceed matched random and not be "
            "explained by generic copy suppression; LIVE must stay within tolerance."
        ),
        "note": "Dry-run only. See research/p1/NEGATIVE_STEERING_SPEC.md",
    }
    (out / "dry_run_plan.json").write_text(json.dumps(plan, indent=2))
    typer.echo(json.dumps(plan, indent=2))


if __name__ == "__main__":
    app()
