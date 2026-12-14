"""CLI for P1 Panel A pilot. Refuses production. Does not start cloud GPUs."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer

from rc.exp.phase1.p1_pilot import (
    PilotConfig,
    PilotGuardError,
    mock_backend,
    pilot_cli_help,
    run_pilot_pipeline,
)

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command("run")
def run_cmd(
    panel: Annotated[Path, typer.Option("--panel", help="Panel A dataset directory")],
    out: Annotated[Path, typer.Option("--out", help="Output run directory")],
    stage: Annotated[
        Optional[str],
        typer.Option("--stage", help="sft_dpo | lock_predictions | final_score | all"),
    ] = "all",
    mock: Annotated[bool, typer.Option("--mock", help="CPU mock backend (tests / dry-run)")] = False,
    production: Annotated[bool, typer.Option("--production", help="FORBIDDEN")] = False,
) -> None:
    """Run a pilot stage. Default backend is mock unless extended on a GPU host."""
    if production:
        typer.echo("refused: pilot CLI forbids --production", err=True)
        raise typer.Exit(code=2)
    stages: tuple[str, ...]
    if stage in (None, "all"):
        stages = ("sft_dpo", "lock_predictions", "final_score")
    elif stage in {"sft_dpo", "lock_predictions", "final_score"}:
        stages = (stage,)
    else:
        typer.echo(f"unknown stage {stage}", err=True)
        raise typer.Exit(code=2)
    cfg = PilotConfig(panel_dir=panel, out_dir=out, allow_production=False)
    backend = mock_backend
    if not mock:
        typer.echo(
            "note: non-mock GPU backend is not wired in this CPU readiness build; "
            "use --mock for dry-run, or extend backend on the GPU host.",
            err=True,
        )
        if stage != "lock_predictions" and stages != ("lock_predictions",):
            raise typer.Exit(code=3)
    try:
        result = run_pilot_pipeline(cfg, backend=backend, stages=stages)
    except PilotGuardError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(json_dumps(result))


@app.command("help-text")
def help_text() -> None:
    typer.echo(pilot_cli_help())


def json_dumps(obj: object) -> str:
    import json

    return json.dumps(obj, indent=2, default=str)


if __name__ == "__main__":
    app()
