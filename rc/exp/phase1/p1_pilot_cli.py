"""CLI for P1 Panel A pilot. Refuses production. Does not start cloud GPUs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Optional

import typer

from rc.exp.phase1.p1_backend import RealOlmoBackend
from rc.exp.phase1.p1_pilot import (
    DEFAULT_WALL_LIMIT_SECONDS,
    PilotConfig,
    PilotGuardError,
    mock_backend,
    pilot_cli_help,
    run_pilot_pipeline,
    write_global_deadline,
)
from rc.exp.phase1.p1_preflight import run_preflight

app = typer.Typer(no_args_is_help=True, add_completion=False)


def json_dumps(obj: object) -> str:
    return json.dumps(obj, indent=2, default=str)


@app.command("preflight")
def preflight_cmd(
    panel: Annotated[Path, typer.Option("--panel", help="Panel A dataset directory")],
    out: Annotated[Path, typer.Option("--out", help="Output run directory")],
    predictor_dir: Annotated[
        Optional[Path], typer.Option("--predictor-dir", help="Frozen predictors directory")
    ] = None,
    allow_download: Annotated[
        bool, typer.Option("--allow-download", help="Permit HF downloads (default: offline)")
    ] = False,
    skip_cuda: Annotated[
        bool, typer.Option("--skip-cuda", help="CPU-only preflight (CI / local)")
    ] = False,
) -> None:
    """GPU-host preflight: snapshots, CUDA, disk, fingerprints. No generation."""
    report = run_preflight(
        panel_dir=panel,
        out_dir=out,
        predictor_dir=predictor_dir,
        allow_download=allow_download,
        require_cuda=not skip_cuda,
        offline=not allow_download,
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "preflight_report.json").write_text(json_dumps(report.to_dict()))
    typer.echo(json_dumps(report.to_dict()))
    if not report.ok:
        raise typer.Exit(code=1)


@app.command("run")
def run_cmd(
    panel: Annotated[Path, typer.Option("--panel", help="Panel A dataset directory")],
    out: Annotated[Path, typer.Option("--out", help="Output run directory")],
    stage: Annotated[
        Optional[str],
        typer.Option("--stage", help="sft_dpo | lock_predictions | final_score | all"),
    ] = "all",
    mock: Annotated[bool, typer.Option("--mock", help="CPU mock backend (tests / dry-run)")] = False,
    require_real: Annotated[
        bool,
        typer.Option("--require-real", help="Reject mock backends (GPU production path)"),
    ] = False,
    production: Annotated[bool, typer.Option("--production", help="FORBIDDEN")] = False,
    device: Annotated[str, typer.Option("--device", help="cuda|cpu for real backend")] = "cuda",
    wall_limit_minutes: Annotated[
        Optional[float],
        typer.Option("--wall-limit-minutes", help="Safety wall-time limit (default ~41 min)"),
    ] = None,
    no_resume: Annotated[bool, typer.Option("--no-resume", help="Ignore prior stage outputs")] = False,
    predictor_dir: Annotated[
        Optional[Path], typer.Option("--predictor-dir", help="Frozen predictors directory")
    ] = None,
    tmp_root: Annotated[
        Optional[Path],
        typer.Option("--tmp-root", help="Prefer this root for caches (e.g. /tmp/p1_pilot)"),
    ] = None,
) -> None:
    """Run a pilot stage. Default: real Olmo backend (omit --mock on GPU host)."""
    if production:
        typer.echo("refused: pilot CLI forbids --production", err=True)
        raise typer.Exit(code=2)

    # Environment latch: RC_P1_REQUIRE_REAL=1 forces production backend rules.
    env_require = os.environ.get("RC_P1_REQUIRE_REAL", "").strip() in {"1", "true", "yes"}
    explicit_require_real = require_real or env_require
    # Default: real backend unless --mock (CPU dry-run / tests).
    require_real = explicit_require_real or (not mock)

    if mock and explicit_require_real:
        typer.echo("refused: --require-real / RC_P1_REQUIRE_REAL rejects --mock", err=True)
        raise typer.Exit(code=2)
    if mock:
        require_real = False

    if tmp_root is not None:
        tmp_root = Path(tmp_root)
        tmp_root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TMPDIR", str(tmp_root))
        # Keep HF cache off tiny /home when operator points at /tmp.
        os.environ.setdefault("HF_HOME", str(tmp_root / "hf"))
        os.environ.setdefault("TRANSFORMERS_CACHE", str(tmp_root / "hf" / "transformers"))

    stages: tuple[str, ...]
    if stage in (None, "all"):
        stages = ("sft_dpo", "lock_predictions", "final_score")
    elif stage in {"sft_dpo", "lock_predictions", "final_score"}:
        stages = (stage,)
    else:
        typer.echo(f"unknown stage {stage}", err=True)
        raise typer.Exit(code=2)

    # wall_limit_minutes here is the *inference* budget (session − collect reserve).
    wall = DEFAULT_WALL_LIMIT_SECONDS
    if wall_limit_minutes is not None:
        wall = float(wall_limit_minutes) * 60.0

    # Optional absolute session start from the Mac launcher (covers resume/preflight).
    started_env = os.environ.get("RC_P1_SESSION_STARTED_UNIX", "").strip()
    if started_env:
        write_global_deadline(
            out,
            started_unix=float(started_env),
            session_budget_seconds=wall + 5 * 60,
        )

    cfg = PilotConfig(
        panel_dir=panel,
        out_dir=out,
        allow_production=False,
        require_real_backend=require_real and not mock,
        wall_limit_seconds=wall,
        resume=not no_resume,
        predictor_dir=predictor_dir,
    )

    if mock:
        if cfg.require_real_backend:
            typer.echo("refused: --require-real rejects --mock", err=True)
            raise typer.Exit(code=2)
        backend = mock_backend
    else:
        backend = RealOlmoBackend(
            device=device,
            local_files_only=True,
            production=True,
        )

    # lock_predictions is CPU-only; allow running it without loading models.
    if stages == ("lock_predictions",) and not mock:
        backend = mock_backend  # unused for lock stage
        cfg.require_real_backend = False

    try:
        result = run_pilot_pipeline(cfg, backend=backend, stages=stages)
    except PilotGuardError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(json_dumps(result))


@app.command("help-text")
def help_text() -> None:
    typer.echo(pilot_cli_help())


if __name__ == "__main__":
    app()
