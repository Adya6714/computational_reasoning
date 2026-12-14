"""CLI for P1 Panel B production (1000 pairs, distractors 2–5). Separate from Panel A."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Optional

import typer

from rc.exp.phase1.common import A100_RUPEES_PER_HOUR
from rc.exp.phase1.p1_backend import RealOlmoBackend
from rc.exp.phase1.p1_panel_b import (
    DEFAULT_BUDGET_RUPEES,
    HASH_MAIN_ITEMS,
    HASH_PREDICTORS,
    PanelBGuardError,
    assert_panel_b_dataset,
    make_panel_b_config,
    panel_b_cli_help,
    run_panel_b_pipeline,
)
from rc.exp.phase1.p1_pilot import PilotGuardError, mock_backend, write_global_deadline
from rc.exp.phase1.p1_preflight import run_preflight
from rc.exp.phase1.p1_production import HASH_PREDICTORS as _A_PRED
from rc.exp.phase1.p1_production import session_budget_seconds

assert HASH_PREDICTORS == _A_PRED  # same frozen predictors; no refit

app = typer.Typer(no_args_is_help=True, add_completion=False)


def json_dumps(obj: object) -> str:
    return json.dumps(obj, indent=2, default=str)


@app.command("preflight")
def preflight_cmd(
    panel: Annotated[Path, typer.Option("--panel", help="Panel B dataset directory")],
    out: Annotated[Path, typer.Option("--out", help="Output run directory")],
    predictor_dir: Annotated[
        Optional[Path], typer.Option("--predictor-dir", help="Frozen predictors directory")
    ] = None,
    budget_rupees: Annotated[
        float, typer.Option("--budget-rupees", help="Session budget (default/ceiling 150)")
    ] = DEFAULT_BUDGET_RUPEES,
    allow_download: Annotated[bool, typer.Option("--allow-download")] = False,
    skip_cuda: Annotated[bool, typer.Option("--skip-cuda")] = False,
) -> None:
    """GPU-host Panel B preflight: snapshots, CUDA, frozen main hashes, no generation."""
    report = run_preflight(
        panel_dir=panel,
        out_dir=out,
        predictor_dir=predictor_dir,
        allow_download=allow_download,
        require_cuda=not skip_cuda,
        offline=not allow_download,
    )
    cfg = make_panel_b_config(
        panel_dir=panel,
        out_dir=out,
        predictor_dir=predictor_dir,
        budget_rupees=budget_rupees,
        require_real_backend=False,
    )
    try:
        digests = assert_panel_b_dataset(cfg)
        from rc.exp.phase1.p1_preflight import CheckResult

        report.checks.append(
            CheckResult(
                "panel_b_dataset",
                True,
                f"main={digests['main_items'][:12]}… overlap=0 budget_rupees={budget_rupees}",
            )
        )
    except (PanelBGuardError, PilotGuardError) as exc:
        from rc.exp.phase1.p1_preflight import CheckResult

        report.checks.append(CheckResult("panel_b_dataset", False, str(exc)))
    report.ok = all(c.ok for c in report.checks if c.required)
    out.mkdir(parents=True, exist_ok=True)
    (out / "preflight_report.json").write_text(json_dumps(report.to_dict()))
    typer.echo(json_dumps(report.to_dict()))
    if not report.ok:
        raise typer.Exit(code=1)


@app.command("run")
def run_cmd(
    panel: Annotated[Path, typer.Option("--panel")],
    out: Annotated[Path, typer.Option("--out")],
    stage: Annotated[Optional[str], typer.Option("--stage")] = "all",
    mock: Annotated[bool, typer.Option("--mock", help="CPU mock (tests only)")] = False,
    require_real: Annotated[bool, typer.Option("--require-real")] = False,
    device: Annotated[str, typer.Option("--device")] = "cuda",
    budget_rupees: Annotated[float, typer.Option("--budget-rupees")] = DEFAULT_BUDGET_RUPEES,
    no_resume: Annotated[bool, typer.Option("--no-resume")] = False,
    predictor_dir: Annotated[Optional[Path], typer.Option("--predictor-dir")] = None,
    tmp_root: Annotated[Optional[Path], typer.Option("--tmp-root")] = None,
) -> None:
    """Run a Panel B production stage on the frozen 1000-pair main roster."""
    env_require = os.environ.get("RC_P1_REQUIRE_REAL", "").strip() in {"1", "true", "yes"}
    explicit_require_real = require_real or env_require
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
        os.environ.setdefault("HF_HOME", str(tmp_root / "hf"))
        os.environ.setdefault("TRANSFORMERS_CACHE", str(tmp_root / "hf" / "transformers"))

    if stage in (None, "all"):
        stages: tuple[str, ...] = ("sft_dpo", "lock_predictions", "final_score")
    elif stage in {"sft_dpo", "lock_predictions", "final_score"}:
        stages = (stage,)
    else:
        typer.echo(f"unknown stage {stage}", err=True)
        raise typer.Exit(code=2)

    budget = float(os.environ.get("BUDGET_RUPEES", budget_rupees))
    if budget > DEFAULT_BUDGET_RUPEES + 1e-9:
        typer.echo(
            f"refused: Panel B arm budget ceiling is ₹{DEFAULT_BUDGET_RUPEES}; got {budget}",
            err=True,
        )
        raise typer.Exit(code=2)
    session = session_budget_seconds(budget)
    inference = session - 5 * 60

    started_env = os.environ.get("RC_P1_SESSION_STARTED_UNIX", "").strip()
    if started_env:
        write_global_deadline(
            out,
            started_unix=float(started_env),
            session_budget_seconds=float(session),
            collect_reserve_seconds=5 * 60,
            rupees_per_hour=A100_RUPEES_PER_HOUR,
            budget_rupees=budget,
        )

    cfg = make_panel_b_config(
        panel_dir=panel,
        out_dir=out,
        predictor_dir=predictor_dir,
        budget_rupees=budget,
        require_real_backend=require_real and not mock,
        resume=not no_resume,
        wall_limit_seconds=float(inference),
        dataset_sha256=HASH_MAIN_ITEMS,
        predictor_sha256=HASH_PREDICTORS,
    )

    if mock:
        backend = mock_backend
    else:
        backend = RealOlmoBackend(device=device, local_files_only=True, production=True)

    if stages == ("lock_predictions",) and not mock:
        backend = mock_backend
        cfg.require_real_backend = False

    try:
        result = run_panel_b_pipeline(cfg, backend=backend, stages=stages)
    except (PanelBGuardError, PilotGuardError) as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(json_dumps(result))


@app.command("help-text")
def help_text() -> None:
    typer.echo(panel_b_cli_help())


if __name__ == "__main__":
    app()
