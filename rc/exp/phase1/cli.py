"""CLI for Phase 1 instruments: ``rc phase1 …``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Optional

import typer

from rc.exp.phase1 import ag, g1, g2, l1, preflight, r1, w1
from rc.exp.phase1 import common as c
from rc.gen import r1_competition as r1_gen

app = typer.Typer(no_args_is_help=True, help="Phase 1: AG G1 G2 R1 L1 W1.")

DryOpt = Annotated[bool, typer.Option("--dry-run", help="Print cells / positions / costs; load nothing.")]
ResumeOpt = Annotated[bool, typer.Option("--resume", help="Skip when out/SHA256SUMS exists.")]
OutOpt = Annotated[Path, typer.Option("--out", file_okay=False)]
DeviceOpt = Annotated[Optional[str], typer.Option("--device")]


def _cfg(path: Path | None) -> dict:
    if path is None:
        return {}
    return c.load_yaml(path)


@app.command("preflight")
def preflight_cmd(
    batch: Annotated[str, typer.Argument(help="qwen|olmo|all")],
    out: Annotated[Optional[Path], typer.Option("--out")] = None,
    no_download: Annotated[bool, typer.Option("--no-download", help="Verify cache only.")] = False,
) -> None:
    """Download/verify every HF snapshot the batch needs; fail before GPU work."""
    result = preflight.run_preflight(batch, allow_download=not no_download, out=out)
    typer.echo(json.dumps(result, indent=2, default=str))


@app.command("plan")
def plan_cmd(
    experiment: Annotated[str, typer.Argument(help="AG|G1|G2|R1|L1|W1|all")],
) -> None:
    """Print dry-run cells, token positions, primary contrasts, and cost estimates."""
    mapping: dict[str, Any] = {
        "AG": ag.dry_run,
        "G1": g1.dry_run,
        "G2": g2.dry_run,
        "R1": r1.dry_run,
        "L1": l1.dry_run,
        "W1": w1.dry_run,
    }
    keys = list(mapping) if experiment.lower() == "all" else [experiment.upper()]
    for key in keys:
        if key not in mapping:
            raise typer.BadParameter(f"unknown experiment {experiment!r}")
        fn = mapping[key]
        plan = fn()
        typer.echo(f"=== {key}: {plan.get('primary_contrast')}")
        for cell in plan.get("cells") or []:
            typer.echo(f"  {cell['experiment']}/{cell['step']} cell={cell['key']} n={cell['n_items']}")
        est = plan.get("estimate") or {}
        if est:
            typer.echo(
                f"  estimate A30={est.get('hours_a30', 0):.2f}h "
                f"Rs{est.get('rupees_a30_gst', 0):.0f}gst | "
                f"A100={est.get('hours_a100', 0):.2f}h Rs{est.get('rupees_a100_gst', 0):.0f}gst"
            )
        if key == "AG":
            feas = plan.get("feasibility") or ag.feasibility_report()
            typer.echo(f"  {feas.get('recommendation')}")


@app.command("smoke")
def smoke_cmd(
    experiment: Annotated[str, typer.Argument(help="AG|G1|G2|R1|L1|W1")],
    out: OutOpt = Path("store/runs/phase1_smoke"),
) -> None:
    """CPU smoke for one instrument (no model weights)."""
    key = experiment.upper()
    runners = {
        "AG": ag.run_cpu_smoke,
        "G1": g1.run_cpu_smoke,
        "G2": g2.run_cpu_smoke,
        "R1": r1.run_cpu_smoke,
        "L1": l1.run_cpu_smoke,
        "W1": w1.run_cpu_smoke,
    }
    if key not in runners:
        raise typer.BadParameter(f"unknown experiment {experiment!r}")
    result = runners[key](out / key.lower())
    typer.echo(json.dumps(result, indent=2, sort_keys=True, default=str))


@app.command("ag")
def ag_cmd(
    out: OutOpt = Path("store/runs/phase1_ag"),
    config: Annotated[Optional[Path], typer.Option("--config")] = None,
    dry_run: DryOpt = False,
    resume: ResumeOpt = False,
    device: DeviceOpt = None,
) -> None:
    result = ag.run_ag(_cfg(config), out, dry_run_only=dry_run, resume=resume, device=device)
    typer.echo(json.dumps({k: result[k] for k in result if k != "smoke"}, indent=2, default=str))


@app.command("g1")
def g1_cmd(
    out: OutOpt = Path("store/runs/phase1_g1"),
    config: Annotated[Optional[Path], typer.Option("--config")] = None,
    dry_run: DryOpt = False,
    resume: ResumeOpt = False,
    device: DeviceOpt = None,
) -> None:
    result = g1.run_g1(_cfg(config), out, dry_run_only=dry_run, resume=resume, device=device)
    typer.echo(json.dumps({k: result[k] for k in result if k != "smoke"}, indent=2, default=str))


@app.command("g2")
def g2_cmd(
    out: OutOpt = Path("store/runs/phase1_g2"),
    config: Annotated[Optional[Path], typer.Option("--config")] = None,
    dry_run: DryOpt = False,
    resume: ResumeOpt = False,
    device: DeviceOpt = None,
) -> None:
    result = g2.run_g2(_cfg(config), out, dry_run_only=dry_run, resume=resume, device=device)
    typer.echo(json.dumps({k: result[k] for k in result if k != "smoke"}, indent=2, default=str))


@app.command("r1")
def r1_cmd(
    out: OutOpt = Path("store/runs/phase1_r1"),
    config: Annotated[Optional[Path], typer.Option("--config")] = None,
    dry_run: DryOpt = False,
    resume: ResumeOpt = False,
    device: DeviceOpt = None,
    models: Annotated[str, typer.Option("--models", help="Comma list or 'qwen'/'olmo'.")] = "qwen",
) -> None:
    if models == "qwen":
        model_list = list(r1.QWEN_MODELS)
    elif models == "olmo":
        model_list = list(r1.OLMO_MODELS)
    else:
        model_list = [m.strip() for m in models.split(",") if m.strip()]
    result = r1.run_r1(
        _cfg(config),
        out,
        dry_run_only=dry_run,
        resume=resume,
        device=device,
        models=model_list,
    )
    typer.echo(json.dumps({k: result[k] for k in result if k != "smoke"}, indent=2, default=str))


@app.command("r1-gen")
def r1_gen_cmd(
    out: OutOpt = Path("store/r1_competition"),
    n_per_cell: Annotated[int, typer.Option("--n-per-cell")] = c.R1_PAIRS_PER_CELL,
    seed: Annotated[int, typer.Option("--seed")] = r1_gen.DEFAULT_SEED,
    dry_run: DryOpt = False,
) -> None:
    """Generate solver-verified R1 competition items (CPU only)."""
    if dry_run:
        plan = r1_gen.dry_run(n_per_cell=n_per_cell)
        typer.echo(json.dumps(plan, indent=2))
        return
    result = r1_gen.generate_r1(out=out, n_per_cell=n_per_cell, seed=seed)
    check = r1_gen.oracle_check_all(result.records)
    typer.echo("\n".join(result.report))
    typer.echo(json.dumps(check, indent=2))
    if check["failures"]:
        raise typer.Exit(code=1)


@app.command("l1")
def l1_cmd(
    out: OutOpt = Path("store/runs/phase1_l1"),
    config: Annotated[Optional[Path], typer.Option("--config")] = None,
    dry_run: DryOpt = False,
    resume: ResumeOpt = False,
    device: DeviceOpt = None,
) -> None:
    result = l1.run_l1(_cfg(config), out, dry_run_only=dry_run, resume=resume, device=device)
    typer.echo(json.dumps({k: result[k] for k in result if k != "smoke"}, indent=2, default=str))


@app.command("w1")
def w1_cmd(
    out: OutOpt = Path("store/runs/phase1_w1"),
    config: Annotated[Optional[Path], typer.Option("--config")] = None,
    dry_run: DryOpt = False,
    resume: ResumeOpt = False,
    fetch_heads: Annotated[Optional[Path], typer.Option("--fetch-heads")] = None,
) -> None:
    result = w1.run_w1(
        _cfg(config),
        out,
        dry_run_only=dry_run,
        resume=resume,
        fetch_heads_path=fetch_heads,
    )
    typer.echo(json.dumps({k: result[k] for k in result if k != "smoke"}, indent=2, default=str))


def register(parent: typer.Typer) -> None:
    parent.add_typer(app, name="phase1")
