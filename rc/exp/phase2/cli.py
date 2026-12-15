"""Phase 2 CLI: ``rc phase2 …``. Never starts GPUs. Never downloads weights."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from rc.exp.phase2 import billing, s1_runner, s2_runner, s3_contrasts, s4_organism
from rc.exp.phase2 import checkpoints as ck
from rc.exp.phase2 import common as p2common
from rc.exp.phase2 import storage_estimate as est
from rc.exp.phase2 import trajectories as traj
from rc.exp.phase2.panel_trajectories import reconstruct_all, write_reconstruction
from rc.exp.phase2.s1_endpoints import primary_endpoint_spec

app = typer.Typer(no_args_is_help=True, help="Phase 2: S1–S4 runners + S7 design (no GPU).")


def register(parent: typer.Typer) -> None:
    parent.add_typer(app, name="phase2")


def _echo(obj: object) -> None:
    typer.echo(json.dumps(obj, indent=2, sort_keys=True, default=str))


@app.command("pins")
def pins_cmd() -> None:
    _echo({"pins": ck.pin_table(), "verified_vs_p1_backend": ck.assert_pins_match_backend(), "rates": billing.RATES})


@app.command("billing")
def billing_cmd() -> None:
    """Audit ₹84.24 vs ₹99.40 A100 rate discrepancy."""
    _echo(billing.billing_audit())


@app.command("estimate")
def estimate_cmd(study: Annotated[str, typer.Argument()] = "all") -> None:
    report = est.default_pilot_report()
    if study.upper() == "ALL":
        _echo(report)
        return
    key = study.lower()
    if key not in report:
        raise typer.BadParameter(study)
    _echo({key: report[key], "assumptions": report["assumptions"], "storage": report["storage"]})


@app.command("trajectories")
def trajectories_cmd(
    labels: Annotated[Path, typer.Option("--labels")] = Path(
        "research/p1/outputs/persistence/dead_labels.csv"
    ),
) -> None:
    rows = traj.load_historical_dead_labels(labels)
    _echo(traj.summary_table(rows))


@app.command("reconstruct-trajectories")
def reconstruct_cmd(
    out: Annotated[Path, typer.Option("--out")] = Path("research/phase2/outputs/trajectories"),
) -> None:
    """Historical + Panel A/B trajectory reconstruction (retrospective; never pooled)."""
    report = reconstruct_all()
    path = write_reconstruction(out, report)
    _echo({"wrote": str(path), "report": report})


@app.command("s1-endpoint")
def s1_endpoint_cmd() -> None:
    _echo(primary_endpoint_spec())


@app.command("s1-dry-run")
def s1_dry_run(
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s1_dry"),
    design: Annotated[str, typer.Option("--design")] = "pilot",
) -> None:
    cfg = s1_runner.S1Config(out_dir=out, mode="dry_run", design=design)
    _echo(s1_runner.run_dry_production_plan(cfg))


@app.command("s1-mock-tiny")
def s1_mock_tiny(
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s1_mock"),
) -> None:
    """Real tensor S1 path on tiny model (CPU). Not scientific results."""
    cfg = s1_runner.S1Config(out_dir=out, mode="mock_tiny")
    _echo(s1_runner.run_mock_tiny_e2e(cfg))


@app.command("s2-dry-run")
def s2_dry_run(
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s2_dry"),
    n_pairs: Annotated[int, typer.Option("--n-pairs")] = 80,
) -> None:
    _echo(s2_runner.dry_run(out, n_pairs=n_pairs))


@app.command("s2-mock-tiny")
def s2_mock_tiny(
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s2_mock"),
) -> None:
    _echo(s2_runner.run_tiny_e2e(out))


@app.command("s3-dry-run")
def s3_dry_run(
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s3_dry"),
    n_items: Annotated[int, typer.Option("--n-items")] = 120,
) -> None:
    _echo(s3_contrasts.dry_run_with_contrasts(n_items=n_items, out_dir=out))


@app.command("s4-smoke")
def s4_smoke(
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s4_smoke"),
    steps: Annotated[int, typer.Option("--steps")] = 20,
) -> None:
    """CPU model-organism smoke across curriculum arms A–D."""
    _echo(s4_organism.run_cpu_smoke(out, steps=steps))


@app.command("endpoints")
def endpoints_cmd() -> None:
    _echo(p2common.primary_vs_exploratory())


@app.command("val-c-plan")
def val_c_plan() -> None:
    _echo(
        {
            "name": "Phase-2 Val-C",
            "status": "PROPOSED",
            "requirements": [
                "family-disjoint from historical 320, Panel A, Panel B, sealed E2 test",
                "lock mechanistic predictions before inspecting Val-C outcomes",
                "immutable discovery/evaluation SHA256 manifest",
            ],
            "claim_boundary": "Panel A/B already seen — not fresh confirmation",
        }
    )


@app.command("commands")
def commands_cmd() -> None:
    """Exact per-study commands (CPU / dry)."""
    _echo(
        {
            "S1": [
                "uv run rc phase2 reconstruct-trajectories",
                "uv run rc phase2 s1-endpoint",
                "uv run rc phase2 s1-dry-run --design pilot",
                "uv run rc phase2 s1-mock-tiny",
                "./scripts/launch_phase2_s1_jarvis.sh status   # never starts GPU without PINNED_IMPL_COMMIT + explicit start",
            ],
            "S2": ["uv run rc phase2 s2-dry-run", "uv run rc phase2 s2-mock-tiny"],
            "S3": ["uv run rc phase2 s3-dry-run"],
            "S4": ["uv run rc phase2 s4-smoke --steps 20"],
            "ops": ["uv run rc phase2 billing", "uv run rc phase2 estimate all", "uv run rc phase2 pins"],
        }
    )
