"""Phase 2 CLI entry points: ``rc phase2 …``.

CPU dry-runs and estimators only unless explicitly invoking tiny-model tests.
Never starts GPUs. Never downloads model weights.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Optional

import typer

from rc.exp.phase2 import checkpoints as ck
from rc.exp.phase2 import common as p2common
from rc.exp.phase2 import extract as s1
from rc.exp.phase2 import interchange as s2
from rc.exp.phase2 import model_diff as s3
from rc.exp.phase2 import storage_estimate as est
from rc.exp.phase2 import trajectories as traj
from rc.exp.phase2.counterfactuals import factorial_grid, split_discovery_eval

app = typer.Typer(no_args_is_help=True, help="Phase 2: S1 representation, S2 interchange, S3 model diff.")


def register(parent: typer.Typer) -> None:
    parent.add_typer(app, name="phase2")


def _echo(obj: object) -> None:
    typer.echo(json.dumps(obj, indent=2, sort_keys=True, default=str))


@app.command("pins")
def pins_cmd() -> None:
    """Print recovered Olmo Think checkpoint pins and verify against P1 backend."""
    table = ck.pin_table()
    verified = ck.assert_pins_match_backend()
    _echo({"pins": table, "verified_vs_p1_backend": verified, "rates_inr": ck.RATES_INR})


@app.command("estimate")
def estimate_cmd(
    study: Annotated[str, typer.Argument(help="S1|S2|S3|all")] = "all",
) -> None:
    """Pilot runtime/storage/GPU cost estimators (assumptions, not measured GPU timings)."""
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
    labels: Annotated[
        Path,
        typer.Option("--labels", help="Wide dead_labels.csv (SFT,DPO,final)"),
    ] = Path("research/p1/outputs/persistence/dead_labels.csv"),
) -> None:
    """Summarise retrospective trajectory groups (not fresh confirmation)."""
    rows = traj.load_historical_dead_labels(labels)
    _echo(traj.summary_table(rows))


@app.command("s1-dry-run")
def s1_dry_run(
    labels: Annotated[Path, typer.Option("--labels")] = Path(
        "research/p1/outputs/persistence/dead_labels.csv"
    ),
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s1_dry"),
    n: Annotated[Optional[int], typer.Option("--n", help="Optional subsample")] = None,
) -> None:
    """S1 dry-run plan: storage, cost, trajectory strata. No model load."""
    rows = traj.load_historical_dead_labels(labels)
    if n is not None:
        rows = rows[: max(0, n)]
    cfg = s1.ExtractConfig(out_dir=out, dry_run=True)
    _echo(s1.run_dry(rows, cfg))


@app.command("s2-dry-run")
def s2_dry_run(
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s2_dry"),
    n_pairs: Annotated[int, typer.Option("--n-pairs")] = 80,
) -> None:
    """S2 dry-run forward/cost plan from factorial counterfactual families."""
    items = factorial_grid(
        originals=[2, 5, 8],
        assigneds=[3, 7, 9],
        guards=[True, False],
        consumers=["+3", "+5"],
    )
    split = split_discovery_eval(items)
    units = []
    for split_name, bucket in (("discovery", split["discovery"]), ("evaluation", split["evaluation"])):
        for it in bucket[:n_pairs]:
            units.append(
                s2.InterchangeUnit(
                    unit_id=it.item_id,
                    family_id=it.family_id,
                    split=split_name,
                    recipient_ids=[],
                    donor_ids=[],
                    recipient_pos={},
                    donor_pos={},
                    oracle_recipient=it.oracle_value,
                    oracle_donor=it.oracle_value,
                    factors=it.factors,
                )
            )
            if len(units) >= n_pairs:
                break
        if len(units) >= n_pairs:
            break
    # tag first half discovery if truncation mixed
    for i, u in enumerate(units):
        if i == 0:
            continue
    _echo(s2.dry_run_s2(units[:n_pairs], out_dir=out))


@app.command("s3-dry-run")
def s3_dry_run(
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s3_dry"),
    n_items: Annotated[int, typer.Option("--n-items")] = 120,
) -> None:
    """S3 dry-run: hypothesis table, analyses, optional crosscoder note."""
    _echo(s3.dry_run_s3(n_items=n_items, out_dir=out))


@app.command("endpoints")
def endpoints_cmd() -> None:
    """Primary vs exploratory endpoint registry."""
    _echo(p2common.primary_vs_exploratory())


@app.command("val-c-plan")
def val_c_plan() -> None:
    """Proposed fresh family-disjoint validation population (no generation)."""
    _echo(
        {
            "name": "Phase-2 Val-C",
            "status": "PROPOSED",
            "requirements": [
                "family-disjoint from historical 320, Panel A, Panel B, sealed E2 test",
                "factor design not identical to Panel A",
                "lock mechanistic predictions before inspecting Val-C outcomes",
                "immutable discovery/evaluation SHA256 manifest",
            ],
            "optional_seed_pool": "unused DEV d0-1 families reserved in P1 sensitivity",
            "claim_boundary": (
                "Panel A/B already seen — not fresh confirmation for new hypotheses"
            ),
        }
    )
