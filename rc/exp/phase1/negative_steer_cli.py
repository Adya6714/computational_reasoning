"""CLI for negative-dose status steering (CPU dry-run + real Qwen GPU path)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Annotated, Optional

import typer

from rc.exp.phase1 import negative_steer as ns
from rc.exp.phase1.common import A100_RUPEES_PER_HOUR
from rc.exp.phase1.p1_pilot import write_global_deadline

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command("alphas")
def show_alphas() -> None:
    """Print positive (G2) and bipolar negative/positive alpha grids."""
    from rc.exp.phase1.g2 import DEFAULT_ALPHAS

    typer.echo(
        json.dumps(
            {
                "g2_default_positive": list(DEFAULT_ALPHAS),
                "negative_grid": list(ns.NEGATIVE_ALPHAS),
                "bipolar": list(ns.BIPOLAR_ALPHAS),
                "semantics": ns.recovered_g2_semantics(),
            },
            indent=2,
        )
    )


@app.command("dry-run")
def dry_run(
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/negative_steer_dry"),
    n_eval: Annotated[int, typer.Option("--n-eval")] = ns.DEFAULT_MAX_EVAL,
    n_layers: Annotated[int, typer.Option("--n-layers")] = len(ns.STEER_LAYERS),
) -> None:
    """CPU plan: alpha grids, forward estimate with controls. No model load."""
    out.mkdir(parents=True, exist_ok=True)
    plan = ns.dry_run_plan(n_eval=n_eval, n_layers=n_layers)
    (out / "dry_run_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    typer.echo(json.dumps(plan, indent=2))
    if not plan["cost"]["within_budget"]:
        raise typer.Exit(code=3)


@app.command("preflight")
def preflight(
    out: Annotated[Path, typer.Option("--out")] = Path("/tmp/negative_steer/runs/negative_steer"),
    budget_rupees: Annotated[float, typer.Option("--budget-rupees")] = ns.BUDGET_CEILING_RUPEES,
    allow_download: Annotated[bool, typer.Option("--allow-download")] = False,
    items: Annotated[Path, typer.Option("--items")] = Path("store/exec_status_v3"),
) -> None:
    """Validate G2 semantics, offline Qwen snapshot, items presence, budget."""
    from rc.exp.phase1.snapshot_resolve import resolve_model_yaml_snapshot

    out.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []
    sem = ns.recovered_g2_semantics()
    checks.append({"name": "g2_semantics", "ok": True, "detail": sem})

    plan = ns.dry_run_plan()
    checks.append(
        {
            "name": "budget",
            "ok": plan["cost"]["within_budget"]
            and plan["cost"]["estimate"]["rupees_a100_gst"] <= budget_rupees,
            "required": True,
            "detail": plan["cost"],
        }
    )
    try:
        path = resolve_model_yaml_snapshot(ns.MODEL_NAME, allow_download=allow_download)
        checks.append(
            {
                "name": "qwen_snapshot",
                "ok": True,
                "required": True,
                "detail": {"path": str(path), "revision": ns.QWEN_REVISION, "offline": not allow_download},
            }
        )
    except Exception as exc:  # noqa: BLE001
        checks.append({"name": "qwen_snapshot", "ok": False, "required": True, "detail": str(exc)})

    items_ok = items.is_dir() or (items / "items.jsonl.zst").is_file() or items.is_file()
    checks.append(
        {
            "name": "exec_status_items",
            "ok": items_ok,
            "required": True,
            "detail": str(items),
        }
    )
    mock_env = os.environ.get("RC_NEGATIVE_STEER_MOCK", "")
    checks.append(
        {
            "name": "no_mock_env",
            "ok": mock_env.strip() not in {"1", "true", "yes"},
            "required": True,
            "detail": f"RC_NEGATIVE_STEER_MOCK={mock_env!r}",
        }
    )

    ok = all(c.get("ok", True) or not c.get("required", True) for c in checks)
    report = {"ok": ok, "checks": checks, "plan": plan, "budget_rupees": budget_rupees}
    (out / "preflight_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    typer.echo(json.dumps({"ok": ok, "n_checks": len(checks)}, indent=2))
    if not ok:
        raise typer.Exit(code=1)


@app.command("run")
def run(
    out: Annotated[Path, typer.Option("--out")] = Path("/tmp/negative_steer/runs/negative_steer"),
    n_eval: Annotated[int, typer.Option("--n-eval")] = ns.DEFAULT_MAX_EVAL,
    device: Annotated[str, typer.Option("--device")] = "cuda",
    resume: Annotated[bool, typer.Option("--resume")] = True,
    require_real: Annotated[bool, typer.Option("--require-real")] = True,
    mock: Annotated[bool, typer.Option("--mock", help="CPU tiny tests only")] = False,
    with_generation: Annotated[bool, typer.Option("--with-generation/--no-generation")] = False,
    budget_rupees: Annotated[float, typer.Option("--budget-rupees")] = ns.BUDGET_CEILING_RUPEES,
    items: Annotated[Path, typer.Option("--items")] = Path("store/exec_status_v3"),
    tmp_root: Annotated[Optional[Path], typer.Option("--tmp-root")] = None,
) -> None:
    """Run negative-dose steering. Production refuses --mock under require-real."""
    del tmp_root
    env_require = os.environ.get("RC_P1_REQUIRE_REAL", "").strip().lower() in {"1", "true", "yes"}
    if (require_real or env_require) and mock:
        typer.echo("refused: --mock under require-real / RC_P1_REQUIRE_REAL", err=True)
        raise typer.Exit(code=2)

    out.mkdir(parents=True, exist_ok=True)
    state = out / "STATE"
    state.mkdir(parents=True, exist_ok=True)
    (state / "current_stage.txt").write_text("RUNNING\n")

    rate = float(os.environ.get("RUPEES_PER_HOUR") or A100_RUPEES_PER_HOUR)
    session_budget = int(round(3600.0 * budget_rupees / rate))
    write_global_deadline(
        out,
        session_budget_seconds=session_budget,
        collect_reserve_seconds=300,
        budget_rupees=budget_rupees,
        rupees_per_hour=rate,
    )

    cfg = {
        "max_eval": n_eval,
        "with_generation": with_generation,
        "device": "cpu" if mock else device,
        "local_files_only": True,
        "seed": ns.SEED,
        "model": ns.MODEL_NAME,
        "exec_items": str(items),
        "alphas": list(ns.BIPOLAR_ALPHAS),
    }

    t0 = time.time()
    try:
        if mock:
            from rc.exp import exec_status as mech
            from rc.exp import exec_status_repr as repr_mod
            from rc.exp.phase1.tiny import qwen3_tiny, write_pair_store

            store = out / "_tiny_pairs"
            write_pair_store(store, n_pairs=4, tiers=("T2", "T3", "T0"))
            units = repr_mod.units_from_records(
                mech.load_exec_records(store), set_name="v3", tiers=("T0", "T2", "T3")
            )
            loaded = qwen3_tiny(n_layers=4, d_model=32, n_heads=4, n_kv=2, seed=2)
            result = ns.run_negative_steer(
                {**cfg, "max_eval": min(n_eval, 8), "alphas": [0.0, -1.0, 1.0]},
                out,
                resume=resume,
                device="cpu",
                loaded=loaded,
                units=units,
            )
        else:
            if require_real:
                os.environ["RC_P1_REQUIRE_REAL"] = "1"
            result = ns.run_negative_steer(cfg, out, resume=resume, device=device)
        runtime = {
            "gpu_wall_seconds": time.time() - t0,
            "budget_rupees": budget_rupees,
            "result_keys": list(result.keys()) if isinstance(result, dict) else [],
        }
        (out / "runtime_report.json").write_text(json.dumps(runtime, indent=2) + "\n")
        (state / "READY").write_text(
            f"NEGATIVE_STEER_COMPLETE {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n"
        )
        (state / "current_stage.txt").write_text("READY\n")
    except Exception as exc:  # noqa: BLE001
        (state / "FAILED").write_text(str(exc) + "\n")
        (state / "current_stage.txt").write_text("FAILED\n")
        raise


if __name__ == "__main__":
    app()
