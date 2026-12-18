"""CLI for generic copying control (CPU dry-run + real Qwen GPU path)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Annotated, Optional

import typer

from rc.exp.phase1 import generic_copying as gc
from rc.exp.phase1.common import A100_RUPEES_PER_HOUR
from rc.exp.phase1.p1_pilot import write_global_deadline

app = typer.Typer(no_args_is_help=True, add_completion=False)


def _refuse_mock_production(*, mock: bool, require_real: bool) -> None:
    env_require = os.environ.get("RC_P1_REQUIRE_REAL", "").strip().lower() in {"1", "true", "yes"}
    if (require_real or env_require) and mock:
        raise typer.Exit(code=2)


@app.command("heads")
def show_heads() -> None:
    """Verify and print frozen G1 six-head and seven-head sets."""
    typer.echo(json.dumps(gc.verify_head_identities(), indent=2))


@app.command("dry-run")
def dry_run(
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/generic_copying_dry"),
    n_items: Annotated[int, typer.Option("--n-items")] = gc.DEFAULT_N_ITEMS,
    n_random: Annotated[int, typer.Option("--n-random")] = gc.DEFAULT_N_RANDOM,
) -> None:
    """CPU plan only: item counts, forward estimate, head sets. No model load."""
    out.mkdir(parents=True, exist_ok=True)
    plan = gc.dry_run_plan(n_items=n_items, n_random=n_random)
    (out / "dry_run_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    typer.echo(json.dumps(plan, indent=2))
    if not plan["cost"]["within_budget"]:
        raise typer.Exit(code=3)


@app.command("preflight")
def preflight(
    out: Annotated[Path, typer.Option("--out")] = Path("/tmp/generic_copying/runs/generic_copying"),
    budget_rupees: Annotated[float, typer.Option("--budget-rupees")] = gc.BUDGET_CEILING_RUPEES,
    allow_download: Annotated[bool, typer.Option("--allow-download")] = False,
) -> None:
    """Validate heads, offline Qwen snapshot, and budget plan. No generation."""
    from rc.exp.phase1.snapshot_resolve import resolve_model_yaml_snapshot

    out.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []
    try:
        heads = gc.verify_head_identities()
        checks.append({"name": "heads", "ok": True, "detail": heads})
    except Exception as exc:  # noqa: BLE001
        checks.append({"name": "heads", "ok": False, "required": True, "detail": str(exc)})

    plan = gc.dry_run_plan()
    checks.append(
        {
            "name": "budget",
            "ok": plan["cost"]["within_budget"] and plan["cost"]["estimate"]["rupees_a100_gst"] <= budget_rupees,
            "required": True,
            "detail": plan["cost"],
        }
    )
    try:
        path = resolve_model_yaml_snapshot(gc.MODEL_NAME, allow_download=allow_download)
        checks.append(
            {
                "name": "qwen_snapshot",
                "ok": True,
                "required": True,
                "detail": {"path": str(path), "revision": gc.QWEN_REVISION, "offline": not allow_download},
            }
        )
    except Exception as exc:  # noqa: BLE001
        checks.append({"name": "qwen_snapshot", "ok": False, "required": True, "detail": str(exc)})

    # Refuse mock / synthetic production markers
    mock_env = os.environ.get("RC_GENERIC_COPYING_MOCK", "")
    checks.append(
        {
            "name": "no_mock_env",
            "ok": mock_env.strip() not in {"1", "true", "yes"},
            "required": True,
            "detail": f"RC_GENERIC_COPYING_MOCK={mock_env!r}",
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
    out: Annotated[Path, typer.Option("--out")] = Path("/tmp/generic_copying/runs/generic_copying"),
    n_items: Annotated[int, typer.Option("--n-items")] = gc.DEFAULT_N_ITEMS,
    n_random: Annotated[int, typer.Option("--n-random")] = gc.DEFAULT_N_RANDOM,
    device: Annotated[str, typer.Option("--device")] = "cuda",
    resume: Annotated[bool, typer.Option("--resume")] = True,
    require_real: Annotated[bool, typer.Option("--require-real")] = True,
    mock: Annotated[bool, typer.Option("--mock", help="CPU tiny tests only")] = False,
    with_generation: Annotated[bool, typer.Option("--with-generation/--no-generation")] = True,
    budget_rupees: Annotated[float, typer.Option("--budget-rupees")] = gc.BUDGET_CEILING_RUPEES,
    tmp_root: Annotated[Optional[Path], typer.Option("--tmp-root")] = None,
) -> None:
    """Run generic copying. Production path refuses --mock when require-real."""
    del tmp_root  # reserved for launcher parity
    _refuse_mock_production(mock=mock, require_real=require_real)
    if require_real and os.environ.get("RC_P1_REQUIRE_REAL", "").strip().lower() in {"1", "true", "yes"}:
        if mock:
            typer.echo("refused: mock under RC_P1_REQUIRE_REAL", err=True)
            raise typer.Exit(code=2)

    out.mkdir(parents=True, exist_ok=True)
    state = out / "STATE"
    state.mkdir(parents=True, exist_ok=True)
    (state / "current_stage.txt").write_text("RUNNING\n")

    # Prefer launcher-exported rate (A30 ₹38.88 or A100 ₹84.24); do not invent installs.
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
        "n_items": n_items,
        "n_random_sets": n_random,
        "with_generation": with_generation,
        "device": "cpu" if mock else device,
        "local_files_only": True,
        "seed": gc.SEED,
        "model": gc.MODEL_NAME,
    }

    t0 = time.time()
    try:
        if mock:
            from rc.exp.phase1.tiny import qwen3_tiny

            loaded = qwen3_tiny(n_layers=4, d_model=32, n_heads=4, n_kv=2, seed=3)
            result = gc.run_generic_copying(
                {**cfg, "n_items": min(n_items, 6), "n_random_sets": min(n_random, 2), "with_generation": False},
                out,
                resume=resume,
                device="cpu",
                loaded=loaded,
            )
        else:
            if require_real:
                os.environ["RC_P1_REQUIRE_REAL"] = "1"
            result = gc.run_generic_copying(cfg, out, resume=resume, device=device)
        runtime = {
            "gpu_wall_seconds": time.time() - t0,
            "budget_rupees": budget_rupees,
            "result_keys": list(result.keys()) if isinstance(result, dict) else [],
        }
        (out / "runtime_report.json").write_text(json.dumps(runtime, indent=2) + "\n")
        (state / "READY").write_text(f"GENERIC_COPYING_COMPLETE {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        (state / "current_stage.txt").write_text("READY\n")
    except Exception as exc:  # noqa: BLE001
        (state / "FAILED").write_text(str(exc) + "\n")
        (state / "current_stage.txt").write_text("FAILED\n")
        raise


if __name__ == "__main__":
    app()
