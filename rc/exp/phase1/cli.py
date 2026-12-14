"""CLI for Phase 1 instruments: ``rc phase1 …``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Optional

import typer

from rc.exp.phase1 import ag, g1, g1b, g2, g2_n1, l1, l1_n3, preflight, r1, r1_nl, w1, w1b
from rc.exp.phase1 import common as c
from rc.gen import r1_competition as r1_gen
from rc.gen import r1_nl as r1_nl_gen

app = typer.Typer(no_args_is_help=True, help="Phase 1: AG G1 G1b G2 G2n1 R1 R1nl L1 L1n3 W1 W1b.")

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
    steps: Annotated[
        Optional[str],
        typer.Option("--steps", help="Space/comma STEPS subset (dependency-aware)."),
    ] = None,
) -> None:
    """Download/verify HF snapshots required by batch∩STEPS; fail before GPU work."""
    result = preflight.run_preflight(
        batch, allow_download=not no_download, out=out, steps=steps,
    )
    typer.echo(json.dumps(result, indent=2, default=str))


@app.command("plan")
def plan_cmd(
    experiment: Annotated[str, typer.Argument(help="AG|G1|G1b|G2|G2n1|R1|R1nl|L1|L1n3|W1|W1b|all")],
) -> None:
    """Print dry-run cells, token positions, primary contrasts, and cost estimates."""
    mapping: dict[str, Any] = {
        "AG": ag.dry_run,
        "G1": g1.dry_run,
        "G1B": g1b.dry_run,
        "G2": g2.dry_run,
        "G2N1": g2_n1.dry_run,
        "R1": r1.dry_run,
        "R1NL": r1_nl.dry_run,
        "L1": l1.dry_run,
        "L1N3": l1_n3.dry_run,
        "W1": w1.dry_run,
        "W1B": w1b.dry_run,
    }
    keys = list(mapping) if experiment.lower() == "all" else [experiment.upper().replace("-", "")]
    # normalize G1b / G2n1 / R1nl / L1n3 / W1b
    alias = {
        "G1B": "G1B", "G2N1": "G2N1", "R1NL": "R1NL", "L1N3": "L1N3", "W1B": "W1B",
    }
    for key in keys:
        key = alias.get(key, key)
        if key not in mapping:
            raise typer.BadParameter(f"unknown experiment {experiment!r}")
        fn = mapping[key]
        plan = fn()
        label = {
            "G1B": "G1b", "G2N1": "G2n1", "R1NL": "R1nl", "L1N3": "L1n3", "W1B": "W1b",
        }.get(key, key)
        typer.echo(f"=== {label}: {plan.get('primary_contrast')}")
        for cell in plan.get("cells") or []:
            typer.echo(f"  {cell['experiment']}/{cell['step']} cell={cell['key']} n={cell['n_items']}")
        est = plan.get("estimate") or {}
        if est:
            typer.echo(
                f"  estimate A30={est.get('hours_a30', 0):.2f}h "
                f"Rs{est.get('rupees_a30_gst', 0):.0f} | "
                f"A100={est.get('hours_a100', 0):.2f}h Rs{est.get('rupees_a100_gst', 0):.0f} "
                f"(GST-inclusive rates)"
            )
        by_fam = plan.get("estimate_by_family") or {}
        for fam_name, fam_est in by_fam.items():
            typer.echo(
                f"  {fam_name}: A100={fam_est.get('hours_a100', 0):.2f}h "
                f"Rs{fam_est.get('rupees_a100_gst', 0):.0f} fwd={fam_est.get('forwards', 0)} "
                f"models={fam_est.get('models')}"
            )
        if key == "AG":
            feas = plan.get("feasibility") or ag.feasibility_report()
            typer.echo(f"  {feas.get('recommendation')}")


@app.command("smoke")
def smoke_cmd(
    experiment: Annotated[str, typer.Argument(help="AG|G1|G2|R1|L1|W1|R1nl")],
    out: OutOpt = Path("store/runs/phase1_smoke"),
) -> None:
    """CPU smoke for one instrument (no model weights)."""
    key = experiment.upper().replace("-", "")
    runners = {
        "AG": ag.run_cpu_smoke,
        "G1": g1.run_cpu_smoke,
        "G2": g2.run_cpu_smoke,
        "R1": r1.run_cpu_smoke,
        "R1NL": r1_nl.run_cpu_smoke,
        "L1": l1.run_cpu_smoke,
        "W1": w1.run_cpu_smoke,
    }
    if key not in runners:
        raise typer.BadParameter(f"unknown experiment {experiment!r}")
    sub = {"R1NL": "r1nl"}.get(key, key.lower())
    result = runners[key](out / sub)
    typer.echo(json.dumps(result, indent=2, sort_keys=True, default=str))


@app.command("ag")
def ag_cmd(
    out: OutOpt = Path("store/runs/phase1_ag"),
    config: Annotated[Optional[Path], typer.Option("--config")] = None,
    dry_run: DryOpt = False,
    resume: ResumeOpt = False,
    device: DeviceOpt = None,
    feasibility: Annotated[
        bool,
        typer.Option("--feasibility", help="Print install/VRAM/1–2 graph probe command; does not run AG."),
    ] = False,
    feasibility_run: Annotated[
        bool,
        typer.Option(
            "--feasibility-run",
            help="Run 1–2 graph GPU probe only. Never the 40-graph / 160-held-out campaign.",
        ),
    ] = False,
    prepare_manifest: Annotated[
        bool,
        typer.Option("--prepare-manifest", help="Write family-disjoint 40/160 input manifest from real stores."),
    ] = False,
) -> None:
    cfg = _cfg(config)
    if prepare_manifest:
        from rc.exp.e0_competence import load_records
        from rc.exp.phase1 import l1_d5_discovery as d5disc
        from rc.exp.phase1 import l1_n3_f5 as f5

        items = cfg.get("items") or cfg.get("exec_items") or "store/exec_status_v3"
        traj = f5.resolve_f5_trajectories_path(cfg)
        if traj is None:
            raise typer.BadParameter("prepare-manifest requires f5_trajectories or F5_TRAJECTORIES")
        recs = load_records(items)
        follow = d5disc.load_dpo_follow_by_pair_id(traj)
        man = ag.build_ag_input_manifest(recs, dpo_follow=follow)
        out.mkdir(parents=True, exist_ok=True)
        dest = out / "ag_input_manifest.json"
        dest.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
        typer.echo(json.dumps({"wrote": str(dest), "n_graphs": man["n_graphs"], "n_held_out": man["n_held_out"], "family_overlap": man["family_overlap"]}, indent=2))
        return
    if feasibility:
        typer.echo(ag.gpu_feasibility_command())
        return
    if feasibility_run:
        cfg = {
            **cfg,
            "feasibility_only": True,
            "n_graphs": 2,
            "n_held_out": 0,
            "allow_synthetic_prompts": False,
        }
    result = ag.run_ag(cfg, out, dry_run_only=dry_run, resume=resume, device=device)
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


@app.command("g1b")
def g1b_cmd(
    out: OutOpt = Path("store/runs/phase1_g1b"),
    config: Annotated[Optional[Path], typer.Option("--config")] = None,
    dry_run: DryOpt = False,
    resume: ResumeOpt = False,
    device: DeviceOpt = None,
) -> None:
    result = g1b.run_g1b(_cfg(config), out, dry_run_only=dry_run, resume=resume, device=device)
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


@app.command("g2n1")
def g2n1_cmd(
    out: OutOpt = Path("store/runs/phase1_g2n1"),
    config: Annotated[Optional[Path], typer.Option("--config")] = None,
    dry_run: DryOpt = False,
    resume: ResumeOpt = False,
    device: DeviceOpt = None,
) -> None:
    result = g2_n1.run_g2n1(_cfg(config), out, dry_run_only=dry_run, resume=resume, device=device)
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


@app.command("r1-recover")
def r1_recover_cmd(
    src: Annotated[Path, typer.Option("--src", help="Source R1 run dir or rows.parquet")],
    out: OutOpt = Path("store/runs/phase1_r1_recovered"),
    verify_dead: Annotated[bool, typer.Option("--verify-dead/--no-verify-dead")] = True,
) -> None:
    """CPU-only: reconstruct followed=float(log_odds>0) into a NEW directory. Preserves source."""
    result = r1.recover_r1_parquet(src, out, verify_dead=verify_dead)
    typer.echo(json.dumps(result, indent=2, default=str))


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


@app.command("r1nl")
def r1nl_cmd(
    out: OutOpt = Path("store/runs/phase1_r1nl"),
    config: Annotated[Optional[Path], typer.Option("--config")] = None,
    dry_run: DryOpt = False,
    resume: ResumeOpt = False,
    device: DeviceOpt = None,
    models: Annotated[str, typer.Option("--models", help="Comma list or 'qwen'/'olmo'.")] = "qwen",
) -> None:
    if models == "qwen":
        model_list = list(r1_nl.QWEN_MODELS)
    elif models == "olmo":
        model_list = list(r1_nl.OLMO_MODELS)
    else:
        model_list = [m.strip() for m in models.split(",") if m.strip()]
    result = r1_nl.run_r1nl(
        _cfg(config), out, dry_run_only=dry_run, resume=resume, device=device, models=model_list,
    )
    typer.echo(json.dumps({k: result[k] for k in result if k != "smoke"}, indent=2, default=str))


@app.command("r1nl-gen")
def r1nl_gen_cmd(
    out: OutOpt = Path("store/r1_nl"),
    n_per_cell: Annotated[int, typer.Option("--n-per-cell")] = c.R1_PAIRS_PER_CELL,
    seed: Annotated[int, typer.Option("--seed")] = r1_nl_gen.DEFAULT_SEED,
    dry_run: DryOpt = False,
) -> None:
    """Generate solver-verified R1 NL-arm items (CPU only)."""
    if dry_run:
        plan = r1_nl_gen.dry_run(n_per_cell=n_per_cell)
        typer.echo(json.dumps(plan, indent=2))
        return
    result = r1_nl_gen.generate_r1_nl(out=out, n_per_cell=n_per_cell, seed=seed)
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
    preflight: Annotated[
        bool,
        typer.Option("--preflight", help="CPU tokenizer alignment matrix only; no GPU."),
    ] = False,
) -> None:
    cfg = _cfg(config)
    if preflight:
        from pathlib import Path as P

        from rc.exp.e0_competence import load_records
        from rc.exp import exec_status_repr as repr_mod
        from rc.exp.phase1 import l1_transitions as l1t

        items = cfg.get("items") or "store/exec_status_v3"
        units = repr_mod.units_from_records(load_records(items), set_name="v3")
        n_pairs = int(cfg.get("n_pairs") or l1.N_PAIRS)
        units = list(units)[: max(n_pairs * 2, 8)]
        report = l1t.preflight_all_transitions(
            list(l1.PATCH_PAIRS),
            units,
            cfg={**cfg, "sft_dpo_common_template": cfg.get("sft_dpo_common_template", True)},
            allow_download=bool(cfg.get("allow_download")),
        )
        out = P(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "alignment_preflight.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        typer.echo(json.dumps(report, indent=2, default=str))
        return
    result = l1.run_l1(cfg, out, dry_run_only=dry_run, resume=resume, device=device)
    typer.echo(json.dumps({k: result[k] for k in result if k != "smoke"}, indent=2, default=str))


@app.command("l1n3")
def l1n3_cmd(
    out: OutOpt = Path("store/runs/phase1_l1n3"),
    config: Annotated[Optional[Path], typer.Option("--config")] = None,
    dry_run: DryOpt = False,
    resume: ResumeOpt = False,
    device: DeviceOpt = None,
) -> None:
    result = l1_n3.run_l1n3(_cfg(config), out, dry_run_only=dry_run, resume=resume, device=device)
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


@app.command("w1b")
def w1b_cmd(
    out: OutOpt = Path("store/runs/phase1_w1b"),
    config: Annotated[Optional[Path], typer.Option("--config")] = None,
    dry_run: DryOpt = False,
    resume: ResumeOpt = False,
    device: DeviceOpt = None,
    flagged: Annotated[Optional[Path], typer.Option("--flagged", help="W1 flagged.json inside finished W1 out")] = None,
    w1_out: Annotated[Optional[Path], typer.Option("--w1-out", help="Finished W1 run dir (preferred)")] = None,
) -> None:
    result = w1b.run_w1b(
        _cfg(config),
        out,
        dry_run_only=dry_run,
        resume=resume,
        device=device,
        flagged_path=flagged,
        w1_out=w1_out,
    )
    typer.echo(json.dumps({k: result[k] for k in result if k != "smoke"}, indent=2, default=str))


def register(parent: typer.Typer) -> None:
    parent.add_typer(app, name="phase1")
