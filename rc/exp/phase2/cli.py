"""Phase 2 CLI: ``rc phase2 …``. Never starts GPUs. Never downloads weights."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Optional

import typer

from rc.exp.phase2 import billing, s1_manifest, s1_runner, s2_runner, s3_contrasts, s4_organism
from rc.exp.phase2 import checkpoints as ck
from rc.exp.phase2 import common as p2common
from rc.exp.phase2 import storage_estimate as est
from rc.exp.phase2 import trajectories as traj
from rc.exp.phase2.panel_trajectories import reconstruct_all, write_reconstruction
from rc.exp.phase2.s1_endpoints import primary_endpoint_spec
from rc.exp.phase2.s1_runner import PRIMARY_SITE_KEYS, PRODUCTION_LAYERS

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
    labels: Annotated[Path, typer.Option("--labels")] = Path("research/p1/outputs/persistence/dead_labels.csv"),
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


@app.command("s1-build-manifest")
def s1_build_manifest(
    source: Annotated[str, typer.Option("--source")] = "counterfactual",
    design: Annotated[str, typer.Option("--design")] = "pilot",
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s1/manifest.json"),
    max_items: Annotated[Optional[int], typer.Option("--max-items")] = None,
    exclude_pilot_families: Annotated[
        bool, typer.Option("--exclude-pilot-families/--no-exclude-pilot-families")
    ] = False,
    pilot_manifest: Annotated[Optional[Path], typer.Option("--pilot-manifest")] = None,
    verify_oracles: Annotated[bool, typer.Option("--verify-oracles/--no-verify-oracles")] = True,
    enrich_historical: Annotated[bool, typer.Option("--enrich-historical/--no-enrich-historical")] = True,
) -> None:
    """Build mandatory production manifest with dataset fingerprints."""
    if source == "val_c":
        man = s1_manifest.build_val_c_stub_manifest()
        s1_manifest.write_manifest(man, out)
        _echo({"wrote": str(out), "status": "PROPOSED_STUB", "n_items": 0, "note": "extract refused until freeze"})
        return
    man = s1_manifest.build_manifest(
        source,
        design=design,
        max_items=max_items,
        enrich_historical=enrich_historical,
        exclude_pilot_families=exclude_pilot_families,
        pilot_manifest_path=pilot_manifest,
        verify_oracles=verify_oracles,
    )
    s1_manifest.write_manifest(man, out)
    _echo(
        {
            "wrote": str(out),
            "source": man.source,
            "design": man.design,
            "n_items": len(man.items),
            "n_pairs": man.n_pairs,
            "discovery_families": len(man.discovery_families),
            "evaluation_families": len(man.evaluation_families),
            "fingerprints": man.fingerprints,
            "notes": {
                k: man.notes.get(k)
                for k in ("oracle_verification", "pilot_family_exclusion", "enriched")
                if k in man.notes
            },
        }
    )


@app.command("s1-preflight-checkpoints")
def s1_preflight_checkpoints(
    checkpoints: Annotated[str, typer.Option("--checkpoints")] = "SFT,DPO,RLVR,final",
    manifest: Annotated[Optional[Path], typer.Option("--manifest")] = None,
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s1/preflight_checkpoints.json"),
) -> None:
    """Offline validate every requested checkpoint (revision, shards, tok, sites)."""
    from rc.exp.phase2.s1_preflight import preflight_checkpoints

    ckpts = [c.strip() for c in checkpoints.split(",") if c.strip()]
    _echo(preflight_checkpoints(ckpts, manifest_path=manifest, out_path=out))


@app.command("s1-production-extract")
def s1_production_extract(
    manifest: Annotated[Path, typer.Option("--manifest")],
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s1_prod"),
    device: Annotated[str, typer.Option("--device")] = "cuda",
    design: Annotated[str, typer.Option("--design")] = "pilot",
    checkpoints: Annotated[str, typer.Option("--checkpoints")] = "SFT,DPO,RLVR,final",
    layers: Annotated[str, typer.Option("--layers")] = "",
    resume: Annotated[bool, typer.Option("--resume/--no-resume")] = True,
    budget_rupees: Annotated[float, typer.Option("--budget-rupees")] = 250.0,
    deadline: Annotated[Optional[Path], typer.Option("--deadline")] = None,
) -> None:
    """Real production extract: offline pins, mandatory manifest, no empty fallback."""
    ckpts = tuple(c.strip() for c in checkpoints.split(",") if c.strip())
    layer_t = tuple(int(x) for x in layers.split(",") if x.strip()) if layers.strip() else PRODUCTION_LAYERS
    cfg = s1_runner.S1Config(
        out_dir=out,
        mode="production",
        design=design,
        checkpoints=ckpts,
        layers=layer_t,
        resume=resume,
        allow_download=False,
        budget_rupees=budget_rupees,
        manifest_path=manifest,
        device=device,
        site_keys=PRIMARY_SITE_KEYS,
        deadline_path=deadline,
    )
    _echo(s1_runner.run_production_extract(cfg))


@app.command("s1-production-plumbing")
def s1_production_plumbing(
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s1_plumbing"),
    design: Annotated[str, typer.Option("--design")] = "pilot",
) -> None:
    """CPU tiny-model end-to-end through the production path (injected loader). Not scientific."""
    from rc.exp.phase1.tiny import qwen3_tiny

    man_path = out / "manifest.json"
    man = s1_manifest.build_counterfactual_manifest(design=design)
    # Shrink for CPU plumbing: first 4 pairs (8 items)
    keep_pairs = sorted({m.pair_id for m in man.items})[:4]
    man.items = [m for m in man.items if m.pair_id in keep_pairs]
    man.n_pairs = len(keep_pairs)
    man.notes["plumbing_subset_pairs"] = keep_pairs
    # Re-fingerprint after subset
    import hashlib
    from dataclasses import asdict

    canon = json.dumps(
        [asdict(m) for m in sorted(man.items, key=lambda x: x.item_id)],
        sort_keys=True,
        separators=(",", ":"),
    )
    man.fingerprints["counterfactual_items_sha256"] = hashlib.sha256(canon.encode()).hexdigest()
    s1_manifest.write_manifest(man, man_path)

    loaded_holder: dict = {}

    def _tiny_loader(model_name: str, *, device: str = "cpu"):
        # Ignore pin name; one tiny stand-in for plumbing only.
        if "tiny" not in loaded_holder:
            loaded_holder["tiny"] = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=0)
        return loaded_holder["tiny"]

    cfg = s1_runner.S1Config(
        out_dir=out,
        mode="production_plumbing",
        design=design,
        checkpoints=("SFT", "DPO"),  # two pins for load/release plumbing
        layers=(0, 1),
        resume=True,
        allow_download=False,
        budget_rupees=40.0,
        manifest_path=man_path,
        device="cpu",
        site_keys=PRIMARY_SITE_KEYS,
    )
    result = s1_runner.run_production_extract(cfg, loader=_tiny_loader)
    from rc.exp.phase2.s1_verify import run_probe_plumbing, verify_activation_cache

    expected = len(man.items) * 2  # SFT+DPO
    # Place manifest at run root for archive verify
    import shutil

    shutil.copy(man_path, out / "manifest.json")
    probes = run_probe_plumbing(
        run_dir=out,
        manifest_path=out / "manifest.json",
        checkpoint="SFT",
        layer=0,
        site="use",
        min_families_for_estimate=2,
    )
    acts = verify_activation_cache(
        out,
        manifest_path=out / "manifest.json",
        checkpoints=("SFT", "DPO"),
        layers=(0, 1),
        expected_entries=expected,
    )
    archive = s1_runner.collect_scientific_archive(
        out,
        manifest_path=out / "manifest.json",
        checkpoints=("SFT", "DPO"),
        expected_entries=expected,
    )
    _echo({"extract": result, "probes": probes, "activations": acts, "archive": archive})


@app.command("s1-fit-probes")
def s1_fit_probes(
    cache: Annotated[Path, typer.Option("--cache")],
    manifest: Annotated[Path, typer.Option("--manifest")],
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s1_probes"),
    checkpoint: Annotated[str, typer.Option("--checkpoint")] = "SFT",
    layer: Annotated[int, typer.Option("--layer")] = 16,
    site: Annotated[str, typer.Option("--site")] = "use",
) -> None:
    _echo(
        s1_runner.fit_probes_from_cache(
            cache_dir=cache,
            manifest_path=manifest,
            out_dir=out,
            checkpoint=checkpoint,
            layer=layer,
            site=site,
        )
    )


@app.command("s1-verify-activations")
def s1_verify_activations(
    run_dir: Annotated[Path, typer.Option("--run-dir")],
    manifest: Annotated[Path, typer.Option("--manifest")],
    checkpoints: Annotated[str, typer.Option("--checkpoints")] = "SFT,DPO,RLVR,final",
    expected_entries: Annotated[int, typer.Option("--expected-entries")] = 72,
) -> None:
    from rc.exp.phase2.s1_verify import verify_activation_cache

    ckpts = [c.strip() for c in checkpoints.split(",") if c.strip()]
    _echo(
        verify_activation_cache(
            run_dir,
            manifest_path=manifest,
            checkpoints=ckpts,
            expected_entries=expected_entries,
        )
    )


@app.command("s1-probe-plumbing")
def s1_probe_plumbing(
    run_dir: Annotated[Path, typer.Option("--run-dir")],
    manifest: Annotated[Path, typer.Option("--manifest")],
    checkpoint: Annotated[str, typer.Option("--checkpoint")] = "SFT",
    layer: Annotated[int, typer.Option("--layer")] = 0,
    site: Annotated[str, typer.Option("--site")] = "use",
) -> None:
    from rc.exp.phase2.s1_verify import run_probe_plumbing

    _echo(
        run_probe_plumbing(
            run_dir=run_dir,
            manifest_path=manifest,
            checkpoint=checkpoint,
            layer=layer,
            site=site,
        )
    )


@app.command("s1-archive")
def s1_archive(
    run_dir: Annotated[Path, typer.Option("--run-dir")],
    manifest: Annotated[Optional[Path], typer.Option("--manifest")] = None,
    checkpoints: Annotated[str, typer.Option("--checkpoints")] = "SFT,DPO,RLVR,final",
    expected_entries: Annotated[Optional[int], typer.Option("--expected-entries")] = None,
) -> None:
    ckpts = tuple(c.strip() for c in checkpoints.split(",") if c.strip())
    _echo(
        s1_runner.collect_scientific_archive(
            run_dir,
            manifest_path=manifest,
            checkpoints=ckpts,
            expected_entries=expected_entries,
        )
    )


@app.command("s1-science-budget")
def s1_science_budget() -> None:
    """S1 scientific residual budget after engineering pilot (planning only)."""
    from rc.exp.phase2.s1_science import science_budget_plan

    _echo(science_budget_plan())


@app.command("s1-science-dry-run")
def s1_science_dry_run(
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s1_science_dry"),
    pilot_manifest: Annotated[Optional[Path], typer.Option("--pilot-manifest")] = None,
) -> None:
    """CPU dry-run of scientific production plan (no extract, no confirmatory claims)."""
    from rc.exp.phase2.s1_science import ARTIFACT_SCIENTIFIC_ANALYSIS, science_budget_plan

    out.mkdir(parents=True, exist_ok=True)
    man_path = out / "manifest.json"
    man = s1_manifest.build_manifest(
        "counterfactual",
        design="production",
        exclude_pilot_families=bool(pilot_manifest),
        pilot_manifest_path=pilot_manifest,
        verify_oracles=True,
    )
    s1_manifest.write_manifest(man, man_path)
    budget = science_budget_plan()
    payload = {
        "study": "S1",
        "mode": "science_dry_run",
        "artifact_class": ARTIFACT_SCIENTIFIC_ANALYSIS,
        "result_status": "NO_EXPERIMENTAL_RESULTS",
        "manifest": str(man_path),
        "n_items": len(man.items),
        "n_pairs": man.n_pairs,
        "discovery_families": man.discovery_families,
        "evaluation_families": man.evaluation_families,
        "budget": budget,
        "primary_endpoint": primary_endpoint_spec(),
        "git_commit": p2common.git_commit() if hasattr(p2common, "git_commit") else None,
        "note": "Engineering pilot artifacts are not scientific results.",
    }
    from rc.common.manifest import git_commit

    payload["git_commit"] = git_commit()
    (out / "s1_science_dry_run.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    _echo(payload)


@app.command("s1-science-probes")
def s1_science_probes(
    cache: Annotated[Path, typer.Option("--cache")],
    manifest: Annotated[Path, typer.Option("--manifest")],
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s1_science_probes"),
    checkpoint: Annotated[str, typer.Option("--checkpoint")] = "SFT",
    allow_confirmatory: Annotated[bool, typer.Option("--allow-confirmatory/--no-allow-confirmatory")] = False,
) -> None:
    """Discovery layer selection + frozen eval probes (non-confirmatory by default)."""
    from rc.exp.phase2.s1_science import run_scientific_probe_pipeline

    _echo(
        run_scientific_probe_pipeline(
            cache_dir=cache,
            manifest_path=manifest,
            out_dir=out,
            checkpoint=checkpoint,
            allow_confirmatory=allow_confirmatory,
        )
    )


@app.command("s1-verify-oracles")
def s1_verify_oracles(manifest: Annotated[Path, typer.Option("--manifest")]) -> None:
    from rc.exp.phase2.s1_oracle import verify_manifest_oracles

    man = s1_manifest.load_manifest(manifest)
    _echo(verify_manifest_oracles(man.items))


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


@app.command("s2-science-budget")
def s2_science_budget() -> None:
    from rc.exp.phase2.s2_production import science_budget_plan

    _echo(science_budget_plan())


@app.command("s2-science-mock-tiny")
def s2_science_mock_tiny(
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s2_science_mock"),
    n_pairs: Annotated[int, typer.Option("--n-pairs")] = 8,
) -> None:
    """CPU tiny S2 arm battery with independent oracles (not scientific results)."""
    from rc.exp.phase2.s2_production import run_tiny_science

    _echo(run_tiny_science(out, n_pairs=n_pairs))


@app.command("s2-science-production")
def s2_science_production(
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s2_science"),
    checkpoint: Annotated[str, typer.Option("--checkpoint")] = "SFT",
    device: Annotated[str, typer.Option("--device")] = "cuda",
    n_pairs: Annotated[int, typer.Option("--n-pairs")] = 40,
    s1_discovery_selection: Annotated[Optional[Path], typer.Option("--s1-discovery-selection")] = None,
    allow_confirmatory: Annotated[bool, typer.Option("--allow-confirmatory/--no-allow-confirmatory")] = False,
    budget_rupees: Annotated[float, typer.Option("--budget-rupees")] = 350.0,
) -> None:
    """S2 production interchange. Confirmatory requires S1 discovery selection."""
    from rc.exp.phase2.s2_production import S2ScienceConfig, run_science_production

    cfg = S2ScienceConfig(
        out_dir=out,
        checkpoint=checkpoint,
        device=device,
        n_pairs=n_pairs,
        s1_discovery_selection=s1_discovery_selection,
        allow_confirmatory=allow_confirmatory,
        budget_rupees=budget_rupees,
    )
    _echo(run_science_production(cfg))


@app.command("s3-dry-run")
def s3_dry_run(
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s3_dry"),
    n_items: Annotated[int, typer.Option("--n-items")] = 120,
) -> None:
    _echo(s3_contrasts.dry_run_with_contrasts(n_items=n_items, out_dir=out))


@app.command("s3-compare-caches")
def s3_compare_caches(
    cache: Annotated[Path, typer.Option("--cache")],
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s3_compare"),
    checkpoint_a: Annotated[str, typer.Option("--checkpoint-a")] = "SFT",
    checkpoint_b: Annotated[str, typer.Option("--checkpoint-b")] = "final",
    layer: Annotated[int, typer.Option("--layer")] = 16,
    site: Annotated[str, typer.Option("--site")] = "use",
) -> None:
    """Compare real S1 caches; refuses missing revision/family/site metadata."""
    _echo(
        s3_contrasts.compare_s1_caches(
            cache,
            checkpoint_a=checkpoint_a,
            checkpoint_b=checkpoint_b,
            layer=layer,
            site=site,
            out_dir=out,
        )
    )


@app.command("s3-science-budget")
def s3_science_budget() -> None:
    from rc.exp.phase2.s3_production import science_budget_plan

    _echo(science_budget_plan())


@app.command("s3-science-analysis")
def s3_science_analysis(
    cache: Annotated[Path, typer.Option("--cache")],
    out: Annotated[Path, typer.Option("--out")] = Path("store/runs/phase2_s3_science"),
    checkpoint_a: Annotated[str, typer.Option("--checkpoint-a")] = "SFT",
    checkpoint_b: Annotated[str, typer.Option("--checkpoint-b")] = "final",
    layer: Annotated[int, typer.Option("--layer")] = 16,
    site: Annotated[str, typer.Option("--site")] = "use",
    s2_causal_delta: Annotated[Optional[float], typer.Option("--s2-causal-delta")] = None,
) -> None:
    """S3 H1–H5 adjudication on S1 caches (provisional; geometry alone ≠ mechanism)."""
    from rc.exp.phase2.s3_production import run_s3_analysis

    _echo(
        run_s3_analysis(
            cache,
            out_dir=out,
            checkpoint_a=checkpoint_a,
            checkpoint_b=checkpoint_b,
            layer=layer,
            site=site,
            s2_causal_delta=s2_causal_delta,
        )
    )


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
            "spec": "research/phase2/S1_PRODUCTION_SPEC.md",
            "requirements": [
                "family-disjoint from historical 320, Panel A, Panel B, sealed E2 test",
                "lock mechanistic predictions before inspecting Val-C outcomes",
                "immutable discovery/evaluation SHA256 manifest",
            ],
            "feasibility": {
                "n_items": "120-200",
                "matched_pairs": ">=40",
                "n_families_target": 30,
                "precision_note": "clustered SE ~0.09 at p=0.7 with n_families=30",
            },
            "claim_boundary": "Panel A/B already seen — not fresh confirmation",
            "do_not_generate_or_inspect_outcomes": True,
        }
    )


@app.command("commands")
def commands_cmd() -> None:
    """Exact per-study commands (CPU / production / dry)."""
    _echo(
        {
            "S1_engineering_pilot": [
                "uv run rc phase2 s1-build-manifest --source counterfactual --design pilot --out store/runs/phase2_s1_jl/pilot_manifest.json",
                "PINNED_IMPL_COMMIT=<sha> ALLOW_PHASE2_GPU_START=1 GPU_SKU=A30 RUPEES_PER_HOUR=38.88 BUDGET_RUPEES=40 ./scripts/launch_phase2_s1_jarvis.sh start-and-watch",
            ],
            "S1_scientific_production": [
                "uv run rc phase2 s1-science-dry-run --out store/runs/phase2_s1_science_dry",
                "uv run rc phase2 s1-build-manifest --source counterfactual --design production --exclude-pilot-families --pilot-manifest store/runs/phase2_s1_jl/pilot_manifest.json --out store/runs/phase2_s1_science/manifest.json",
                "uv run rc phase2 s1-build-manifest --source historical --out store/runs/phase2_s1_science/historical_manifest.json",
                "uv run rc phase2 s1-build-manifest --source panel_a --out store/runs/phase2_s1_science/panel_a_manifest.json",
                "uv run rc phase2 s1-build-manifest --source panel_b --out store/runs/phase2_s1_science/panel_b_manifest.json",
                "PINNED_IMPL_COMMIT=<sha> ALLOW_PHASE2_SCIENCE_GPU_START=1 ./scripts/launch_phase2_s1_science_jarvis.sh start-and-watch",
                "uv run rc phase2 s1-science-probes --cache PATH/cache --manifest PATH/manifest.json --out store/runs/phase2_s1_science_probes",
            ],
            "S1_local_plumbing": [
                "uv run rc phase2 s1-production-plumbing --out store/runs/phase2_s1_plumbing",
            ],
            "S1": [
                "uv run rc phase2 reconstruct-trajectories",
                "uv run rc phase2 s1-endpoint",
                "uv run rc phase2 s1-science-budget",
                "uv run rc phase2 s1-dry-run --design pilot",
                "uv run rc phase2 s1-mock-tiny",
            ],
            "S2": [
                "uv run rc phase2 s2-dry-run",
                "uv run rc phase2 s2-mock-tiny",
            ],
            "S3": [
                "uv run rc phase2 s3-dry-run",
                "uv run rc phase2 s3-compare-caches --cache store/runs/phase2_s1_prod/cache",
            ],
            "S4": ["uv run rc phase2 s4-smoke --steps 20"],
            "ops": ["uv run rc phase2 billing", "uv run rc phase2 estimate all", "uv run rc phase2 pins"],
            "site_layer_policy": {
                "sites": list(PRIMARY_SITE_KEYS),
                "layers": list(PRODUCTION_LAYERS),
            },
            "collision_policy": {
                "engineering_dirs": ["store/runs/phase2_s1_jl", "/home/cr_a/phase2_s1/runs"],
                "science_dirs": ["store/runs/phase2_s1_science", "/home/cr_a/phase2_s1_science/runs"],
                "note": "Science launcher never shares RUN_ID/STATE/JL_OUT with engineering pilot",
            },
        }
    )
