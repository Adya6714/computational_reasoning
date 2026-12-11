"""``rc repr`` commands: jlens-fit, race, helix-fit, helix-patch, neurons-rank, neurons-ablate.

Every command writes ``<out>/manifest.json`` before work, supports ``--dry-run``, and records
sha256 checksums of outputs. Inputs default to E0 / E2 run folders. Labels come only from
program execution (``triad_rule``, E0 rivals), never from an LLM.

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer
import yaml

from rc.common.hashing import sha256_file
from rc.common.manifest import finish_manifest, write_manifest
from rc.common.resume import append_jsonl, filter_pending_rows, read_jsonl_ids
from rc.repr import helix, jlens, lookback, neurons, prep

app = typer.Typer(no_args_is_help=True, help="Representation analyses: helix, J-lens, MLP neurons, lookbacks.")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPR = ROOT / "configs" / "campaigns" / "repr_smoke.yaml"
DEFAULT_MODEL = "pythia-70m-deduped"

ConfigOpt = Annotated[Path, typer.Option("--config", exists=True, dir_okay=False, help="Campaign YAML.")]
OutOpt = Annotated[Path, typer.Option("--out", file_okay=False, help="Output directory (manifest.json goes here).")]
DryOpt = Annotated[bool, typer.Option("--dry-run", help="Print hours/rupees; write nothing; load no GPU weights.")]


def _repr_measured_prompt_tokens(cfg: dict[str, Any]) -> float | None:
    """Mean P1b prompt length on v2 E2 units or frozen E0-v2 items, Qwen3-4B tokenizer."""
    try:
        from rc.gen.align import load_tokenizer

        tok = load_tokenizer(local_only=True)
    except Exception:
        return None
    units = ROOT / "store" / "dev_v2" / "e2_units" / "triads_e2.jsonl.zst"
    if units.is_file():
        try:
            from rc.exp.e2_interchange import program_positions, read_triads

            triads = read_triads(units)
            pid = str(cfg.get("prompt_id", "P1b"))
            lengths = [len(program_positions(tok, t.recipient.program, prompt_id=pid)[0]) for t in triads]
            if lengths:
                return float(sum(lengths) / len(lengths))
        except Exception:
            pass
    return None


def _load_cfg(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise typer.BadParameter(f"{path} must contain a YAML mapping")
    return cfg


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
        f.write("\n")


def _echo_sha(path: Path) -> None:
    typer.echo(f"  {path.name}: {path}  sha256 {sha256_file(path)}")


def _model_name(cfg: dict[str, Any]) -> str:
    return str(cfg.get("model", DEFAULT_MODEL))


def _dry_table(rows: list[dict[str, Any]]) -> None:
    typer.echo(f"{'command':18s} {'gpu_hours':>10s} {'Rs_gst':>10s} note")
    for r in rows:
        typer.echo(
            f"{r['command']:18s} {r.get('gpu_hours', 0):10.3f} "
            f"{r.get('rupees_with_gst', r.get('rupees_gst', 0)):10.0f} {r.get('note', '')}"
        )


@app.command("jlens-fit")
def jlens_fit_cmd(
    out: Annotated[Path | None, typer.Option("--out", file_okay=False)] = None,
    config: ConfigOpt = DEFAULT_REPR,
    dry_run: DryOpt = False,
    n_prompts: Annotated[int, typer.Option(help="Generic prompts for the VJP fit.")] = 64,
    seed: Annotated[int, typer.Option()] = 0,
    model: Annotated[str | None, typer.Option(help="Model config name.")] = None,
    device: Annotated[str, typer.Option()] = "cpu",
) -> None:
    """Fit per-layer J-lens rows by autograd VJP; write ``jlens_L*.npz`` + sha256 sidecars."""
    cfg = _load_cfg(config)
    name = model or _model_name(cfg)
    n_layers = int(cfg.get("n_layers", 36))
    cost = jlens.dry_run_cost(
        n_prompts=int(cfg.get("jlens", {}).get("n_prompts", n_prompts)),
        n_layers=n_layers,
        n_tokens_K=int(cfg.get("jlens", {}).get("n_tokens_K", 30)),
    )
    if dry_run:
        _dry_table([{"command": "jlens-fit", **cost}])
        return
    if out is None:
        raise typer.BadParameter("--out is required unless --dry-run")
    run_config = {**cfg, "command": "jlens-fit", "model": name, "device": device, "n_prompts": n_prompts}
    manifest = write_manifest(out, run_config)
    typer.echo(f"manifest: {manifest}")

    from rc.run import model as model_mod

    meta_path = out / "jlens_meta.json"
    if meta_path.is_file():
        typer.echo(f"resume: skip jlens-fit; {meta_path.name} already present")
        finish_manifest(manifest)
        return
    loaded = model_mod.load(model_mod.load_cfg(name, device=device, dtype="float32"), local_files_only=True)
    prompts = jlens.generic_prompt_ids(loaded.tok, n=n_prompts, seed=seed)
    token_ids = jlens.default_target_token_ids(loaded.tok)
    lenses = jlens.estimate_jlens_on_prompts(loaded, prompts, token_ids=token_ids)
    unembed = loaded.model.get_output_embeddings().weight.detach().float().cpu().numpy()
    np.save(out / "wu.npy", unembed.astype(np.float32))
    _echo_sha(out / "wu.npy")
    files_meta: dict[str, dict[str, str]] = {}
    meta: dict[str, Any] = {
        "token_ids": token_ids, "n_prompts": n_prompts, "layers": sorted(lenses), "files": files_meta,
    }
    for L, lens in sorted(lenses.items()):
        path = out / f"jlens_L{L}.npy"
        if path.is_file():
            typer.echo(f"resume: skip existing {path.name}")
            files_meta[f"L{L}"] = {"path": str(path), "sha256": sha256_file(path)}
            continue
        path = jlens.save_jlens(lens, out)
        files_meta[f"L{L}"] = {"path": str(path), "sha256": lens.sha256}
        _echo_sha(path)
        _echo_sha(path.with_suffix(".json"))
    _write_json(meta_path, meta)
    _echo_sha(meta_path)
    finish_manifest(manifest)


@app.command("prep-race")
def prep_race_cmd(
    out: Annotated[Path | None, typer.Option("--out", file_okay=False)] = None,
    config: ConfigOpt = DEFAULT_REPR,
    dry_run: DryOpt = False,
    runs: Annotated[Path | None, typer.Option("--runs", help="E0 run folder or cache directory.")] = None,
    model: Annotated[str | None, typer.Option(help="Model config name for the tokenizer.")] = None,
) -> None:
    """Write race_rows.jsonl from the E0 cache (CPU residuals + E0 labels)."""
    cfg = _load_cfg(config)
    n_items = int((cfg.get("items") or {}).get("n", 3000) or 3000)
    if runs is not None:
        try:
            layout = prep.e0_layout(runs)
            from rc.run import cache as run_cache

            idx = run_cache.read_index(layout["cache_dir"])
            if len(idx):
                n_items = int(len(idx))
        except Exception:
            pass
    cost = prep.race_rows_dry_run_cost(n_items=n_items, n_layers=int(cfg.get("n_layers", 36)))
    if dry_run:
        _dry_table([{"command": "prep-race", **cost}])
        typer.echo(
            f"prep-race dry-run: {n_items} items, CPU ~{cost['cpu_hours']:.3f} h, "
            f"gpu_hours {cost['gpu_hours']:.3f}, Rs {cost['rupees_with_gst']:.0f}"
        )
        return
    if out is None or runs is None:
        raise typer.BadParameter("--out and --runs are required unless --dry-run")
    run_config = {**cfg, "command": "prep-race", "runs": str(runs), "device": "cpu"}
    manifest = write_manifest(out, run_config)
    typer.echo(f"manifest: {manifest}")
    dest = Path(runs) / "race_rows.jsonl"
    if Path(runs).name == "cache":
        dest = Path(runs).parent / "race_rows.jsonl"
    path = prep.write_race_rows(runs, dest=dest, model_name=model or _model_name(cfg), echo=typer.echo)
    _echo_sha(path)
    finish_manifest(manifest)


@app.command("prep-neurons")
def prep_neurons_cmd(
    out: Annotated[Path | None, typer.Option("--out", file_okay=False)] = None,
    config: ConfigOpt = DEFAULT_REPR,
    dry_run: DryOpt = False,
    runs: Annotated[Path | None, typer.Option("--runs", help="E0 run folder with cache and items.")] = None,
    model: Annotated[str | None, typer.Option(help="Model config name.")] = None,
    device: Annotated[str, typer.Option()] = "cuda",
    n_items: Annotated[int | None, typer.Option("--n-items", help="Cap on stale_wrong items.")] = None,
) -> None:
    """Write neuron_attr.npz: stale/none MLP acts times margin grads (GPU grad passes)."""
    cfg = _load_cfg(config)
    n = int(n_items if n_items is not None else cfg.get("neurons", {}).get("n_items", 400))
    cost = prep.neuron_attr_dry_run_cost(n_items=n, n_layers=int(cfg.get("n_layers", 36)))
    if dry_run:
        _dry_table([{"command": "prep-neurons", **cost}])
        typer.echo(
            f"prep-neurons dry-run: {n} items, gpu_hours {cost['gpu_hours']:.3f}, "
            f"Rs_gst {cost['rupees_with_gst']:.1f}"
        )
        return
    if out is None or runs is None:
        raise typer.BadParameter("--out and --runs are required unless --dry-run")
    name = model or _model_name(cfg)
    run_config = {
        **cfg, "command": "prep-neurons", "runs": str(runs), "model": name,
        "device": device, "n_items": n,
    }
    manifest = write_manifest(out, run_config)
    typer.echo(f"manifest: {manifest}")
    dest = Path(runs) / "neuron_attr.npz"
    if Path(runs).name == "cache":
        dest = Path(runs).parent / "neuron_attr.npz"
    path = prep.write_neuron_attr(
        runs, dest=dest, model_name=name, device=device, n_items=n,
        prompt_id=str(cfg.get("prompt_id", "P1b")), echo=typer.echo,
    )
    _echo_sha(path)
    finish_manifest(manifest)


@app.command("race")
def race_cmd(
    out: Annotated[Path | None, typer.Option("--out", file_okay=False)] = None,
    config: ConfigOpt = DEFAULT_REPR,
    dry_run: DryOpt = False,
    runs: Annotated[Path | None, typer.Option("--runs", help="E0 run folder with cached resid / scores.")] = None,
    jlens_dir: Annotated[Path | None, typer.Option("--jlens", help="Directory of jlens_L*.npz.")] = None,
    layer: Annotated[int | None, typer.Option(help="Layer to summarise (default: all fitted).")] = None,
) -> None:
    """Number race: true-vs-stale J-lens margins on first-digit-filtered items; vs logit lens."""
    cfg = _load_cfg(config)
    cost = jlens.dry_run_cost(n_prompts=0, n_layers=int(cfg.get("n_layers", 36)), n_tokens_K=1)
    cost["gpu_hours"] = 0.05
    cost["rupees_with_gst"] = 0.05 * 84 * 1.18
    cost["note"] = "offline on cached resid + fitted J; tiny GPU if resid missing"
    if dry_run:
        _dry_table([{"command": "race", **cost}])
        return
    if out is None:
        raise typer.BadParameter("--out is required unless --dry-run")
    if jlens_dir is None or runs is None:
        raise typer.BadParameter("--jlens and --runs are required unless --dry-run")
    run_config = {**cfg, "command": "race", "runs": str(runs), "jlens": str(jlens_dir), "device": "cpu"}
    manifest = write_manifest(out, run_config)
    typer.echo(f"manifest: {manifest}")

    # Expect a JSONL of pre-extracted rows: h, true_token, stale_token, trial, family.
    rows_path = Path(runs) / "race_rows.jsonl"
    if not rows_path.is_file():
        raise typer.BadParameter(
            f"missing {rows_path}; run `rc repr prep-race --runs {runs}` to write race_rows.jsonl from the E0 cache"
        )
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    filtered = jlens.filter_first_digit_items(
        [{"true_value": r.get("true_value", r.get("true_token")),
          "stale_value": r.get("stale_value", r.get("stale_token")), **r} for r in rows]
    )
    lenses: dict[int, jlens.JLens] = {}
    for path in sorted(Path(jlens_dir).glob("jlens_L*.npz")):
        L = int(path.stem.split("_L")[-1])
        if layer is not None and L != layer:
            continue
        lenses[L] = jlens.load_jlens(jlens_dir, L)
    W_U = jlens.load_unembed(jlens_dir, model_name=_model_name(cfg))
    table = jlens.number_race_table(W_U, lenses, filtered["kept"])
    summary = {
        "filter": filtered["log"],
        "n_scores": len(table),
        "by_layer": {},
        "logit_lens_by_layer": {},
        "sanity": jlens.jlens_sanity_check(table),
    }
    for L in sorted(lenses):
        summary["by_layer"][str(L)] = jlens.compare_persist_vs_switch(table, layer=L, n_boot=400, seed=0)
        summary["logit_lens_by_layer"][str(L)] = jlens.compare_persist_vs_switch(
            table, layer=L, method=jlens.LOGIT_LENS, n_boot=400, seed=0,
        )
    typer.echo(f"jlens sanity: {summary['sanity']['status']} ({summary['sanity']['reason']})")
    sanity_path = out / "jlens_sanity.json"
    if not sanity_path.is_file():
        _write_json(sanity_path, summary["sanity"])
    _echo_sha(sanity_path)
    out_scores = out / "race_scores.jsonl"
    done = read_jsonl_ids(out_scores)
    pending = filter_pending_rows(
        [{**row, "unit_id": row.get("unit_id") or f"L{row.get('layer')}|{row.get('trial', i)}|{row.get('family', '')}"}
         for i, row in enumerate(table)],
        done,
    )
    if pending:
        append_jsonl(out_scores, pending)
        typer.echo(f"race: appended {len(pending)} rows ({len(done)} already present)")
    else:
        typer.echo(f"race: resume skip; {len(done)} rows already present")
    summary_path = out / "race_summary.json"
    if not summary_path.is_file():
        _write_json(summary_path, summary)
    _echo_sha(out_scores)
    _echo_sha(summary_path)
    finish_manifest(manifest)


@app.command("helix-fit")
def helix_fit_cmd(
    out: Annotated[Path | None, typer.Option("--out", file_okay=False)] = None,
    config: ConfigOpt = DEFAULT_REPR,
    dry_run: DryOpt = False,
    runs: Annotated[Path | None, typer.Option("--runs", help="E0 run folder with resid cache arrays.")] = None,
) -> None:
    """Fit helix / PCA / shuffled baselines on cached residuals (CPU)."""
    cfg = _load_cfg(config)
    cost = helix.dry_run_cost(
        n_items=int(cfg.get("helix", {}).get("n_items", 1200)),
        n_layers=int(cfg.get("n_layers", 36)),
        n_triads=0,
    )
    if dry_run:
        _dry_table([{
            "command": "helix-fit",
            "gpu_hours": 0.0,
            "rupees_with_gst": 0.0,
            "note": cost["note"],
        }])
        return
    if out is None or runs is None:
        raise typer.BadParameter("--out and --runs are required unless --dry-run")
    run_config = {**cfg, "command": "helix-fit", "runs": str(runs), "device": "cpu"}
    manifest = write_manifest(out, run_config)
    typer.echo(f"manifest: {manifest}")
    summary_path = out / "helix_summary.json"
    fits_path = out / "helix_fits.npz"
    if summary_path.is_file() and fits_path.is_file():
        typer.echo("resume: skip helix-fit; summary + fits already present")
        finish_manifest(manifest)
        return
    acts_path = Path(runs) / "helix_acts.npz"
    if not acts_path.is_file():
        raise typer.BadParameter(f"missing {acts_path}")
    data = np.load(acts_path)
    acts, values = data["acts"], data["values"]
    layers = [int(x) for x in data["layers"]]
    positions = [str(x) for x in data["positions"]]
    fits = helix.fit_helix_grid(acts, values, layers, positions, seed=int(cfg.get("seed", 0)))
    summary = helix.summarise_fits(fits)
    # Persist R bases for helix-patch.
    payload = {
        "summary": summary,
        "fits": [
            {
                "layer": f.layer, "position": f.position, "r2_helix": f.r2_helix,
                "r2_pca": f.r2_pca, "r2_shuffled": f.r2_shuffled, "n": f.n,
                "sha256": __import__("hashlib").sha256(f.R.tobytes()).hexdigest(),
            }
            for f in fits
        ],
    }
    arrays: dict[str, np.ndarray] = {}
    for f in fits:
        arrays[f"R_L{f.layer}_{f.position}"] = f.R.astype(np.float32)
        arrays[f"mean_L{f.layer}_{f.position}"] = f.mean.astype(np.float32)
    # np.savez_compressed kwargs are arrays; mypy's stub types them as bools.
    if not fits_path.is_file():
        np.savez_compressed(fits_path, **arrays)  # type: ignore[arg-type]
    if not summary_path.is_file():
        _write_json(summary_path, payload)
    _echo_sha(fits_path)
    _echo_sha(summary_path)
    finish_manifest(manifest)


@app.command("helix-patch")
def helix_patch_cmd(
    out: Annotated[Path | None, typer.Option("--out", file_okay=False)] = None,
    config: ConfigOpt = DEFAULT_REPR,
    dry_run: DryOpt = False,
    runs: Annotated[Path | None, typer.Option("--runs", help="E2 run / triad folder.")] = None,
    helix_dir: Annotated[Path | None, typer.Option("--helix", help="Directory with helix_fits.npz.")] = None,
    model: Annotated[str | None, typer.Option()] = None,
    device: Annotated[str, typer.Option()] = "cpu",
) -> None:
    """Swap helix subspace (or its complement) at the frozen E2 site; label with triad_rule."""
    cfg = _load_cfg(config)
    cost = helix.dry_run_cost(n_triads=int(cfg.get("helix", {}).get("n_triads", 200)))
    if dry_run:
        _dry_table([{
            "command": "helix-patch",
            "gpu_hours": cost["gpu_hours_patch"],
            "rupees_with_gst": cost["rupees_with_gst"],
            "note": "E2 triad helix/ortho subspace patches",
        }])
        return
    if out is None or runs is None or helix_dir is None:
        raise typer.BadParameter("--out, --runs and --helix are required unless --dry-run")
    name = model or _model_name(cfg)
    run_config = {
        **cfg, "command": "helix-patch", "runs": str(runs), "helix": str(helix_dir),
        "model": name, "device": device,
    }
    manifest = write_manifest(out, run_config)
    typer.echo(f"manifest: {manifest}")

    from rc.analysis import triad_rule
    from rc.run import hooks
    from rc.run import model as model_mod

    # Expect pre-baked triad patch jobs: recipient/donor residuals + predictions + answers optional.
    jobs_path = Path(runs) / "helix_patch_jobs.jsonl"
    if not jobs_path.is_file():
        raise typer.BadParameter(
            f"missing {jobs_path}; provide triad residuals and oracle predictions for offline labelling"
        )
    fits_npz = Path(helix_dir) / "helix_fits.npz"
    z = np.load(fits_npz)
    labels_jsonl = out / "helix_patch_labels.jsonl"
    done = read_jsonl_ids(labels_jsonl)
    rows_out: list[dict[str, Any]] = []
    live_jobs: list[dict[str, Any]] = []
    for line in jobs_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        job = json.loads(line)
        key = f"R_L{job['layer']}_{job['position']}"
        R = z[key].astype(np.float64)
        mean = z[f"mean_L{job['layer']}_{job['position']}"].astype(np.float64)
        # Minimal HelixFit-like for projection.
        fit = helix.HelixFit(
            layer=int(job["layer"]), position=str(job["position"]), periods=helix.DEFAULT_PERIODS,
            C=R, C_pca=R, mean=mean, components=R.T, R=R,
            r2_helix=0.0, r2_pca=0.0, r2_shuffled=0.0, n=0, basis_mean=np.zeros(R.shape[1]),
        )
        rec = np.asarray(job["recipient"], dtype=np.float64)
        donors = [np.asarray(d, dtype=np.float64) for d in job["donors"]]
        for mode in (helix.HELIX_ONLY, helix.ORTHO_ONLY):
            patched = [helix.subspace_patch_vectors(fit, rec, d, mode) for d in donors]
            # If the job already carries free-gen answers under this mode, label; else store vectors.
            answers = job.get("answers", {}).get(mode)
            label = triad_rule.label_triad(answers, job["predictions"]) if answers is not None else None
            rows_out.append({
                "unit_id": f"{job.get('triad_id')}|{mode}",
                "triad_id": job.get("triad_id"),
                "family": job.get("family"),
                "mode": mode,
                "label": label,
                "patched_sha256": [
                    __import__("hashlib").sha256(np.ascontiguousarray(p).tobytes()).hexdigest() for p in patched
                ],
            })
        if job.get("live_patch"):
            live_jobs.append(job)
    pending = filter_pending_rows(rows_out, done)
    if pending:
        append_jsonl(labels_jsonl, pending)
        typer.echo(f"helix-patch: appended {len(pending)} rows ({len(done)} already present)")
    else:
        typer.echo(f"helix-patch: resume skip; {len(done)} rows already present")
    # Live model patch via hooks.patch_subspace when jobs request it.
    if live_jobs:
        loaded = model_mod.load(model_mod.load_cfg(name, device=device, dtype="float32"), local_files_only=True)
        hooks.assert_no_hooks(loaded.model)
        typer.echo(f"live_patch jobs queued: {len(live_jobs)} (subspace vectors already labelled offline)")

    summary_path = out / "helix_patch_labels.json"
    if not summary_path.is_file():
        all_rows = [json.loads(ln) for ln in labels_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        _write_json(summary_path, {"rows": all_rows, "n_live": len(live_jobs)})
    _echo_sha(labels_jsonl)
    _echo_sha(summary_path)
    finish_manifest(manifest)


@app.command("neurons-rank")
def neurons_rank_cmd(
    out: Annotated[Path | None, typer.Option("--out", file_okay=False)] = None,
    config: ConfigOpt = DEFAULT_REPR,
    dry_run: DryOpt = False,
    runs: Annotated[Path | None, typer.Option("--runs", help="E0 run folder with pairs / mlp_act.")] = None,
    top_k: Annotated[int, typer.Option()] = 50,
) -> None:
    """Rank MLP neurons by attribution patching (stale-twin - none-twin) x grad margin."""
    cfg = _load_cfg(config)
    cost = neurons.dry_run_cost(
        n_items=int(cfg.get("neurons", {}).get("n_items", 400)),
        n_layers=int(cfg.get("n_layers", 36)),
        top_k=top_k,
    )
    if dry_run:
        _dry_table([{
            "command": "neurons-rank",
            "gpu_hours": cost.get("gpu_hours", 0) * 0.4,
            "rupees_with_gst": cost.get("rupees_with_gst", 0) * 0.4,
            "note": "grad passes + offline rank",
        }])
        return
    if out is None or runs is None:
        raise typer.BadParameter("--out and --runs are required unless --dry-run")
    run_config = {**cfg, "command": "neurons-rank", "runs": str(runs), "top_k": top_k, "device": "cpu"}
    manifest = write_manifest(out, run_config)
    typer.echo(f"manifest: {manifest}")
    attr_path = Path(runs) / "neuron_attr.npz"
    if not attr_path.is_file():
        raise typer.BadParameter(
            f"missing {attr_path} (stale/none acts + grads); run `rc repr prep-neurons --runs {runs}` first"
        )
    data = np.load(attr_path)
    ranked_all: list[dict[str, Any]] = []
    for key in data.files:
        if not key.startswith("attr_"):
            continue
        # attr_L{layer}_{position}
        parts = key.split("_", 2)
        layer = int(parts[1][1:]) if parts[1].startswith("L") else int(parts[1])
        position = parts[2] if len(parts) > 2 else neurons.POS_READ
        ranked = neurons.aggregate_neuron_ranks(data[key], layer=layer, position=position, top_k=top_k)
        ranked_all.extend([
            {"layer": s.layer, "position": s.position, "neuron": s.neuron, "attribution": s.attribution}
            for s in ranked
        ])
    path = out / "neurons_ranked.jsonl"
    done = read_jsonl_ids(path)
    pending = filter_pending_rows(
        [{**row, "unit_id": f"L{row['layer']}|{row['position']}|n{row['neuron']}"} for row in ranked_all],
        done,
    )
    if pending:
        append_jsonl(path, pending)
        typer.echo(f"neurons-rank: appended {len(pending)} rows ({len(done)} already present)")
    else:
        typer.echo(f"neurons-rank: resume skip; {len(done)} rows already present")
    _echo_sha(path)
    finish_manifest(manifest)


@app.command("neurons-ablate")
def neurons_ablate_cmd(
    out: Annotated[Path | None, typer.Option("--out", file_okay=False)] = None,
    config: ConfigOpt = DEFAULT_REPR,
    dry_run: DryOpt = False,
    runs: Annotated[Path | None, typer.Option("--runs", help="E0 run folder.")] = None,
    ranked: Annotated[Path | None, typer.Option("--ranked", help="neurons_ranked.jsonl.")] = None,
    top_k: Annotated[int, typer.Option()] = 50,
    seed: Annotated[int, typer.Option()] = 0,
    model: Annotated[str | None, typer.Option()] = None,
    device: Annotated[str, typer.Option()] = "cuda",
    n_items: Annotated[int | None, typer.Option("--n-items")] = None,
) -> None:
    """Ablate top-k vs random neurons; report PERSIST / SWITCH_JUSTIFIED rates with family-bootstrap CIs."""
    cfg = _load_cfg(config)
    cost = neurons.dry_run_cost(
        n_items=int(cfg.get("neurons", {}).get("n_items", 400)),
        n_layers=int(cfg.get("n_layers", 36)),
        top_k=top_k,
    )
    if dry_run:
        _dry_table([{
            "command": "neurons-ablate",
            "gpu_hours": cost["gpu_hours"],
            "rupees_with_gst": cost["rupees_with_gst"],
            "note": cost["note"],
        }])
        return
    if out is None or runs is None or ranked is None:
        raise typer.BadParameter("--out, --runs and --ranked are required unless --dry-run")
    run_config = {
        **cfg, "command": "neurons-ablate", "runs": str(runs), "ranked": str(ranked),
        "top_k": top_k, "seed": seed, "device": device,
    }
    manifest = write_manifest(out, run_config)
    typer.echo(f"manifest: {manifest}")
    # Offline contrast when ablation outcomes are precomputed (smoke / CI path).
    outcomes = Path(runs) / "ablation_outcomes.json"
    if outcomes.is_file():
        data = json.loads(outcomes.read_text(encoding="utf-8"))
    else:
        data = prep.live_ablation_outcomes(
            runs, ranked, model_name=model or _model_name(cfg), device=device,
            top_k=top_k, seed=seed, n_items=n_items,
            prompt_id=str(cfg.get("prompt_id", "P1b")), echo=typer.echo,
        )
    data = prep.ablation_provenance(data, ranked, top_k=top_k, seed=seed)
    written = prep.write_ablation_outcomes(out, data)
    _echo_sha(written)
    if not outcomes.is_file():
        outcomes.write_text(json.dumps(data) + "\n", encoding="utf-8")
    contrast = neurons.compare_top_k_vs_random_ablation(
        data["persist_clean"], data["persist_topk"], data["persist_random"], data["families"],
        n_boot=int(cfg.get("n_boot", 400)), seed=seed,
    )
    switch = None
    if "switch_clean" in data:
        switch = neurons.compare_top_k_vs_random_ablation(
            data["switch_clean"], data["switch_topk"], data["switch_random"], data["families"],
            n_boot=int(cfg.get("n_boot", 400)), seed=seed + 7,
        )
    # J-share of top-k when lens + down weights provided.
    jshare = None
    if "jshare" in data:
        jshare = data["jshare"]
    summary_path = out / "ablation_summary.json"
    if summary_path.is_file():
        typer.echo("resume: skip neurons-ablate; ablation_summary.json already present")
        if not (out / "ablation_outcomes.json").is_file():
            prep.write_ablation_outcomes(out, data)
        finish_manifest(manifest)
        return
    payload = {"persist": contrast, "switch_justified": switch, "j_share": jshare, "top_k": top_k}
    _write_json(summary_path, payload)
    _echo_sha(summary_path)
    finish_manifest(manifest)


@app.command("address-payload")
def address_payload_cmd(
    out: Annotated[Path | None, typer.Option("--out", file_okay=False)] = None,
    config: ConfigOpt = DEFAULT_REPR,
    dry_run: DryOpt = False,
    runs: Annotated[Path | None, typer.Option("--runs", help="Folder with lookback_triads.json (E2 site).")] = None,
    model: Annotated[str | None, typer.Option(help="Model config name.")] = None,
    device: Annotated[str, typer.Option()] = "cpu",
    layer: Annotated[int | None, typer.Option(help="Residual layer for DAS (default: config lookback.layer).")] = None,
    rank: Annotated[int | None, typer.Option(help="DAS rank (default: config lookback.rank).")] = None,
    seed: Annotated[int, typer.Option()] = 0,
    smoke: Annotated[bool, typer.Option("--smoke", help="CPU smoke on Pythia FAKE_ITEMS (no --runs).")] = False,
) -> None:
    """I4: fit address vs payload DAS; interchange each / both; triad_rule labels + bootstrap CIs."""
    cfg = _load_cfg(config)
    lb = dict(cfg.get("lookback") or {})
    n_triads = int(lb.get("n_triads", 200))
    cost = lookback.dry_run_cost(
        n_triads=n_triads,
        n_train=int(lb.get("n_train", max(60, n_triads * 3))),
        rank=int(rank or lb.get("rank", lookback.DEFAULT_RANK)),
        epochs=int(lb.get("epochs", 8)),
    )
    if dry_run:
        _dry_table([{"command": "address-payload", **cost}])
        return
    if out is None:
        raise typer.BadParameter("--out is required unless --dry-run")
    if not smoke and runs is None:
        raise typer.BadParameter("--runs or --smoke is required unless --dry-run")

    name = model or _model_name(cfg)
    L = int(layer if layer is not None else lb.get("layer", lookback.DEFAULT_LAYER))
    k = int(rank if rank is not None else lb.get("rank", lookback.DEFAULT_RANK))
    run_config = {
        **cfg, "command": "address-payload", "model": name, "device": device,
        "layer": L, "rank": k, "seed": seed, "smoke": smoke,
        "runs": str(runs) if runs else None,
    }
    manifest = write_manifest(out, run_config)
    typer.echo(f"manifest: {manifest}")

    summary_path = out / "lookback_summary.json"
    rows_jsonl = out / "lookback_rows.jsonl"
    if summary_path.is_file() and rows_jsonl.is_file():
        typer.echo("resume: skip address-payload; lookback summary + rows already present")
        finish_manifest(manifest)
        return

    from rc.run import model as model_mod

    loaded = model_mod.load(model_mod.load_cfg(name, device=device, dtype="float32"), local_files_only=True)
    if smoke:
        triads = lookback.lookback_triads_from_fake_items(loaded)
        if not triads:
            raise typer.BadParameter("smoke path built no lookback triads")
    else:
        path = Path(runs) / "lookback_triads.json"  # type: ignore[arg-type]
        if not path.is_file():
            raise typer.BadParameter(f"missing {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        triads = [lookback.triad_from_json(row) for row in raw]

    bases = lookback.fit_address_payload(
        loaded, triads, layer=L, rank=k,
        epochs=int(lb.get("epochs", 4 if smoke else 8)),
        lr=float(lb.get("lr", 5e-2)),
        batch_size=int(lb.get("batch_size", 4 if smoke else 8)),
        seed=seed,
    )
    rows = lookback.interchange_conditions(loaded, triads, bases, layer=L, seed=seed, echo=typer.echo)
    summary = lookback.summarise_lookback(rows, n_boot=int(cfg.get("n_boot", 400)), seed=seed)
    summary["cost"] = cost
    summary["layer"] = L
    summary["rank"] = k
    bases_path = out / "lookback_bases.npz"
    if not bases_path.is_file():
        np.savez_compressed(
            bases_path,
            address=bases["address"].R.detach().cpu().numpy().astype(np.float32),
            payload=bases["payload"].R.detach().cpu().numpy().astype(np.float32),
        )
    done = read_jsonl_ids(rows_jsonl)
    pending = filter_pending_rows(
        [{**row, "unit_id": row.get("unit_id") or f"{row.get('triad_id')}|{row.get('condition')}"}
         for row in rows],
        done,
    )
    if pending:
        append_jsonl(rows_jsonl, pending)
    if not (out / "lookback_rows.json").is_file():
        _write_json(out / "lookback_rows.json", rows)
    if not summary_path.is_file():
        _write_json(summary_path, summary)
    _echo_sha(bases_path)
    _echo_sha(rows_jsonl)
    _echo_sha(out / "lookback_rows.json")
    _echo_sha(summary_path)
    finish_manifest(manifest)
    typer.echo(
        f"address binding rate={summary['conditions']['address']['binding']['rate']:.3f}  "
        f"payload value rate={summary['conditions']['payload']['value']['rate']:.3f}  "
        f"both binding={summary['conditions']['both']['binding']['rate']:.3f}"
    )


@app.command("dry-run-all")
def dry_run_all_cmd(config: ConfigOpt = DEFAULT_REPR) -> None:
    """Print the Qwen3-4B dry-run hours/rupees table for every repr command."""
    cfg = _load_cfg(config)
    n_layers = int(cfg.get("n_layers", 36))
    measured = _repr_measured_prompt_tokens(cfg)
    scale = (measured / 600.0) if measured else 1.0
    setup = 0.17
    lb = lookback.dry_run_cost(
        n_triads=int((cfg.get("lookback") or {}).get("n_triads", 200)),
        tokens_per_prompt=float(measured or 220.0),
        setup_hours=setup,
    )
    j_cost = jlens.dry_run_cost(n_layers=n_layers, prompt_tokens=int(round(measured or 64)))
    h_cost = helix.dry_run_cost(n_layers=n_layers)
    n_cost = neurons.dry_run_cost(n_layers=n_layers)
    rows = [
        {"command": "jlens-fit", **{**j_cost, "gpu_hours": j_cost["gpu_hours"] - 0.25 + setup,
                                    "rupees_with_gst": (j_cost["gpu_hours"] - 0.25 + setup) * 84 * 1.18}},
        {"command": "prep-race", "gpu_hours": 0.0, "rupees_with_gst": 0.0, "note": "CPU from E0 cache"},
        {"command": "race", "gpu_hours": 0.05, "rupees_with_gst": 0.05 * 84 * 1.18,
         "note": "offline on cache"},
        {"command": "helix-fit", "gpu_hours": 0.0, "rupees_with_gst": 0.0, "note": "CPU on cache"},
        {"command": "helix-patch", **{
            "gpu_hours": h_cost["gpu_hours"] * scale + setup,
            "rupees_with_gst": (h_cost["gpu_hours"] * scale + setup) * 84 * 1.18,
            "note": "E2 triad patches",
        }},
        {"command": "prep-neurons", **prep.neuron_attr_dry_run_cost(
            n_items=int((cfg.get("neurons") or {}).get("n_items", 400)), n_layers=n_layers,
        )},
        {"command": "neurons-rank", **{
            "gpu_hours": n_cost["gpu_hours"] * 0.4 * scale + setup,
            "rupees_with_gst": (n_cost["gpu_hours"] * 0.4 * scale + setup) * 84 * 1.18,
            "note": "grad passes",
        }},
        {"command": "neurons-ablate", **{
            "gpu_hours": n_cost["gpu_hours"] * scale + setup,
            "rupees_with_gst": (n_cost["gpu_hours"] * scale + setup) * 84 * 1.18,
            "note": n_cost["note"],
        }},
        {"command": "address-payload", **lb},
    ]
    if measured:
        typer.echo(f"measured prompt tokens (Qwen3-4B): {measured:.1f}")
    typer.echo("Qwen3-4B dry-run (no GPU spent):")
    _dry_table(rows)
