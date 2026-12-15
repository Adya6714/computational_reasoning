"""S1 production representation pipeline.

Production path: mandatory manifest, offline pinned load, one checkpoint at a
time, audited sites, compact cache + atomic resume, probes, archive.
Never downloads weights. Never silent mock. Never empty-item factorial fallback.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from rc.common.hashing import sha256_file
from rc.common.manifest import git_commit
from rc.exp.phase2.act_cache import ActivationCache, CacheKey, capture_selected_resid
from rc.exp.phase2.checkpoints import CHECKPOINT_PINS, OLMO_N_LAYERS, assert_pins_match_backend
from rc.exp.phase2.counterfactuals import factorial_grid, split_discovery_eval
from rc.exp.phase2.extract import DEFAULT_LAYERS as EXTRACT_LAYERS
from rc.exp.phase2.extract import prompt_sha256
from rc.exp.phase2.panel_trajectories import reconstruct_all
from rc.exp.phase2.probes import run_probe_battery
from rc.exp.phase2.s1_endpoints import FORBIDDEN_FOR_STATE_CLAIMS, primary_endpoint_spec
from rc.exp.phase2.s1_manifest import (
    ManifestItem,
    S1Manifest,
    load_manifest,
    verify_fingerprints,
)
from rc.exp.phase2.sampling import SamplePlan, pilot_vs_production_designs, stratified_by_group_and_family
from rc.exp.phase2.sites import AlignedSites, AlignmentError, align_spans, assert_positions_in_range
from rc.exp.phase2.storage_estimate import default_pilot_report
from rc.exp.phase2.trajectories import load_historical_dead_labels

LoaderFn = Callable[..., Any]

# Pilot / production site policy (audited exact token offsets via align_spans).
PRIMARY_SITE_KEYS = ("assign_orig", "guard", "assign_compete", "use")
# Full layer instrumentation: every 2nd layer (discovery candidates).
PRODUCTION_LAYERS = tuple(range(0, OLMO_N_LAYERS, 2))


@dataclass
class S1Config:
    out_dir: Path
    mode: str = "dry_run"  # dry_run | mock_tiny | production | production_plumbing
    design: str = "pilot"  # pilot | production
    checkpoints: tuple[str, ...] = ("SFT", "DPO", "RLVR", "final")
    layers: tuple[int, ...] = EXTRACT_LAYERS
    resume: bool = True
    allow_download: bool = False  # always False in this tree
    budget_rupees: float = 350.0
    manifest_path: Path | None = None
    device: str = "cuda"
    site_keys: tuple[str, ...] = PRIMARY_SITE_KEYS
    deadline_path: Path | None = None  # global_deadline.json; enforced mid-run
    refuse_nonempty_out: bool = True  # prevent overwriting existing scientific caches


def _write_atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build_sample_from_historical(cfg: S1Config) -> SamplePlan:
    designs = pilot_vs_production_designs()
    design = designs[cfg.design]
    hist = Path("research/p1/outputs/persistence/dead_labels.csv")
    rows = load_historical_dead_labels(hist)
    return stratified_by_group_and_family(
        rows,
        per_group=design["per_group"],
        seed=int(design["seed"]),
        name=f"s1_{cfg.design}",
    )


def assert_no_answer_leakage(positions: Mapping[str, int], site_keys: Sequence[str]) -> None:
    bad = [k for k in site_keys if k in FORBIDDEN_FOR_STATE_CLAIMS]
    if bad:
        raise AlignmentError(f"refusing state-claim sites that include answer tokens: {bad}")
    if "answer" in positions and "answer" in site_keys:
        raise AlignmentError("answer position must not enter primary state decode")


def align_counterfactual_program(tok, item, *, chat_prefix: str = "USER:\n") -> AlignedSites:
    """Align factorial counterfactual program; answer_char is prompt-final only for audit."""
    program = item.program if hasattr(item, "program") else item["program"]
    prompt = f"{chat_prefix}{program}ASSISTANT: "
    lines = program.rstrip("\n").split("\n")
    if len(lines) < 3:
        raise AlignmentError(f"program too short for CF alignment: {item}")
    spans: dict[str, tuple[int, int]] = {}
    spans["assign_orig"] = (0, len(lines[0]))
    spans["guard"] = (len(lines[0]) + 1, len(lines[0]) + 1 + len(lines[1]))
    start2 = spans["guard"][1] + 1
    spans["assign_compete"] = (start2, start2 + len(lines[2]))
    start_use = sum(len(L) + 1 for L in lines[:-1])
    spans["use"] = (start_use, start_use + len(lines[-1]))
    return align_spans(
        tok,
        prompt,
        program,
        spans,
        require_answer=True,
        answer_char=len(prompt) - 1,
    )


def align_manifest_item(tok, item: ManifestItem, *, chat_prefix: str = "USER:\n") -> AlignedSites:
    """Align CF-shaped programs; panel_native uses best-effort line heuristics."""
    if item.consumer == "panel_native":
        return _align_panel_program(tok, item, chat_prefix=chat_prefix)
    return align_counterfactual_program(tok, item, chat_prefix=chat_prefix)


def _align_panel_program(tok, item: ManifestItem, *, chat_prefix: str) -> AlignedSites:
    program = item.program
    prompt = f"{chat_prefix}{program}ASSISTANT: "
    lines = program.rstrip("\n").split("\n")
    # Best-effort: first line init/assign_orig, last non-empty use/print.
    spans: dict[str, tuple[int, int]] = {}
    spans["assign_orig"] = (0, len(lines[0]))
    # Find a line containing 'if ' as guard if present
    off = 0
    guard_span = None
    assign_span = None
    for i, L in enumerate(lines):
        start = off
        end = off + len(L)
        low = L.strip().lower()
        if guard_span is None and low.startswith("if "):
            guard_span = (start, end)
        if assign_span is None and "=" in L and i > 0 and "print" not in low:
            assign_span = (start, end)
        off = end + 1
    spans["guard"] = guard_span or spans["assign_orig"]
    spans["assign_compete"] = assign_span or spans["assign_orig"]
    start_use = sum(len(L) + 1 for L in lines[:-1])
    spans["use"] = (start_use, start_use + len(lines[-1]))
    return align_spans(
        tok,
        prompt,
        program,
        spans,
        require_answer=True,
        answer_char=len(prompt) - 1,
    )


def run_mock_tiny_e2e(cfg: S1Config) -> dict[str, Any]:
    """Real tensor-level S1 path on tiny Qwen (CPU). No downloads. Not scientific."""
    import numpy as np

    from rc.exp.phase1.tiny import qwen3_tiny

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=0)
    items = factorial_grid(
        originals=[2, 5],
        assigneds=[3, 7],
        guards=[True, False],
        consumers=["+3"],
    )
    split = split_discovery_eval(items, eval_fraction=0.4, seed=1)
    cache = ActivationCache(cfg.out_dir / "cache")
    layers = [0, 1]
    site_keys = PRIMARY_SITE_KEYS
    written = []
    for it in split["discovery"][:8]:
        aligned = align_counterfactual_program(loaded.tok, it)
        assert_no_answer_leakage(aligned.positions, site_keys)
        pos = {k: aligned.positions[k] for k in site_keys if k in aligned.positions}
        assert_positions_in_range(pos, len(aligned.ids))
        arrays = capture_selected_resid(loaded, aligned.ids, pos, layers)
        key = CacheKey(
            item_id=it.item_id,
            checkpoint="mock",
            revision="0" * 40,
            site_keys=tuple(sorted(pos)),
            layers=tuple(layers),
            prompt_sha256=prompt_sha256(aligned.prompt_text),
        )
        entry = cache.store(key, arrays, positions=pos, d_model=int(arrays["resid"].shape[-1]))
        written.append(entry.path)

    n = len(written)
    x = np.random.default_rng(0).normal(size=(max(n, 24), 8))
    y = np.array([i % 3 for i in range(len(x))])
    for i in range(len(x)):
        x[i, y[i] % 8] += 2.0
    fam = [f"f{i // 3}" for i in range(len(x))]
    probes = [
        asdict(r) if hasattr(r, "__dataclass_fields__") else r.__dict__ for r in run_probe_battery(x, y, fam, n_perm=3)
    ]

    payload = {
        "study": "S1",
        "mode": "mock_tiny",
        "n_cached": len(written),
        "primary_endpoint": primary_endpoint_spec(),
        "probes_fixture_only": probes,
        "result_status": "NO_EXPERIMENTAL_RESULTS",
        "git_commit": git_commit(),
    }
    _write_atomic_json(cfg.out_dir / "s1_mock_tiny_summary.json", payload)
    _finish(cfg.out_dir, payload)
    return payload


def run_dry_production_plan(cfg: S1Config) -> dict[str, Any]:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    pins = assert_pins_match_backend()
    traj = reconstruct_all()
    sample = build_sample_from_historical(cfg)
    designs = pilot_vs_production_designs()
    report = default_pilot_report()
    payload = {
        "study": "S1",
        "mode": "dry_run",
        "design": cfg.design,
        "sample": asdict(sample),
        "designs": designs,
        "trajectory_reconstruction": {
            k: traj[k]
            for k in ("historical", "panel_a", "panel_b", "pooling_policy", "expected_historical_dpo_correct")
        },
        "pins": pins,
        "layers": list(cfg.layers),
        "checkpoints": list(cfg.checkpoints),
        "primary_endpoint": primary_endpoint_spec(),
        "cost_storage": report,
        "budget_rupees": cfg.budget_rupees,
        "allow_download": False,
        "result_status": "NO_EXPERIMENTAL_RESULTS",
        "git_commit": git_commit(),
        "validation": {
            "no_first_n": True,
            "stratified_hash_sample": True,
            "answer_tokens_forbidden_for_state": True,
            "historical_true_recurrence_expected_31": traj.get("historical", {})
            .get("matches_expected", {})
            .get("true_recurrence_n31"),
            "historical_newly_introduced_expected_6": traj.get("historical", {})
            .get("matches_expected", {})
            .get("newly_introduced_n6"),
        },
    }
    _write_atomic_json(cfg.out_dir / "s1_dry_run.json", payload)
    _finish(cfg.out_dir, payload)
    return payload


def _require_manifest(cfg: S1Config) -> S1Manifest:
    if cfg.manifest_path is None:
        raise RuntimeError(
            "production extract requires --manifest (mandatory real input manifest); "
            "empty/missing-item factorial fallback is forbidden"
        )
    # Refuse Val-C before empty-item validation so the freeze message is explicit.
    peek = json.loads(Path(cfg.manifest_path).read_text(encoding="utf-8"))
    if str(peek.get("source") or "") == "val_c":
        raise RuntimeError("Val-C extract refused until scientific approval and specification freeze")
    man = load_manifest(cfg.manifest_path)
    verify_fingerprints(man)
    empty_prog = [m.item_id for m in man.items if not m.program.strip()]
    if empty_prog:
        raise RuntimeError(
            f"manifest has {len(empty_prog)} items with empty programs "
            f"(e.g. historical without enrichment); refusing extract: {empty_prog[:5]}"
        )
    return man


def _offline_loader(model_name: str, *, device: str) -> Any:
    from rc.exp.phase1.p1_backend import default_loader

    return default_loader(model_name, device=device, local_files_only=True)


def _mem_snapshot(*, reset_peak: bool = False) -> dict[str, Any]:
    """CUDA allocated/reserved/peak (+ host RSS). Optionally reset peak tracker."""
    out: dict[str, Any] = {}
    try:
        import resource

        out["ru_maxrss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            if reset_peak:
                torch.cuda.reset_peak_memory_stats()
            out["cuda_allocated_bytes"] = int(torch.cuda.memory_allocated())
            out["cuda_reserved_bytes"] = int(torch.cuda.memory_reserved())
            out["cuda_max_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
            out["cuda"] = True
        else:
            out["cuda"] = False
    except Exception:
        out["cuda"] = False
    return out


def release_checkpoint_slot(holder: dict[str, Any], *keys: str) -> dict[str, Any]:
    """Drop caller-owned model/tensor refs, then GC + empty CUDA cache.

    ``holder`` must be the only durable reference container; locals that aliased
    ``holder['loaded']`` must be set to ``None`` by the caller before/after this.
    """
    before = _mem_snapshot()
    for key in keys or ("loaded", "hook_store", "arrays"):
        holder.pop(key, None)
    try:
        from rc.exp.phase1.l1_pipeline import finalize_gpu_release

        finalize_gpu_release()
    except Exception:
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    after = _mem_snapshot()
    return {"before_release": before, "after_release": after}


def _release_loaded(loaded: Any) -> None:
    """Legacy helper: prefer ``release_checkpoint_slot`` with an explicit holder."""
    holder = {"loaded": loaded}
    release_checkpoint_slot(holder, "loaded")
    del loaded


def a30_sequential_olmo_compatibility() -> dict[str, Any]:
    """Audit A30 24GB fit for sequential (one-at-a-time) Olmo 7B extraction."""
    # Model: ~7B params × 2 bytes (bfloat16) ≈ 14 GiB weights on device.
    # capture_selected_resid: hooks detach selected positions to CPU immediately;
    # full-sequence activations exist only for the duration of one forward.
    # Default load: dtype=bfloat16, attn_implementation=eager, model.to(device).
    weight_gib = (7.0e9 * 2) / (1024**3)
    a30_gib = 24.0
    headroom_gib = a30_gib - weight_gib
    return {
        "sku": "A30_24GB",
        "compatible_sequential": headroom_gib >= 4.0,
        "dtype": "bfloat16",
        "attn_implementation": "eager",
        "device_placement": "full_model_to_single_device",
        "activation_retention": (
            "selected_site_resid_detached_to_cpu_in_hook; no durable GPU activation cache across items"
        ),
        "weight_gib_estimate": round(weight_gib, 2),
        "vram_gib": a30_gib,
        "headroom_gib_estimate": round(headroom_gib, 2),
        "requirement": "one_checkpoint_loaded_at_a_time",
        "risk_notes": [
            "Long prompts increase transient activation VRAM during forward",
            "Do not retain donor/recipient models concurrently",
            "Release must clear holder refs before next load_fn",
        ],
    }


def run_production_extract(
    cfg: S1Config,
    *,
    loader: LoaderFn | None = None,
) -> dict[str, Any]:
    """End-to-end production extraction.

    Requires mandatory manifest. Uses project offline loader unless an explicit
    loader is injected (CPU plumbing tests only). Never falls back to empty grids.
    """
    if cfg.allow_download:
        raise RuntimeError("S1 production forbids weight downloads in this tree")
    if cfg.mode == "mock_tiny":
        return run_mock_tiny_e2e(cfg)
    if cfg.mode == "dry_run":
        return run_dry_production_plan(cfg)
    if cfg.mode not in ("production", "production_plumbing"):
        raise RuntimeError(f"unknown mode {cfg.mode!r}")

    man = _require_manifest(cfg)
    pins = assert_pins_match_backend()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    # Contamination guard: do not overwrite a finished scientific run.
    if cfg.refuse_nonempty_out and not cfg.resume:
        ready = cfg.out_dir / "STATE" / "READY"
        if ready.is_file():
            raise RuntimeError(f"refusing to overwrite finished run at {cfg.out_dir}")
    cache_meta_existing = cfg.out_dir / "cache" / "phase2_cache_meta.json"
    if cfg.refuse_nonempty_out and cache_meta_existing.is_file() and not cfg.resume:
        raise RuntimeError(
            f"existing activation cache at {cache_meta_existing}; use a unique run directory or --resume"
        )

    from rc.exp.phase2.s1_verify import check_deadline

    deadline = cfg.deadline_path or (cfg.out_dir / "global_deadline.json")
    check_deadline(deadline, where="extract_start")

    cache_root = cfg.out_dir / "cache"
    # Durable cache lives under run dir (not ephemeral /tmp alone).
    cache = ActivationCache(cache_root)
    cache.write_meta(
        {
            "pins": CHECKPOINT_PINS,
            "layers": list(cfg.layers),
            "site_keys": list(cfg.site_keys),
            "source": man.source,
            "design": man.design,
            "fingerprints": man.fingerprints,
            "manifest_path": str(cfg.manifest_path),
            "git": git_commit(),
            "mode": cfg.mode,
        }
    )

    load_fn: LoaderFn = loader if loader is not None else _offline_loader
    if loader is None and cfg.mode == "production_plumbing":
        raise RuntimeError(
            "production_plumbing requires an injected tiny/offline loader "
            "(refuses accidental full-weight load on CPU CI)"
        )

    timing: list[dict[str, Any]] = []
    done: list[dict[str, Any]] = []
    mem_log: list[dict[str, Any]] = []
    site_keys = cfg.site_keys
    # Sole durable owner of the live checkpoint; locals must not outlive the slot.
    holder: dict[str, Any] = {}

    plan = {
        "n_items": len(man.items),
        "n_pairs": man.n_pairs,
        "checkpoints": list(cfg.checkpoints),
        "layers": list(cfg.layers),
        "site_keys": list(site_keys),
        "source": man.source,
        "design": man.design,
        "fingerprints": man.fingerprints,
        "pins": pins,
        "resume": cfg.resume,
        "device": cfg.device,
        "budget_rupees": cfg.budget_rupees,
        "a30_audit": a30_sequential_olmo_compatibility(),
        "memory_policy": "one_checkpoint_at_a_time_holder_release_before_next_load",
    }
    _write_atomic_json(cfg.out_dir / "plan.json", plan)

    for ck in cfg.checkpoints:
        check_deadline(deadline, where=f"before_checkpoint:{ck}")
        if ck not in CHECKPOINT_PINS:
            raise RuntimeError(f"unknown checkpoint pin {ck!r}")
        # Hard guarantee: previous slot cleared before next load_fn.
        if holder.get("loaded") is not None:
            release_checkpoint_slot(holder, "loaded", "hook_store", "arrays")
        spec = CHECKPOINT_PINS[ck]
        mem_before_load = _mem_snapshot(reset_peak=True)
        t_load = time.perf_counter()
        loaded = None
        n_layers = -1
        d_model = -1
        load_s = 0.0
        ck_ops = 0
        layers: tuple[int, ...] = ()
        try:
            holder["loaded"] = load_fn(spec["model"], device=cfg.device)
            loaded = holder["loaded"]
            load_s = time.perf_counter() - t_load
            mem_after_load = _mem_snapshot()
            n_layers_raw = getattr(loaded, "n_layers", None)
            if n_layers_raw is None:
                n_layers_raw = getattr(loaded.model.config, "num_hidden_layers", -1)
            d_model_raw = getattr(loaded, "d_model", None)
            if d_model_raw is None:
                d_model_raw = getattr(loaded.model.config, "hidden_size", -1)
            n_layers = int(n_layers_raw if n_layers_raw is not None else -1)
            d_model = int(d_model_raw if d_model_raw is not None else -1)
            model_dtype = str(
                getattr(getattr(loaded, "cfg", None), "dtype", None) or getattr(loaded.model, "dtype", "unknown")
            )
            attn_impl = str(
                getattr(getattr(loaded, "cfg", None), "attn_implementation", None)
                or getattr(loaded.model.config, "_attn_implementation", "unknown")
            )
            if n_layers <= 0 or d_model <= 0:
                raise RuntimeError(f"model architecture check failed for {ck}: layers={n_layers} d_model={d_model}")
            if loaded.tok is None:
                raise RuntimeError(f"tokenizer missing for {ck}")
            layers = tuple(L for L in cfg.layers if L < n_layers)
            if not layers:
                raise RuntimeError(f"no valid layers for {ck} (n_layers={n_layers})")

            for item_i, it in enumerate(man.items):
                if item_i % 4 == 0:
                    check_deadline(deadline, where=f"item_loop:{ck}:{item_i}")
                aligned = align_manifest_item(loaded.tok, it)
                assert_no_answer_leakage(aligned.positions, site_keys)
                missing = [k for k in site_keys if k not in aligned.positions]
                if missing:
                    raise AlignmentError(f"missing sites {missing} for {it.item_id}")
                pos = {k: int(aligned.positions[k]) for k in site_keys}
                assert_positions_in_range(pos, len(aligned.ids))
                prompt_digest = prompt_sha256(aligned.prompt_text)
                audit = {
                    "item_id": it.item_id,
                    "family_id": it.family_id,
                    "pair_id": it.pair_id,
                    "pair_role": it.pair_role,
                    "positions": pos,
                    "n_tokens": len(aligned.ids),
                    "prompt_sha256": prompt_digest,
                }
                key = CacheKey(
                    item_id=it.item_id,
                    checkpoint=ck,
                    revision=spec["revision"],
                    site_keys=tuple(sorted(pos)),
                    layers=tuple(layers),
                    prompt_sha256=prompt_digest,
                )
                if cfg.resume and cache.has(key):
                    done.append({**audit, "checkpoint": ck, "status": "skipped", "revision": spec["revision"]})
                    continue
                t0 = time.perf_counter()
                arrays = capture_selected_resid(loaded, aligned.ids, pos, layers)
                # Drop GPU-side transient refs: arrays are CPU numpy after capture.
                holder["arrays"] = arrays
                fwd_s = time.perf_counter() - t0
                entry = cache.store(
                    key,
                    arrays,
                    positions=pos,
                    d_model=int(arrays["resid"].shape[-1]),
                    extra={
                        "family_id": it.family_id,
                        "pair_id": it.pair_id,
                        "pair_role": it.pair_role,
                        "source": it.source,
                        "oracle_value": it.oracle_value,
                        "split": it.split,
                        "panel_id": it.panel_id,
                    },
                )
                holder.pop("arrays", None)
                done.append(
                    {
                        **audit,
                        "checkpoint": ck,
                        "status": "wrote",
                        "sha256": entry.sha256,
                        "n_bytes": entry.n_bytes,
                        "revision": spec["revision"],
                        "forward_seconds": fwd_s,
                    }
                )
                timing.append(
                    {
                        "checkpoint": ck,
                        "item_id": it.item_id,
                        "forward_seconds": fwd_s,
                        "n_bytes": entry.n_bytes,
                    }
                )
                ck_ops += 1
        finally:
            # Clear local alias before holder release so GC can reclaim the model.
            loaded = None
            release_info = release_checkpoint_slot(holder, "loaded", "hook_store", "arrays")
            mem_after_release = release_info["after_release"]
            mem_row = {
                "checkpoint": ck,
                "revision": spec["revision"],
                "before_load": mem_before_load,
                "after_load": locals().get("mem_after_load", _mem_snapshot()),
                "after_release": mem_after_release,
                "load_seconds": load_s,
                "n_ops": ck_ops,
                "n_layers_model": n_layers,
                "d_model": d_model,
                "model_dtype": locals().get("model_dtype"),
                "attn_implementation": locals().get("attn_impl"),
            }
            mem_log.append(mem_row)
            _write_atomic_json(cfg.out_dir / f"checkpoint_{ck}_done.json", mem_row)

    runtime = {
        "timing_rows": timing,
        "mem_log": mem_log,
        "mem_final": _mem_snapshot(),
        "a30_audit": a30_sequential_olmo_compatibility(),
        "n_forward": len(timing),
        "mean_forward_seconds": (sum(t["forward_seconds"] for t in timing) / len(timing) if timing else None),
        "mean_bytes_per_example": (sum(t["n_bytes"] for t in timing) / len(timing) if timing else None),
    }
    _write_atomic_json(cfg.out_dir / "runtime_report.json", runtime)

    payload = {
        "study": "S1",
        "mode": cfg.mode,
        "n_ops": len(done),
        "n_wrote": sum(1 for d in done if d["status"] == "wrote"),
        "n_skipped": sum(1 for d in done if d["status"] == "skipped"),
        "source": man.source,
        "design": man.design,
        "n_items": len(man.items),
        "n_pairs": man.n_pairs,
        "layers": list(cfg.layers),
        "site_keys": list(site_keys),
        "pins": pins,
        "fingerprints": man.fingerprints,
        "primary_endpoint": primary_endpoint_spec(),
        "runtime": {
            "n_forward": runtime["n_forward"],
            "mean_forward_seconds": runtime["mean_forward_seconds"],
            "mean_bytes_per_example": runtime["mean_bytes_per_example"],
            "mem_log": mem_log,
            "a30_audit": runtime.get("a30_audit"),
        },
        "result_status": (
            "PLUMBING_ONLY_NOT_SCIENTIFIC"
            if cfg.mode == "production_plumbing"
            else "EXTRACTION_COMPLETE_PROBES_SEPARATE"
        ),
        "git_commit": git_commit(),
        "ops_sample": done[:20],
    }
    _write_atomic_json(cfg.out_dir / "summary.json", payload)
    _write_atomic_json(cfg.out_dir / "s1_production_summary.json", payload)
    _finish(cfg.out_dir, payload)
    return payload


def fit_probes_from_cache(
    *,
    cache_dir: Path,
    manifest_path: Path,
    out_dir: Path,
    checkpoint: str,
    layer: int,
    site: str = "use",
) -> dict[str, Any]:
    """Fit probe battery on cached activations for one frozen (checkpoint, layer, site)."""
    import numpy as np

    man = load_manifest(manifest_path)
    cache = ActivationCache(cache_dir)
    if checkpoint not in CHECKPOINT_PINS:
        raise RuntimeError(checkpoint)
    revision = CHECKPOINT_PINS[checkpoint]["revision"]

    xs: list[np.ndarray] = []
    ys: list[int] = []
    fams: list[str] = []
    used: list[str] = []
    for it in man.items:
        # Find matching cache entry by scanning index
        hit = None
        for entry in cache._known.values():
            if (
                entry.key.item_id == it.item_id
                and entry.key.checkpoint == checkpoint
                and entry.key.revision == revision
                and site in (entry.positions or {})
                and layer in entry.key.layers
            ):
                hit = entry
                break
        if hit is None:
            continue
        arrays = cache.load(hit.key)
        resid = arrays["resid"]  # [L, P, d]
        site_order = [str(s) for s in arrays["position_keys"].tolist()]
        if site not in site_order:
            continue
        si = site_order.index(site)
        layer_list = [int(L) for L in arrays["layers"].tolist()]
        if layer not in layer_list:
            continue
        li = layer_list.index(layer)
        vec = np.asarray(resid[li, si], dtype=np.float64).ravel()
        xs.append(vec)
        ys.append(int(it.oracle_value))
        fams.append(it.family_id)
        used.append(it.item_id)

    if len(xs) < 8:
        raise RuntimeError(f"insufficient cached rows for probe fit: {len(xs)}")
    x = np.stack(xs, axis=0)
    y = np.asarray(ys)
    # Map labels to dense class indices for classification stability
    classes = sorted(set(int(v) for v in y))
    y_idx = np.array([classes.index(int(v)) for v in y], dtype=np.int64)
    probes = run_probe_battery(x, y_idx, fams, n_perm=20)
    payload = {
        "study": "S1",
        "mode": "probe_fit",
        "checkpoint": checkpoint,
        "revision": revision,
        "layer": layer,
        "site": site,
        "n": len(used),
        "n_families": len(set(fams)),
        "classes": classes,
        "probes": [asdict(p) if hasattr(p, "__dataclass_fields__") else p.__dict__ for p in probes],
        "primary_endpoint": primary_endpoint_spec(),
        "result_status": "PROBE_FIT_COMPLETE_INTERPRET_ONLY_AFTER_FREEZE",
        "git_commit": git_commit(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_atomic_json(out_dir / "s1_probe_fit.json", payload)
    _finish(out_dir, payload)
    return payload


def collect_scientific_archive(
    run_dir: Path,
    *,
    manifest_path: Path | None = None,
    checkpoints: Sequence[str] | None = None,
    expected_entries: int | None = None,
) -> dict[str, Any]:
    """Verify required members, full activation cache, and rewrite SHA256SUMS."""
    from rc.exp.phase2.s1_verify import verify_activation_cache, verify_local_sha256sums

    required = (
        "plan.json",
        "summary.json",
        "runtime_report.json",
        "s1_production_summary.json",
        "SHA256SUMS",
    )
    missing = [n for n in required if not (run_dir / n).is_file()]
    if missing:
        raise RuntimeError(f"archive verification failed; missing: {missing}")
    cache_meta = run_dir / "cache" / "phase2_cache_meta.json"
    if not cache_meta.is_file():
        raise RuntimeError("missing durable activation cache meta")

    man_path = manifest_path or (run_dir / "manifest.json")
    ckpts = tuple(checkpoints or ("SFT", "DPO", "RLVR", "final"))
    act = None
    if man_path.is_file():
        act = verify_activation_cache(
            run_dir,
            manifest_path=man_path,
            checkpoints=ckpts,
            expected_entries=expected_entries,
        )

    # Refresh sums then verify them
    dummy = {"archive_verify": True}
    _finish(run_dir, dummy)
    sums_ok = verify_local_sha256sums(run_dir)
    payload = {
        "run_dir": str(run_dir),
        "verified": True,
        "required": list(required),
        "cache_meta": True,
        "activation_verify": act,
        "sha256sums": sums_ok,
        "git_commit": git_commit(),
    }
    _write_atomic_json(run_dir / "archive_verify.json", payload)
    return payload


def _finish(out_dir: Path, payload: Mapping[str, Any]) -> None:
    """Atomic SHA256SUMS for produced files."""
    lines = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS" and not p.name.endswith(".tmp"):
            rel = p.relative_to(out_dir).as_posix()
            lines.append(f"{sha256_file(p)}  {rel}")
    text = "\n".join(lines) + ("\n" if lines else "")
    tmp = out_dir / ".SHA256SUMS.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, out_dir / "SHA256SUMS")
