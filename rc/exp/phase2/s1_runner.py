"""S1 production representation pipeline (CPU dry-run / tiny mock; GPU host loads pins).

Never downloads weights. Never starts GPUs. Never uses first-N pilot selection.
Never includes generated answer tokens in pre-answer state claims.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rc.common.hashing import sha256_file
from rc.common.manifest import git_commit
from rc.exp.phase2.act_cache import ActivationCache, CacheKey, capture_selected_resid
from rc.exp.phase2.checkpoints import CHECKPOINT_PINS, assert_pins_match_backend
from rc.exp.phase2.counterfactuals import factorial_grid, split_discovery_eval
from rc.exp.phase2.extract import DEFAULT_LAYERS as EXTRACT_LAYERS
from rc.exp.phase2.extract import prompt_sha256
from rc.exp.phase2.panel_trajectories import reconstruct_all
from rc.exp.phase2.probes import run_probe_battery
from rc.exp.phase2.s1_endpoints import FORBIDDEN_FOR_STATE_CLAIMS, primary_endpoint_spec
from rc.exp.phase2.sampling import SamplePlan, pilot_vs_production_designs, stratified_by_group_and_family
from rc.exp.phase2.sites import AlignedSites, AlignmentError, align_spans, assert_positions_in_range
from rc.exp.phase2.storage_estimate import default_pilot_report
from rc.exp.phase2.trajectories import load_historical_dead_labels


@dataclass
class S1Config:
    out_dir: Path
    mode: str = "dry_run"  # dry_run | mock_tiny | production
    design: str = "pilot"  # pilot | production
    checkpoints: tuple[str, ...] = ("SFT", "DPO", "RLVR", "final")
    layers: tuple[int, ...] = EXTRACT_LAYERS
    resume: bool = True
    allow_download: bool = False  # always False in this tree
    budget_rupees: float = 350.0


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
        raise AlignmentError(
            f"refusing state-claim sites that include answer tokens: {bad}"
        )
    if "answer" in positions and "answer" in site_keys:
        raise AlignmentError("answer position must not enter primary state decode")


def align_counterfactual_program(tok, item, *, chat_prefix: str = "USER:\n") -> AlignedSites:
    """Align factorial counterfactual program; answer_char is prompt-final only for audit."""
    program = item.program
    prompt = f"{chat_prefix}{program}ASSISTANT: "
    # Approximate spans from known line layout of make_arithmetic_consumer_program.
    lines = program.rstrip("\n").split("\n")
    spans: dict[str, tuple[int, int]] = {}
    # line0: x = ORIG
    spans["assign_orig"] = (0, len(lines[0]))
    # line1: if ...
    spans["guard"] = (len(lines[0]) + 1, len(lines[0]) + 1 + len(lines[1]))
    # line2: assigned
    start2 = spans["guard"][1] + 1
    spans["assign_compete"] = (start2, start2 + len(lines[2]))
    # last print line = use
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
    """Real tensor-level S1 path on tiny Qwen (CPU). No downloads."""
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
    site_keys = ("assign_orig", "guard", "assign_compete", "use")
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

    # Probe battery on planted resid features (fixture only — not scientific result)
    n = len(written)
    x = np.random.default_rng(0).normal(size=(max(n, 24), 8))
    y = np.array([i % 3 for i in range(len(x))])
    for i in range(len(x)):
        x[i, y[i] % 8] += 2.0
    fam = [f"f{i // 3}" for i in range(len(x))]
    probes = [asdict(r) if hasattr(r, "__dataclass_fields__") else r.__dict__ for r in run_probe_battery(x, y, fam, n_perm=3)]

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
            k: traj[k] for k in ("historical", "panel_a", "panel_b", "pooling_policy", "expected_historical_dpo_correct")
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


def run_production_extract(
    cfg: S1Config,
    *,
    loader=None,
    items: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Production extraction loop. Requires loader(model_name)->Loaded on GPU host.

    Refuses allow_download. On CPU without loader, raises with guidance.
    """
    if cfg.allow_download:
        raise RuntimeError("S1 production forbids weight downloads in this tree")
    if loader is None and cfg.mode == "production":
        raise RuntimeError(
            "production extract requires an injected offline loader "
            "(rc.run.model.load with local_files_only=True on GPU host)"
        )
    if cfg.mode == "mock_tiny":
        return run_mock_tiny_e2e(cfg)
    if cfg.mode != "production":
        return run_dry_production_plan(cfg)

    # Real path: one checkpoint at a time, resume via cache.has
    from rc.exp.phase1.p1_backend import default_loader

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    cache = ActivationCache(cfg.out_dir / "cache")
    cache.write_meta({"pins": CHECKPOINT_PINS, "layers": list(cfg.layers), "git": git_commit()})
    items = list(items or factorial_grid(originals=[2, 5, 8], assigneds=[3, 7, 9], guards=[True, False], consumers=["+3"]))
    done = []
    for ck in cfg.checkpoints:
        spec = CHECKPOINT_PINS[ck]
        loaded = (loader or default_loader)(spec["model"], device="cuda", local_files_only=True)
        for it in items:
            aligned = align_counterfactual_program(loaded.tok, it)
            site_keys = ("assign_orig", "guard", "assign_compete", "use")
            assert_no_answer_leakage(aligned.positions, site_keys)
            pos = {k: aligned.positions[k] for k in site_keys}
            key = CacheKey(
                item_id=it.item_id,
                checkpoint=ck,
                revision=spec["revision"],
                site_keys=tuple(sorted(pos)),
                layers=tuple(cfg.layers),
                prompt_sha256=prompt_sha256(aligned.prompt_text),
            )
            if cfg.resume and cache.has(key):
                done.append({"item_id": it.item_id, "checkpoint": ck, "status": "skipped"})
                continue
            arrays = capture_selected_resid(loaded, aligned.ids, pos, cfg.layers)
            entry = cache.store(key, arrays, positions=pos, d_model=int(arrays["resid"].shape[-1]))
            done.append({"item_id": it.item_id, "checkpoint": ck, "status": "wrote", "sha256": entry.sha256})
        # release
        del loaded
    payload = {
        "study": "S1",
        "mode": "production",
        "n_ops": len(done),
        "primary_endpoint": primary_endpoint_spec(),
        "result_status": "EXTRACTION_COMPLETE_PROBES_SEPARATE",
        "git_commit": git_commit(),
    }
    _write_atomic_json(cfg.out_dir / "s1_production_summary.json", payload)
    _finish(cfg.out_dir, payload)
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
