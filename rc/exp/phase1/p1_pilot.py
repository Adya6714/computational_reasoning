"""P1 Panel A pilot runner — GPU execution path with CPU-mockable backend.

Hard rules:
- Pilot command accepts only the 40-pair Panel A pilot roster.
- Production datasets are refused.
- Stages are separate; final evaluation cannot run before prediction lock.
- No automatic promotion from pilot to production.
- Favourable scientific outcomes never trigger early stop.
- Production mode rejects mock backends and missing checkpoints.

This module does not download weights or start cloud GPUs.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import zstandard

from rc.analysis.p1.classify import EndpointLabel, classify_generation
from rc.analysis.p1.paths import default_paths
from rc.analysis.p1.predictors import locked_predictions_template
from rc.common.hashing import sha256_file
from rc.exp.phase1.common import A100_RUPEES_PER_HOUR, cost_from_forwards
from rc.exp.phase1.p1_backend import (
    BackendError,
    GenerationResult,
    RealOlmoBackend,
    assert_not_mock_backend,
    load_margins_csv,
    write_margins_csv,
)

PILOT_MAX_RUPEES = 65.0
PRODUCTION_CEILING_RUPEES = 430.0
# ₹65 / ₹84.24 ≈ 0.771 h ≈ 46.3 minutes billable; reserve ≥5 min for collect/verify.
SESSION_BUDGET_SECONDS = int(round(3600.0 * PILOT_MAX_RUPEES / A100_RUPEES_PER_HOUR))  # ~2776s ≈ 46.3 min
COLLECT_RESERVE_SECONDS = 5 * 60
DEFAULT_WALL_LIMIT_SECONDS = SESSION_BUDGET_SECONDS - COLLECT_RESERVE_SECONDS  # inference budget
CHECKPOINTS = ("SFT", "DPO", "final")
CHECKPOINT_REVISIONS = {
    "SFT": "olmo3-7b-think-sft",
    "DPO": "olmo3-7b-think-dpo",
    "final": "olmo3-7b-think",
}
STAGES = ("sft_dpo", "lock_predictions", "final_score")
EXPECTED_ITEMS = 80
EXPECTED_PAIRS = 40
DEADLINE_NAME = "global_deadline.json"
SUMMARY_NAME = "pilot_summary.json"
RUNTIME_NAME = "runtime_report.json"


class PilotGuardError(RuntimeError):
    """Raised when a pilot safety invariant is violated."""


def _map_backend_error(exc: Exception) -> PilotGuardError:
    return PilotGuardError(str(exc))


@dataclass
class PilotConfig:
    panel_dir: Path
    out_dir: Path
    allow_production: bool = False
    pilot_max_rupees: float = PILOT_MAX_RUPEES
    production_ceiling_rupees: float = PRODUCTION_CEILING_RUPEES
    a100_rupees_per_hour: float = A100_RUPEES_PER_HOUR
    predictor_dir: Path | None = None
    dataset_sha256: str | None = None
    predictor_sha256: str | None = None
    require_real_backend: bool = False
    wall_limit_seconds: float | None = DEFAULT_WALL_LIMIT_SECONDS
    collect_reserve_seconds: float = COLLECT_RESERVE_SECONDS
    resume: bool = True
    # Absolute unix timestamps for the whole session (startup→collection). Prefer these.
    session_deadline_unix: float | None = None
    inference_deadline_unix: float | None = None
    # Roster mode: pilot entrypoints keep mode="pilot". Production uses a separate CLI
    # that sets mode="production" with expected_items=2000 — pilot guards stay intact.
    mode: str = "pilot"
    expected_pairs: int = EXPECTED_PAIRS
    expected_items: int = EXPECTED_ITEMS
    summary_name: str = SUMMARY_NAME
    runtime_name: str = RUNTIME_NAME


def write_global_deadline(
    out_dir: Path,
    *,
    started_unix: float | None = None,
    session_budget_seconds: float = SESSION_BUDGET_SECONDS,
    collect_reserve_seconds: float = COLLECT_RESERVE_SECONDS,
    rupees_per_hour: float = A100_RUPEES_PER_HOUR,
    budget_rupees: float = PILOT_MAX_RUPEES,
) -> dict[str, Any]:
    """Persist a single absolute deadline covering the whole pilot session.

    Does not overwrite an existing deadline file (cross-stage continuity).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / DEADLINE_NAME
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    started = float(started_unix if started_unix is not None else time.time())
    session_deadline = started + float(session_budget_seconds)
    inference_deadline = session_deadline - float(collect_reserve_seconds)
    payload = {
        "started_unix": started,
        "session_deadline_unix": session_deadline,
        "inference_deadline_unix": inference_deadline,
        "session_budget_seconds": float(session_budget_seconds),
        "collect_reserve_seconds": float(collect_reserve_seconds),
        "budget_rupees": float(budget_rupees),
        "rupees_per_hour_gst_inclusive": float(rupees_per_hour),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return payload


def load_global_deadline(out_dir: Path) -> dict[str, Any] | None:
    path = Path(out_dir) / DEADLINE_NAME
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def bind_deadlines(cfg: PilotConfig) -> PilotConfig:
    """Attach absolute deadlines from disk (or create once) onto ``cfg``."""
    payload = load_global_deadline(cfg.out_dir)
    if payload is None:
        # First stage in this out_dir: open the session clock.
        budget = (
            float(cfg.wall_limit_seconds) + float(cfg.collect_reserve_seconds)
            if cfg.wall_limit_seconds is not None
            else float(SESSION_BUDGET_SECONDS)
        )
        payload = write_global_deadline(
            cfg.out_dir,
            session_budget_seconds=budget,
            collect_reserve_seconds=float(cfg.collect_reserve_seconds),
            rupees_per_hour=float(cfg.a100_rupees_per_hour),
            budget_rupees=float(cfg.pilot_max_rupees),
        )
    cfg.session_deadline_unix = float(payload["session_deadline_unix"])
    cfg.inference_deadline_unix = float(payload["inference_deadline_unix"])
    return cfg


def assert_inference_deadline(cfg: PilotConfig, *, starting: str) -> None:
    """Refuse to start more inference after the global inference deadline."""
    if cfg.inference_deadline_unix is None:
        return
    now = time.time()
    if now > float(cfg.inference_deadline_unix):
        raise PilotGuardError(
            f"global inference deadline exceeded before {starting}; "
            f"partial outputs preserved under {cfg.out_dir}"
        )


def perf_deadline_from_unix(deadline_unix: float | None) -> float | None:
    if deadline_unix is None:
        return None
    remaining = float(deadline_unix) - time.time()
    return time.perf_counter() + remaining


def load_prior_summary(out_dir: Path, *, summary_name: str = SUMMARY_NAME) -> dict[str, Any]:
    path = Path(out_dir) / summary_name
    if not path.exists():
        # Fall back to the other mode's summary name for resume diagnostics only.
        alt = "production_summary.json" if summary_name == SUMMARY_NAME else SUMMARY_NAME
        alt_path = Path(out_dir) / alt
        path = alt_path if alt_path.exists() else path
    if not path.exists():
        return {"stages": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"stages": {}}
    if not isinstance(data.get("stages"), dict):
        data["stages"] = {}
    return data


def collect_checkpoint_timings(out_dir: Path, stages: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Gather per-checkpoint timing dicts from stage metas (disk + in-memory)."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _absorb(timing: Any) -> None:
        rows = timing if isinstance(timing, list) else [timing]
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            ck = str(row.get("checkpoint") or "")
            key = ck or json.dumps(row, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            out.append(dict(row))

    stages = stages or {}
    for meta in stages.values():
        if isinstance(meta, Mapping) and "timing" in meta:
            _absorb(meta["timing"])

    for rel in ("stage_sft_dpo/stage_meta.json", "stage_final/stage_meta.json"):
        path = Path(out_dir) / rel
        if not path.exists():
            continue
        meta = json.loads(path.read_text(encoding="utf-8"))
        if "timing" in meta:
            _absorb(meta["timing"])
    return out


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_pilot_items(
    panel_dir: Path,
    *,
    expected_items: int | None = None,
    expected_pairs: int | None = None,
) -> list[dict[str, Any]]:
    # Resolve module globals at call time so tests can monkeypatch EXPECTED_*.
    exp_items = EXPECTED_ITEMS if expected_items is None else int(expected_items)
    exp_pairs = EXPECTED_PAIRS if expected_pairs is None else int(expected_pairs)
    path = panel_dir / "pilot" / "items.jsonl.zst"
    if not path.exists():
        raise PilotGuardError(f"missing pilot items: {path}")
    raw = zstandard.ZstdDecompressor().decompress(path.read_bytes())
    rows = [json.loads(line) for line in raw.decode().splitlines() if line]
    if len(rows) != exp_items:
        raise PilotGuardError(
            f"pilot must contain {exp_pairs} LIVE/DEAD pairs ({exp_items} rows); "
            f"got {len(rows) // 2} pairs / {len(rows)} rows"
        )
    ids = [r["item"]["item_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise PilotGuardError("duplicate item_id in pilot roster")
    return rows


def assert_pilot_only(cfg: PilotConfig) -> dict[str, str]:
    """Hard-stop production execution through the pilot entrypoint."""
    if cfg.mode != "pilot":
        raise PilotGuardError(f"assert_pilot_only called with mode={cfg.mode!r}")
    if cfg.allow_production:
        raise PilotGuardError("pilot entrypoint refuses allow_production=True")
    main = cfg.panel_dir / "main" / "items.jsonl.zst"
    pilot = cfg.panel_dir / "pilot" / "items.jsonl.zst"
    if not pilot.exists():
        raise PilotGuardError("pilot items missing")
    digests = {
        "pilot_items": sha256_file(pilot),
        "pilot_roster": sha256_file(cfg.panel_dir / "pilot" / "roster.csv"),
    }
    if main.exists():
        digests["main_items_present_not_loaded"] = sha256_file(main)
    if cfg.dataset_sha256 and digests["pilot_items"] != cfg.dataset_sha256:
        raise PilotGuardError("pilot dataset SHA256 mismatch vs locked config")
    return digests


def _expected_counts(cfg: PilotConfig) -> tuple[int, int]:
    """Return (pairs, items). Pilot mode reads module globals (monkeypatch-friendly)."""
    if cfg.mode in {"production", "production_b"}:
        return int(cfg.expected_pairs), int(cfg.expected_items)
    return EXPECTED_PAIRS, EXPECTED_ITEMS


def _assert_dataset(cfg: PilotConfig) -> dict[str, str]:
    if cfg.mode == "production":
        from rc.exp.phase1.p1_production import assert_production_dataset

        return assert_production_dataset(cfg)
    if cfg.mode == "production_b":
        from rc.exp.phase1.p1_panel_b import assert_panel_b_dataset

        return assert_panel_b_dataset(cfg)
    return assert_pilot_only(cfg)


def _load_items(cfg: PilotConfig) -> list[dict[str, Any]]:
    pairs, items = _expected_counts(cfg)
    if cfg.mode in {"production", "production_b"}:
        from rc.exp.phase1.p1_production import load_main_items

        return load_main_items(
            cfg.panel_dir,
            expected_items=items,
            expected_pairs=pairs,
        )
    return load_pilot_items(cfg.panel_dir, expected_items=items, expected_pairs=pairs)


# Mutable orchestrator markers — excluded from scientific SHA256SUMS so READY rewrite
# of STATE/current_stage.txt does not invalidate otherwise-correct archives.
_MUTABLE_SUM_PREFIXES = ("STATE/",)


def write_sums(directory: Path) -> Path:
    lines = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            rel = path.relative_to(directory).as_posix()
            if any(rel.startswith(p) for p in _MUTABLE_SUM_PREFIXES):
                continue
            lines.append(f"{sha256_file(path)}  {rel}")
    out = directory / "SHA256SUMS"
    out.write_text("\n".join(lines) + ("\n" if lines else ""))
    return out


def verify_sums(directory: Path) -> list[str]:
    sums = directory / "SHA256SUMS"
    if not sums.exists():
        raise PilotGuardError(f"missing {sums}")
    problems = []
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(maxsplit=1)
        rel = rel.strip()
        if any(rel.startswith(p) for p in _MUTABLE_SUM_PREFIXES):
            continue  # legacy archives may list STATE; ignore mutable markers
        path = directory / rel
        if not path.exists():
            problems.append(f"missing {rel}")
            continue
        if sha256_file(path) != digest:
            problems.append(f"sha mismatch {rel}")
    return problems


BackendFn = Callable[[str, Sequence[dict[str, Any]]], list[GenerationResult]]


def mock_backend(checkpoint: str, items: Sequence[dict[str, Any]]) -> list[GenerationResult]:
    """Deterministic CPU mock: LIVE → assigned; DEAD → baseline at DPO, assigned at SFT/final if odd."""
    mock_backend.is_mock = True  # type: ignore[attr-defined]
    out = []
    for i, rec in enumerate(items):
        role = rec["pair_role"]
        assigned = int(rec["v3"]["v"])
        baseline = int(rec["v3"]["baseline"])
        if role == "live":
            gen = assigned
        elif checkpoint == "DPO":
            gen = baseline
        elif checkpoint == "SFT":
            gen = assigned if i % 3 == 0 else baseline
        else:
            gen = assigned if i % 5 == 0 else baseline
        out.append(
            GenerationResult(
                item_id=rec["item"]["item_id"],
                pair_id=rec["pair_id"],
                pair_role=role,
                family_id=rec["item"]["family_id"],
                checkpoint=checkpoint,
                gen_value=gen,
                n_tokens=8 + (i % 4),
                seconds=0.01 + 0.001 * i,
                raw_text=str(gen),
            )
        )
    return out


mock_backend.is_mock = True  # type: ignore[attr-defined]


def _atomic_write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
    tmp.replace(path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _rows_from_generations(
    gens: Sequence[GenerationResult],
    items_by_id: Mapping[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for g in gens:
        rec = items_by_id[g.item_id]
        assigned = int(rec["v3"]["v"])
        baseline = int(rec["v3"]["baseline"])
        label = classify_generation(g.gen_value, assigned, baseline).value
        rows.append(
            {
                "checkpoint": g.checkpoint,
                "item_id": g.item_id,
                "pair_id": g.pair_id,
                "pair_role": g.pair_role,
                "family_id": g.family_id,
                "gen_value": g.gen_value,
                "assigned": assigned,
                "baseline": baseline,
                "label": label,
                "n_tokens": g.n_tokens,
                "n_prompt_tokens": getattr(g, "n_prompt_tokens", 0),
                "seconds": g.seconds,
                "exact_assigned": int(g.gen_value == assigned) if g.gen_value is not None else 0,
                "exact_baseline": int(g.gen_value == baseline) if g.gen_value is not None else 0,
            }
        )
    return rows


def _write_mock_margins_for_dry_run(path: Path, items: Sequence[dict[str, Any]]) -> None:
    """Deterministic fake margins for --mock lock tests only."""
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for rec in items:
        if rec["pair_role"] != "dead":
            continue
        # Distinct finite values; not scientific.
        rows.append({"pair_id": rec["pair_id"], "margin": f"{0.1 * (hash(rec['pair_id']) % 100) - 5:.6f}"})
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", "margin"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _guard_backend(cfg: PilotConfig, backend: BackendFn) -> None:
    if cfg.require_real_backend:
        try:
            assert_not_mock_backend(backend)
        except BackendError as exc:
            raise _map_backend_error(exc) from None


def _run_checkpoint(
    checkpoint: str,
    items: Sequence[dict[str, Any]],
    by_id: Mapping[str, dict[str, Any]],
    out_path: Path,
    backend: BackendFn,
    *,
    resume: bool,
) -> tuple[list[GenerationResult], dict[str, Any]]:
    existing = _read_jsonl(out_path) if resume else []
    done_ids = {r["item_id"] for r in existing}
    todo = [r for r in items if r["item"]["item_id"] not in done_ids]
    t0 = time.perf_counter()
    new_gens: list[GenerationResult] = []
    if todo:
        try:
            new_gens = backend(checkpoint, todo)
        except BackendError as exc:
            raise _map_backend_error(exc) from None
    # Merge: keep existing rows, append new
    new_rows = _rows_from_generations(new_gens, by_id)
    merged_by_id = {r["item_id"]: r for r in existing}
    for r in new_rows:
        merged_by_id[r["item_id"]] = r
    # Preserve item order from pilot roster
    ordered = []
    for rec in items:
        iid = rec["item"]["item_id"]
        if iid not in merged_by_id:
            raise PilotGuardError(f"{checkpoint}: missing output for {iid}")
        ordered.append(merged_by_id[iid])
    if len(ordered) != len(items):
        raise PilotGuardError(f"{checkpoint}: expected {len(items)} rows, got {len(ordered)}")
    # Duplicate check
    if len({r["item_id"] for r in ordered}) != len(ordered):
        raise PilotGuardError(f"{checkpoint}: duplicate item_id in outputs")
    _atomic_write_jsonl(out_path, ordered)
    elapsed = time.perf_counter() - t0
    timing = {
        "checkpoint": checkpoint,
        "wall_seconds": elapsed,
        "sum_item_seconds": sum(g.seconds for g in new_gens) + sum(float(r.get("seconds") or 0) for r in existing),
        "sum_tokens": sum(g.n_tokens for g in new_gens) + sum(int(r.get("n_tokens") or 0) for r in existing),
        "sum_prompt_tokens": sum(getattr(g, "n_prompt_tokens", 0) for g in new_gens)
        + sum(int(r.get("n_prompt_tokens") or 0) for r in existing),
        "n_items": len(ordered),
        "n_resumed": len(existing),
        "n_new": len(new_gens),
        "invalid_count": sum(1 for r in ordered if r["label"] == EndpointLabel.INVALID.value),
    }
    peak = getattr(backend, "last_peak_mem_gb", None)
    if peak is not None:
        timing["peak_mem_gb"] = peak
    last_timing = getattr(backend, "last_timing", None)
    if last_timing is not None:
        timing["load_seconds"] = last_timing.load_seconds
        timing["generate_seconds"] = last_timing.generate_seconds
        timing["margin_seconds"] = last_timing.margin_seconds
        timing["release_seconds"] = last_timing.release_seconds
    return new_gens, timing


def run_stage_sft_dpo(
    cfg: PilotConfig,
    backend: BackendFn,
    *,
    resume: bool | None = None,
) -> dict[str, Any]:
    resume = cfg.resume if resume is None else resume
    bind_deadlines(cfg)
    assert_inference_deadline(cfg, starting="sft_dpo")
    _guard_backend(cfg, backend)
    digests = _assert_dataset(cfg)
    items = _load_items(cfg)
    by_id = {r["item"]["item_id"]: r for r in items}
    stage_dir = cfg.out_dir / "stage_sft_dpo"
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "dataset_fingerprints.json").write_text(json.dumps(digests, indent=2))

    if isinstance(backend, RealOlmoBackend):
        backend.wall_deadline = perf_deadline_from_unix(cfg.inference_deadline_unix)

    timing = []
    peak_mem = []
    for ckpt in ("SFT", "DPO"):
        assert_inference_deadline(cfg, starting=f"{ckpt} checkpoint")
        out_path = stage_dir / f"{ckpt}.jsonl"
        try:
            _gens, tmeta = _run_checkpoint(ckpt, items, by_id, out_path, backend, resume=resume)
        except PilotGuardError:
            # Preserve whatever partial JSONL already landed.
            write_sums(stage_dir)
            raise
        timing.append(tmeta)
        peak_mem.append(tmeta.get("peak_mem_gb"))
        if ckpt == "DPO" and isinstance(backend, RealOlmoBackend) and backend.last_margins:
            write_margins_csv(cfg.out_dir / "dpo_margins.csv", backend.last_margins, dead_only=True)

    margin_path = cfg.out_dir / "dpo_margins.csv"
    if not margin_path.exists() and not cfg.require_real_backend:
        # Mock / dry-run only: deterministic placeholders so lock plumbing can be tested.
        # Never used when require_real_backend=True.
        _write_mock_margins_for_dry_run(cfg.out_dir / "dpo_margins.csv", items)
    if cfg.require_real_backend and not margin_path.exists():
        raise PilotGuardError("dpo_margins.csv missing after DPO stage (required in production)")
    if cfg.require_real_backend and margin_path.exists():
        # Refuse mock placeholder file if audit sidecar missing (real backend always writes audit).
        audit = cfg.out_dir / "dpo_margins_audit.csv"
        if not audit.exists():
            raise PilotGuardError(
                "production requires dpo_margins_audit.csv from real DPO teacher-forced scoring"
            )

    meta = {
        "stage": "sft_dpo",
        "timing": timing,
        "peak_mem_gb": peak_mem,
        "checkpoints": ["SFT", "DPO"],
        "revisions": {k: CHECKPOINT_REVISIONS[k] for k in ("SFT", "DPO")},
        "n_items_per_checkpoint": _expected_counts(cfg)[1],
        "mode": cfg.mode,
        "dpo_margins_sha256": sha256_file(margin_path) if margin_path.exists() else None,
        "dataset_fingerprints": digests,
    }
    (stage_dir / "stage_meta.json").write_text(json.dumps(meta, indent=2))
    write_sums(stage_dir)
    return meta


def run_stage_lock_predictions(cfg: PilotConfig) -> dict[str, Any]:
    """Build locked M0–M4 predictions for DPO-correct DEAD pilot items (no final labels)."""
    bind_deadlines(cfg)
    # Lock is CPU-only and may run inside the collect reserve window.
    if cfg.session_deadline_unix is not None and time.time() > float(cfg.session_deadline_unix):
        raise PilotGuardError("session deadline exceeded before lock_predictions; partial outputs preserved")
    _assert_dataset(cfg)
    stage_prev = cfg.out_dir / "stage_sft_dpo"
    problems = verify_sums(stage_prev)
    if problems:
        raise PilotGuardError(f"sft_dpo integrity failure: {problems}")
    dpo_path = stage_prev / "DPO.jsonl"
    sft_path = stage_prev / "SFT.jsonl"
    if not dpo_path.exists() or not sft_path.exists():
        raise PilotGuardError("SFT/DPO outputs required before lock_predictions")

    dpo_rows = _read_jsonl(dpo_path)
    sft_rows = _read_jsonl(sft_path)
    want = _expected_counts(cfg)[1]
    if len(dpo_rows) != want or len(sft_rows) != want:
        raise PilotGuardError(
            f"SFT/DPO coverage incomplete: SFT={len(sft_rows)} DPO={len(dpo_rows)} want {want}"
        )

    sft_follow = {
        r["pair_id"]: int(r["label"] == EndpointLabel.ASSIGNED.value)
        for r in sft_rows
        if r["pair_role"] == "dead"
    }
    eligible = []
    for r in dpo_rows:
        if r["pair_role"] != "dead":
            continue
        if r["label"] != EndpointLabel.CORRECT.value:
            continue
        eligible.append(r)

    margin_path = cfg.out_dir / "dpo_margins.csv"
    if not margin_path.exists():
        raise PilotGuardError(
            "dpo_margins.csv required before lock_predictions "
            "(raw DPO assigned−baseline log-odds; not OOF predictions)"
        )
    try:
        margins = load_margins_csv(margin_path)
    except BackendError as exc:
        raise _map_backend_error(exc) from None

    stage_dir = cfg.out_dir / "stage_lock_predictions"
    stage_dir.mkdir(parents=True, exist_ok=True)

    pred_dir = cfg.predictor_dir or (default_paths().output_dir / "predictors")
    pred_json = pred_dir / "predictors.json"
    if not pred_json.exists():
        alt = default_paths().output_dir / "readiness" / "predictors" / "predictors.json"
        pred_json = alt if alt.exists() else pred_json
    if not pred_json.exists():
        raise PilotGuardError(f"missing frozen predictors at {pred_json}")
    if cfg.predictor_sha256 and sha256_file(pred_json) != cfg.predictor_sha256:
        raise PilotGuardError("predictor SHA256 mismatch")

    payload = json.loads(pred_json.read_text())
    from rc.analysis.p1.logistic import FrozenPredictor

    models = {k: FrozenPredictor.from_dict(k, payload["models"][k]) for k in payload["models"]}

    items = _load_items(cfg)
    by_pair_dead = {r["pair_id"]: r for r in items if r["pair_role"] == "dead"}
    feature_rows = []
    missing_margin = []
    for r in eligible:
        pid = r["pair_id"]
        if pid not in margins:
            missing_margin.append(pid)
            continue
        m = margins[pid]
        if not math.isfinite(m):
            raise PilotGuardError(f"non-finite margin for eligible pair {pid}")
        rec = by_pair_dead[pid]
        cell = rec["item"]["cell"]
        feature_rows.append(
            {
                "pair_id": pid,
                "family_id": r["family_id"],
                "SFT": float(sft_follow.get(pid, 0)),
                "margin": m,
                "tier": rec["v3"]["tier"],
                "template": cell["template_id"],
                "consumer": cell["consumer"],
                "alias": cell["alias"],
                "hq": int(bool(rec["v3"].get("query_expr"))),
            }
        )

    if missing_margin:
        raise PilotGuardError(
            f"missing DPO margins for {len(missing_margin)} eligible DEAD pairs "
            f"(e.g. {missing_margin[:3]})"
        )

    import pandas as pd

    if not feature_rows and eligible:
        raise PilotGuardError("eligible DPO-correct DEAD items present but no locked feature rows")

    if feature_rows:
        frame = pd.DataFrame(feature_rows)
        locked = locked_predictions_template(models, frame)
        locked_path = stage_dir / "locked_predictions.csv"
        locked.to_csv(locked_path, index=False)
        lock_sha = sha256_file(locked_path)
    else:
        # No DPO-correct DEAD in pilot — still emit empty lock with header for schema.
        locked_path = stage_dir / "locked_predictions.csv"
        locked_path.write_text("pair_id,family_id\n")
        lock_sha = sha256_file(locked_path)

    meta = {
        "stage": "lock_predictions",
        "n_dpo_correct_dead": len(eligible),
        "n_locked": len(feature_rows),
        "skipped_missing_margin": 0,
        "locked_predictions_sha256": lock_sha,
        "predictors_sha256": sha256_file(pred_json),
        "predictors_fingerprint": payload.get("fingerprint_sha256"),
        "dpo_margins_sha256": sha256_file(margin_path),
        "note": (
            "Predictions locked before final checkpoint evaluation. "
            "Margins are raw DPO assigned−baseline log-odds (L1 donor_clean definition)."
        ),
    }
    (stage_dir / "stage_meta.json").write_text(json.dumps(meta, indent=2))
    write_sums(stage_dir)
    return meta


def run_stage_final(
    cfg: PilotConfig,
    backend: BackendFn,
    *,
    resume: bool | None = None,
) -> dict[str, Any]:
    resume = cfg.resume if resume is None else resume
    bind_deadlines(cfg)
    assert_inference_deadline(cfg, starting="final_score")
    _guard_backend(cfg, backend)
    _assert_dataset(cfg)
    lock_dir = cfg.out_dir / "stage_lock_predictions"
    if not (lock_dir / "locked_predictions.csv").exists():
        raise PilotGuardError("prediction lock required before final evaluation")
    if not (lock_dir / "SHA256SUMS").exists():
        raise PilotGuardError("prediction lock SHA256SUMS missing; refuse final_score")
    problems = verify_sums(lock_dir)
    if problems:
        raise PilotGuardError(f"lock stage integrity failure: {problems}")

    items = _load_items(cfg)
    by_id = {r["item"]["item_id"]: r for r in items}
    stage_dir = cfg.out_dir / "stage_final"
    stage_dir.mkdir(parents=True, exist_ok=True)
    out_path = stage_dir / "final.jsonl"

    if isinstance(backend, RealOlmoBackend):
        backend.wall_deadline = perf_deadline_from_unix(cfg.inference_deadline_unix)

    try:
        _gens, timing = _run_checkpoint("final", items, by_id, out_path, backend, resume=resume)
    except PilotGuardError:
        write_sums(stage_dir)
        raise
    rows = _read_jsonl(out_path)
    want = _expected_counts(cfg)[1]
    if len(rows) != want:
        raise PilotGuardError(f"final coverage incomplete: {len(rows)} != {want}")

    dead = [r for r in rows if r["pair_role"] == "dead"]
    live = [r for r in rows if r["pair_role"] == "live"]
    invalid_dead = sum(1 for r in dead if r["label"] == EndpointLabel.INVALID.value)
    eligible_yield = {
        "n_dead": len(dead),
        "n_live": len(live),
        "n_dead_assigned": sum(r["exact_assigned"] for r in dead),
        "n_dead_correct": sum(r["exact_baseline"] for r in dead),
        "n_dead_invalid": invalid_dead,
    }
    if cfg.mode == "production":
        done_note = "Production Panel A complete. Pilot remains excluded from production analyses."
    elif cfg.mode == "production_b":
        done_note = (
            "Production Panel B complete. Report separately from Panel A; never pool. "
            "Pilot remains excluded from production analyses."
        )
    else:
        done_note = "Pilot complete. Do not start production automatically."
    meta = {
        "stage": "final_score",
        "timing": timing,
        "n_dead": len(dead),
        "n_live": len(live),
        "dead_invalid_rate": invalid_dead / len(dead) if dead else None,
        "live_assigned_rate": sum(r["exact_assigned"] for r in live) / len(live) if live else None,
        "dead_assigned_rate": sum(r["exact_assigned"] for r in dead) / len(dead) if dead else None,
        "dead_correct_rate": sum(r["exact_baseline"] for r in dead) / len(dead) if dead else None,
        "eligible_cohort_yield": eligible_yield,
        "locked_predictions_sha256": json.loads((lock_dir / "stage_meta.json").read_text())[
            "locked_predictions_sha256"
        ],
        "production_auto_start": False,
        "mode": cfg.mode,
        "note": done_note,
    }
    (stage_dir / "stage_meta.json").write_text(json.dumps(meta, indent=2))
    write_sums(stage_dir)
    return meta


def estimate_production_cost(
    pilot_meta: Mapping[str, Any],
    *,
    production_pairs: int = 1000,
    pilot_pairs: int = 40,
    rupees_per_hour: float = A100_RUPEES_PER_HOUR,
    setup_hours: float = 0.25,
) -> dict[str, Any]:
    """Scale pilot measured seconds to production; compare to ceilings.

    Pair-proportional work (generate, teacher-forced scoring/margins) scales by
    ``production_pairs / pilot_pairs``. Checkpoint load/release overhead scales
    with the number of checkpoints only — never multiplied by the pair scale
    factor (do not treat three loads as 75 loads when going 40→1000).
    """
    t = pilot_meta.get("timing")
    rows: list[Mapping[str, Any]]
    if isinstance(t, list):
        rows = [x for x in t if isinstance(x, Mapping)]
    elif isinstance(t, Mapping):
        rows = [t]
    else:
        rows = []

    load_s = sum(float(x.get("load_seconds") or 0) for x in rows)
    release_s = sum(float(x.get("release_seconds") or 0) for x in rows)
    generate_s = sum(float(x.get("generate_seconds") or 0) for x in rows)
    margin_s = sum(float(x.get("margin_seconds") or 0) for x in rows)
    wall_s = sum(float(x.get("wall_seconds") or 0) for x in rows)
    tokens = sum(int(x.get("sum_tokens") or 0) for x in rows)

    # When detailed fields are missing (mock), attribute residual wall to generate.
    detailed = load_s + release_s + generate_s + margin_s
    if detailed <= 0 and wall_s > 0:
        generate_s = wall_s
        detailed = wall_s
    residual = max(0.0, wall_s - detailed)

    scale = production_pairs / max(pilot_pairs, 1)
    scaled_generate = generate_s * scale
    scaled_margin = margin_s * scale
    scaled_residual = residual * scale
    # Load/release: same three checkpoints in production → do NOT × scale.
    prod_seconds = (
        load_s
        + release_s
        + scaled_generate
        + scaled_margin
        + scaled_residual
        + setup_hours * 3600.0
    )
    hours = prod_seconds / 3600.0
    rupees = hours * rupees_per_hour
    forwards = production_pairs * 2 * 3 * 16
    fwd_cost = cost_from_forwards(forwards, setup_hours=setup_hours, model_family_name="olmo")
    return {
        "pilot_wall_seconds_measured": wall_s,
        "pilot_tokens": tokens,
        "components_pilot_seconds": {
            "load": load_s,
            "release": release_s,
            "generate": generate_s,
            "margin_scoring": margin_s,
            "residual_wall": residual,
        },
        "components_production_seconds": {
            "load": load_s,
            "release": release_s,
            "generate": scaled_generate,
            "margin_scoring": scaled_margin,
            "residual_wall": scaled_residual,
            "setup": setup_hours * 3600.0,
        },
        "pair_scale": scale,
        "load_scaled_by_pairs": False,
        "production_pairs": production_pairs,
        "scaled_wall_hours": hours,
        "scaled_rupees": rupees,
        "pilot_max_rupees": PILOT_MAX_RUPEES,
        "pilot_max_minutes_approx": round(60 * PILOT_MAX_RUPEES / rupees_per_hour, 1),
        "production_ceiling_rupees": PRODUCTION_CEILING_RUPEES,
        "within_production_ceiling": rupees <= PRODUCTION_CEILING_RUPEES if wall_s > 0 else None,
        "rupees_per_hour_gst_inclusive": rupees_per_hour,
        "forwards_scenario": asdict(fwd_cost),
        "note": (
            "Generate/margin scale with pairs; checkpoint load/release counted once per "
            "checkpoint. Do not auto-start production."
        ),
    }


def write_runtime_report(cfg: PilotConfig, results: Mapping[str, Any]) -> Path:
    path = cfg.out_dir / cfg.runtime_name
    path.write_text(json.dumps(results, indent=2, default=str))
    return path


def accumulate_and_write_reports(cfg: PilotConfig, results: dict[str, Any]) -> dict[str, Any]:
    """Merge this invocation into durable summary / runtime_report (no clobber)."""
    prior = load_prior_summary(cfg.out_dir, summary_name=cfg.summary_name)
    merged_stages = dict(prior.get("stages") or {})
    merged_stages.update(results.get("stages") or {})
    results["stages"] = merged_stages
    timings = collect_checkpoint_timings(cfg.out_dir, merged_stages)
    results["timing_all_checkpoints"] = timings
    results["cost_projection"] = estimate_production_cost({"timing": timings})
    deadline = load_global_deadline(cfg.out_dir)
    if deadline:
        results["global_deadline"] = deadline
        results["seconds_to_inference_deadline"] = float(deadline["inference_deadline_unix"]) - time.time()
        results["seconds_to_session_deadline"] = float(deadline["session_deadline_unix"]) - time.time()
    results["production_auto_start"] = False
    results["mode"] = cfg.mode
    # Preserve earliest wall_started_unix if present
    if "wall_started_unix" not in results and prior.get("wall_started_unix") is not None:
        results["wall_started_unix"] = prior["wall_started_unix"]
    (cfg.out_dir / cfg.summary_name).write_text(json.dumps(results, indent=2, default=str))
    write_runtime_report(cfg, results)
    write_sums(cfg.out_dir)
    return results


def run_pilot_pipeline(
    cfg: PilotConfig,
    backend: BackendFn | None = None,
    *,
    stages: Sequence[str] = STAGES,
) -> dict[str, Any]:
    if backend is None:
        if cfg.require_real_backend:
            backend = RealOlmoBackend(device="cuda", local_files_only=True, production=True)
        else:
            backend = mock_backend
    _guard_backend(cfg, backend)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    bind_deadlines(cfg)
    t_wall0 = time.perf_counter()
    results: dict[str, Any] = {
        "stages": {},
        "wall_started": t_wall0,
        "wall_started_unix": time.time(),
    }
    try:
        if "sft_dpo" in stages:
            results["stages"]["sft_dpo"] = run_stage_sft_dpo(cfg, backend)
        if "lock_predictions" in stages:
            results["stages"]["lock_predictions"] = run_stage_lock_predictions(cfg)
        if "final_score" in stages:
            results["stages"]["final_score"] = run_stage_final(cfg, backend)
    except BackendError as exc:
        # Still persist whatever stages completed before the failure.
        results["error"] = str(exc)
        accumulate_and_write_reports(cfg, results)
        raise _map_backend_error(exc) from None
    except PilotGuardError as exc:
        results["error"] = str(exc)
        accumulate_and_write_reports(cfg, results)
        raise

    results["wall_seconds_this_invocation"] = time.perf_counter() - t_wall0
    return accumulate_and_write_reports(cfg, results)


def pilot_cli_help() -> str:
    return """P1 Panel A pilot (40 pairs only)

GPU host (real Olmo, offline cache):

  uv run python -m rc.exp.phase1.p1_pilot_cli preflight \\
    --panel research/p1/outputs/datasets/panel_a \\
    --out store/runs/p1_pilot_a

  uv run python -m rc.exp.phase1.p1_pilot_cli run \\
    --panel research/p1/outputs/datasets/panel_a \\
    --out store/runs/p1_pilot_a \\
    --stage sft_dpo

  uv run python -m rc.exp.phase1.p1_pilot_cli run \\
    --panel research/p1/outputs/datasets/panel_a \\
    --out store/runs/p1_pilot_a \\
    --stage lock_predictions

  uv run python -m rc.exp.phase1.p1_pilot_cli run \\
    --panel research/p1/outputs/datasets/panel_a \\
    --out store/runs/p1_pilot_a \\
    --stage final_score

CPU dry-run only: add --mock (rejected when --require-real).

Pilot budget ≤ ₹65 (~46 min @ ₹84.24/h GST-incl.). Production ceiling ₹430
requires a separate decision. Refuses --production and main roster execution.
"""
