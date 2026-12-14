"""P1 Panel A pilot runner — GPU execution path with CPU-mockable backend.

Hard rules:
- Pilot command accepts only the 40-pair Panel A pilot roster.
- Production datasets are refused.
- Stages are separate; final evaluation cannot run before prediction lock.
- No automatic promotion from pilot to production.
- Favourable scientific outcomes never trigger early stop.

This module does not download weights or start cloud GPUs. Callers supply a
backend (real GPU or mock) that yields generations.
"""

from __future__ import annotations

import hashlib
import json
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

PILOT_MAX_RUPEES = 65.0
PRODUCTION_CEILING_RUPEES = 430.0
CHECKPOINTS = ("SFT", "DPO", "final")
CHECKPOINT_REVISIONS = {
    "SFT": "olmo3-7b-think-sft",
    "DPO": "olmo3-7b-think-dpo",
    "final": "olmo3-7b-think",
}
STAGES = ("sft_dpo", "lock_predictions", "final_score")


class PilotGuardError(RuntimeError):
    """Raised when a pilot safety invariant is violated."""


@dataclass
class GenerationResult:
    item_id: str
    pair_id: str
    pair_role: str
    family_id: str
    checkpoint: str
    gen_value: int | None
    n_tokens: int
    seconds: float
    raw_text: str = ""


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


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_pilot_items(panel_dir: Path) -> list[dict[str, Any]]:
    path = panel_dir / "pilot" / "items.jsonl.zst"
    if not path.exists():
        raise PilotGuardError(f"missing pilot items: {path}")
    # Refuse if caller pointed at production main by mistake via allow flag later
    raw = zstandard.ZstdDecompressor().decompress(path.read_bytes())
    rows = [json.loads(line) for line in raw.decode().splitlines() if line]
    if len(rows) != 80:
        raise PilotGuardError(f"pilot must contain 40 LIVE/DEAD pairs (80 rows); got {len(rows)//2} pairs")
    return rows


def assert_pilot_only(cfg: PilotConfig) -> dict[str, str]:
    """Hard-stop production execution through the pilot entrypoint."""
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
    # Fingerprint main but never load it for scoring
    if main.exists():
        digests["main_items_present_not_loaded"] = sha256_file(main)
    if cfg.dataset_sha256 and digests["pilot_items"] != cfg.dataset_sha256:
        raise PilotGuardError("pilot dataset SHA256 mismatch vs locked config")
    return digests


def write_sums(directory: Path) -> Path:
    lines = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            rel = path.relative_to(directory).as_posix()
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
        path = directory / rel.strip()
        if not path.exists():
            problems.append(f"missing {rel}")
            continue
        if sha256_file(path) != digest:
            problems.append(f"sha mismatch {rel}")
    return problems


BackendFn = Callable[[str, Sequence[dict[str, Any]]], list[GenerationResult]]


def mock_backend(checkpoint: str, items: Sequence[dict[str, Any]]) -> list[GenerationResult]:
    """Deterministic CPU mock: LIVE → assigned; DEAD → baseline at DPO, assigned at SFT/final if odd."""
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


def _atomic_write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    tmp.replace(path)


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
                "seconds": g.seconds,
                "exact_assigned": int(g.gen_value == assigned) if g.gen_value is not None else 0,
                "exact_baseline": int(g.gen_value == baseline) if g.gen_value is not None else 0,
            }
        )
    return rows


def run_stage_sft_dpo(
    cfg: PilotConfig,
    backend: BackendFn,
    *,
    resume: bool = True,
) -> dict[str, Any]:
    digests = assert_pilot_only(cfg)
    items = load_pilot_items(cfg.panel_dir)
    by_id = {r["item"]["item_id"]: r for r in items}
    stage_dir = cfg.out_dir / "stage_sft_dpo"
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "dataset_fingerprints.json").write_text(json.dumps(digests, indent=2))

    timing = []
    peak_mem = []
    for ckpt in ("SFT", "DPO"):
        out_path = stage_dir / f"{ckpt}.jsonl"
        if resume and out_path.exists():
            continue
        t0 = time.perf_counter()
        gens = backend(ckpt, items)
        elapsed = time.perf_counter() - t0
        rows = _rows_from_generations(gens, by_id)
        _atomic_write_jsonl(out_path, rows)
        timing.append(
            {
                "checkpoint": ckpt,
                "wall_seconds": elapsed,
                "sum_item_seconds": sum(g.seconds for g in gens),
                "sum_tokens": sum(g.n_tokens for g in gens),
                "n_items": len(gens),
            }
        )
        # Backend may stash peak memory on function attribute
        peak_mem.append(getattr(backend, "last_peak_mem_gb", None))

    meta = {
        "stage": "sft_dpo",
        "timing": timing,
        "peak_mem_gb": peak_mem,
        "checkpoints": ["SFT", "DPO"],
        "revisions": {k: CHECKPOINT_REVISIONS[k] for k in ("SFT", "DPO")},
    }
    (stage_dir / "stage_meta.json").write_text(json.dumps(meta, indent=2))
    write_sums(stage_dir)
    return meta


def run_stage_lock_predictions(cfg: PilotConfig) -> dict[str, Any]:
    """Build locked M0–M4 predictions for DPO-correct DEAD pilot items (no final labels)."""
    assert_pilot_only(cfg)
    stage_prev = cfg.out_dir / "stage_sft_dpo"
    problems = verify_sums(stage_prev)
    if problems:
        raise PilotGuardError(f"sft_dpo integrity failure: {problems}")
    dpo_path = stage_prev / "DPO.jsonl"
    sft_path = stage_prev / "SFT.jsonl"
    if not dpo_path.exists() or not sft_path.exists():
        raise PilotGuardError("SFT/DPO outputs required before lock_predictions")

    dpo_rows = [json.loads(line) for line in dpo_path.read_text().splitlines() if line]
    sft_rows = [json.loads(line) for line in sft_path.read_text().splitlines() if line]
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

    # Margins: pilot has no L1 donor scores yet — require external margin file or use NaN guard
    margin_path = cfg.out_dir / "dpo_margins.csv"
    margins = {}
    if margin_path.exists():
        import csv

        for row in csv.DictReader(margin_path.open()):
            margins[row["pair_id"]] = float(row["margin"])

    stage_dir = cfg.out_dir / "stage_lock_predictions"
    stage_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen predictors from readiness/predictors or research outputs
    pred_dir = cfg.predictor_dir or (default_paths().output_dir / "predictors")
    pred_json = pred_dir / "predictors.json"
    if not pred_json.exists():
        # fall back to readiness immutable copy
        alt = default_paths().output_dir / "readiness" / "predictors" / "predictors.json"
        pred_json = alt if alt.exists() else pred_json
    if not pred_json.exists():
        raise PilotGuardError(f"missing frozen predictors at {pred_json}")
    if cfg.predictor_sha256 and sha256_file(pred_json) != cfg.predictor_sha256:
        raise PilotGuardError("predictor SHA256 mismatch")

    payload = json.loads(pred_json.read_text())
    from rc.analysis.p1.logistic import FrozenPredictor

    models = {k: FrozenPredictor.from_dict(k, payload["models"][k]) for k in payload["models"]}

    # Need structural features from pilot items
    items = load_pilot_items(cfg.panel_dir)
    by_pair_dead = {
        r["pair_id"]: r
        for r in items
        if r["pair_role"] == "dead"
    }
    feature_rows = []
    skipped_missing_margin = 0
    for r in eligible:
        pid = r["pair_id"]
        if pid not in margins:
            skipped_missing_margin += 1
            continue
        rec = by_pair_dead[pid]
        cell = rec["item"]["cell"]
        feature_rows.append(
            {
                "pair_id": pid,
                "family_id": r["family_id"],
                "SFT": float(sft_follow.get(pid, 0)),
                "margin": margins[pid],
                "tier": rec["v3"]["tier"],
                "template": cell["template_id"],
                "consumer": cell["consumer"],
                "alias": cell["alias"],
                "hq": int(bool(rec["v3"].get("query_expr"))),
            }
        )

    import pandas as pd

    if feature_rows:
        frame = pd.DataFrame(feature_rows)
        locked = locked_predictions_template(models, frame)
        locked_path = stage_dir / "locked_predictions.csv"
        locked.to_csv(locked_path, index=False)
        lock_sha = sha256_file(locked_path)
    else:
        locked_path = stage_dir / "locked_predictions.csv"
        locked_path.write_text("pair_id,family_id\n")
        lock_sha = sha256_file(locked_path)

    meta = {
        "stage": "lock_predictions",
        "n_dpo_correct_dead": len(eligible),
        "n_locked": len(feature_rows),
        "skipped_missing_margin": skipped_missing_margin,
        "locked_predictions_sha256": lock_sha,
        "predictors_sha256": sha256_file(pred_json),
        "predictors_fingerprint": payload.get("fingerprint_sha256"),
        "note": (
            "Predictions locked before final checkpoint evaluation. "
            "Missing margins must be supplied via dpo_margins.csv from scored DPO logits."
        ),
    }
    (stage_dir / "stage_meta.json").write_text(json.dumps(meta, indent=2))
    write_sums(stage_dir)
    return meta


def run_stage_final(
    cfg: PilotConfig,
    backend: BackendFn,
    *,
    resume: bool = True,
) -> dict[str, Any]:
    assert_pilot_only(cfg)
    lock_dir = cfg.out_dir / "stage_lock_predictions"
    if not (lock_dir / "locked_predictions.csv").exists():
        raise PilotGuardError("prediction lock required before final evaluation")
    problems = verify_sums(lock_dir)
    if problems:
        raise PilotGuardError(f"lock stage integrity failure: {problems}")

    items = load_pilot_items(cfg.panel_dir)
    by_id = {r["item"]["item_id"]: r for r in items}
    stage_dir = cfg.out_dir / "stage_final"
    stage_dir.mkdir(parents=True, exist_ok=True)
    out_path = stage_dir / "final.jsonl"
    if not (resume and out_path.exists()):
        t0 = time.perf_counter()
        gens = backend("final", items)
        elapsed = time.perf_counter() - t0
        rows = _rows_from_generations(gens, by_id)
        _atomic_write_jsonl(out_path, rows)
        timing = {
            "checkpoint": "final",
            "wall_seconds": elapsed,
            "sum_item_seconds": sum(g.seconds for g in gens),
            "sum_tokens": sum(g.n_tokens for g in gens),
            "n_items": len(gens),
        }
    else:
        rows = [json.loads(line) for line in out_path.read_text().splitlines() if line]
        timing = {"checkpoint": "final", "resumed": True, "n_items": len(rows)}

    dead = [r for r in rows if r["pair_role"] == "dead"]
    live = [r for r in rows if r["pair_role"] == "live"]
    invalid_dead = sum(1 for r in dead if r["label"] == EndpointLabel.INVALID.value)
    meta = {
        "stage": "final_score",
        "timing": timing,
        "n_dead": len(dead),
        "n_live": len(live),
        "dead_invalid_rate": invalid_dead / len(dead) if dead else None,
        "live_assigned_rate": sum(r["exact_assigned"] for r in live) / len(live) if live else None,
        "dead_assigned_rate": sum(r["exact_assigned"] for r in dead) / len(dead) if dead else None,
        "dead_correct_rate": sum(r["exact_baseline"] for r in dead) / len(dead) if dead else None,
        "locked_predictions_sha256": json.loads((lock_dir / "stage_meta.json").read_text())[
            "locked_predictions_sha256"
        ],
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
) -> dict[str, Any]:
    """Scale pilot measured seconds to production; compare to ceilings."""
    # Collect wall times from stage metas if present
    seconds = 0.0
    tokens = 0
    for key in ("timing",):
        t = pilot_meta.get(key)
        if isinstance(t, list):
            seconds += sum(float(x.get("wall_seconds") or 0) for x in t)
            tokens += sum(int(x.get("sum_tokens") or 0) for x in t)
        elif isinstance(t, dict):
            seconds += float(t.get("wall_seconds") or 0)
            tokens += int(t.get("sum_tokens") or 0)
    scale = production_pairs / max(pilot_pairs, 1)
    # three checkpoints
    prod_seconds = seconds * scale
    # if only partial stages measured, note it
    hours = prod_seconds / 3600.0
    rupees = hours * rupees_per_hour
    # Also forwards-based bound
    forwards = production_pairs * 2 * 3 * 16  # pairs × roles × ckpts × mid forwards
    fwd_cost = cost_from_forwards(forwards, setup_hours=0.25, model_family_name="olmo")
    return {
        "pilot_wall_seconds_measured": seconds,
        "pilot_tokens": tokens,
        "production_pairs": production_pairs,
        "scaled_wall_hours": hours,
        "scaled_rupees": rupees,
        "pilot_max_rupees": PILOT_MAX_RUPEES,
        "production_ceiling_rupees": PRODUCTION_CEILING_RUPEES,
        "within_production_ceiling": rupees <= PRODUCTION_CEILING_RUPEES if seconds > 0 else None,
        "forwards_scenario": asdict(fwd_cost),
        "note": "Scaled wall estimate requires complete pilot timing across SFT/DPO/final.",
    }


def run_pilot_pipeline(
    cfg: PilotConfig,
    backend: BackendFn | None = None,
    *,
    stages: Sequence[str] = STAGES,
) -> dict[str, Any]:
    backend = backend or mock_backend
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"stages": {}}
    if "sft_dpo" in stages:
        results["stages"]["sft_dpo"] = run_stage_sft_dpo(cfg, backend)
    if "lock_predictions" in stages:
        results["stages"]["lock_predictions"] = run_stage_lock_predictions(cfg)
    if "final_score" in stages:
        results["stages"]["final_score"] = run_stage_final(cfg, backend)
    # Aggregate cost projection
    timing_bits = []
    for stage in results["stages"].values():
        if "timing" in stage:
            timing_bits.append({"timing": stage["timing"]})
    merged_timing: dict[str, Any] = {"timing": []}
    for bit in timing_bits:
        t = bit["timing"]
        if isinstance(t, list):
            merged_timing["timing"].extend(t)
        else:
            merged_timing["timing"].append(t)
    results["cost_projection"] = estimate_production_cost(merged_timing)
    (cfg.out_dir / "pilot_summary.json").write_text(json.dumps(results, indent=2, default=str))
    write_sums(cfg.out_dir)
    return results


def pilot_cli_help() -> str:
    return """P1 Panel A pilot (40 pairs only)

Example (GPU host; do not run here):

  uv run python -m rc.exp.phase1.p1_pilot_cli \\
    --panel research/p1/outputs/datasets/panel_a \\
    --out store/runs/p1_pilot_a \\
    --stage sft_dpo

Then lock predictions (after writing dpo_margins.csv), then --stage final_score.

Pilot budget ≤ ₹65. Production ceiling ₹430 requires a separate decision.
Refuses --production and main roster execution.
"""
