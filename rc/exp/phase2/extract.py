"""S1 representation extraction pipeline (production-capable; CPU dry-run safe)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rc.exp.phase2.act_cache import ActivationCache, CacheKey, capture_selected_resid
from rc.exp.phase2.checkpoints import CHECKPOINT_PINS, OLMO_N_LAYERS, assert_pins_match_backend
from rc.exp.phase2.sites import AlignedSites, AlignmentError, assert_positions_in_range
from rc.exp.phase2.storage_estimate import default_pilot_report, estimate_storage
from rc.exp.phase2.trajectories import TrajectoryRow, summary_table

DEFAULT_LAYERS = tuple(range(0, OLMO_N_LAYERS, 2))  # every 2nd layer


@dataclass
class ExtractConfig:
    out_dir: Path
    checkpoints: tuple[str, ...] = ("SFT", "DPO", "RLVR", "final")
    layers: tuple[int, ...] = DEFAULT_LAYERS
    dry_run: bool = True
    resume: bool = True
    budget_rupees: float = 350.0
    study: str = "S1"


@dataclass
class ExtractPlan:
    n_items: int
    checkpoints: list[str]
    layers: list[int]
    storage: dict[str, Any]
    cost: dict[str, Any]
    claim_boundary: str
    pins: dict[str, str] = field(default_factory=dict)


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def plan_extraction(
    rows: Sequence[TrajectoryRow],
    cfg: ExtractConfig,
) -> ExtractPlan:
    pins = assert_pins_match_backend()
    storage = estimate_storage(
        n_items=len(rows),
        n_checkpoints=len(cfg.checkpoints),
        n_layers=len(cfg.layers),
    )
    report = default_pilot_report()
    return ExtractPlan(
        n_items=len(rows),
        checkpoints=list(cfg.checkpoints),
        layers=list(cfg.layers),
        storage=storage.__dict__,
        cost=report["s1"],
        claim_boundary=(
            "Panel A/B and historical trajectories are retrospective only; "
            "new mechanistic predictions need Val-C / discovery-held-out families."
        ),
        pins=pins,
    )


def extract_one(
    loaded,
    *,
    item_id: str,
    checkpoint: str,
    aligned: AlignedSites,
    layers: Sequence[int],
    cache: ActivationCache,
    resume: bool = True,
) -> dict[str, Any]:
    revision = CHECKPOINT_PINS[checkpoint]["revision"]
    key = CacheKey(
        item_id=item_id,
        checkpoint=checkpoint,
        revision=revision,
        site_keys=tuple(sorted(aligned.positions.keys())),
        layers=tuple(int(L) for L in layers),
        prompt_sha256=prompt_sha256(aligned.prompt_text),
    )
    if resume and cache.has(key):
        return {"status": "skipped", "digest": key.digest(), "entry": asdict(cache._known[key.digest()])}
    assert_positions_in_range(aligned.positions, len(aligned.ids))
    arrays = capture_selected_resid(loaded, aligned.ids, aligned.positions, layers)
    entry = cache.store(
        key,
        arrays,
        positions=aligned.positions,
        extra={"n_tokens": len(aligned.ids)},
        d_model=int(arrays["resid"].shape[-1]),
    )
    return {"status": "wrote", "digest": key.digest(), "entry": asdict(entry)}


def run_dry(
    rows: Sequence[TrajectoryRow],
    cfg: ExtractConfig,
) -> dict[str, Any]:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    plan = plan_extraction(rows, cfg)
    traj = summary_table(list(rows))
    payload = {
        "study": "S1",
        "mode": "dry_run",
        "plan": plan.__dict__,
        "trajectories": traj,
        "budget_ceiling": cfg.budget_rupees,
        "within_budget": plan.cost.get("within_budget"),
        "result_status": "NO_EXPERIMENTAL_RESULTS",
    }
    out = cfg.out_dir / "s1_dry_run.json"
    out.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return payload


def validate_aligned_or_raise(aligned: AlignedSites, required: Sequence[str]) -> None:
    missing = [k for k in required if k not in aligned.positions]
    if missing:
        raise AlignmentError(f"missing required sites: {missing}")
