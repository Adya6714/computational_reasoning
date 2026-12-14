"""P1 Panel A production runner — 1000 main pairs, family-disjoint from pilot.

Separate entrypoint from the pilot CLI. Does not weaken pilot guards.
Pilot outputs remain excluded from production analyses and sample selection.
Panel B is refused. Frozen scientific protocol is unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import zstandard

from rc.common.hashing import sha256_file
from rc.exp.phase1.common import A100_RUPEES_PER_HOUR
from rc.exp.phase1.p1_pilot import (
    COLLECT_RESERVE_SECONDS,
    PRODUCTION_CEILING_RUPEES,
    PilotConfig,
    PilotGuardError,
    run_pilot_pipeline,
)

# Frozen Panel A hashes (P1-replication / build_summary).
HASH_MAIN_ITEMS = "b58d5a32d4bfe99ce5e00c25c4afdf451f72e10b09712af773c30213acbe3f24"
HASH_MAIN_ROSTER = "ddce0273ba1d344ba499e18b5ab19323190ff2a9c5c9dd8e810709a760a35ae5"
HASH_PILOT_ITEMS = "39ecd0ca6537669363c2f5270a8483dbefc227bd6148967f22a40cee1712e52b"
HASH_PILOT_ROSTER = "b0bdc45b5e686f03415a784b7dd38ad11fad1856eb646d7939c27c4a78e5086f"
HASH_PREDICTORS = "c6cc1ab4da51108e2f032082f2673c8c3642c6d04334f6c2f106445eb2f1cc79"

PRODUCTION_PAIRS = 1000
PRODUCTION_ITEMS = 2000
DEFAULT_BUDGET_RUPEES = 150.0
SUMMARY_NAME = "production_summary.json"
RUNTIME_NAME = "runtime_report.json"


class ProductionGuardError(PilotGuardError):
    """Production dataset / budget / panel invariant failure."""


def session_budget_seconds(budget_rupees: float, rupees_per_hour: float = A100_RUPEES_PER_HOUR) -> int:
    return int(round(3600.0 * float(budget_rupees) / float(rupees_per_hour)))


def load_main_items(
    panel_dir: Path,
    *,
    expected_items: int = PRODUCTION_ITEMS,
    expected_pairs: int = PRODUCTION_PAIRS,
) -> list[dict[str, Any]]:
    path = Path(panel_dir) / "main" / "items.jsonl.zst"
    if not path.exists():
        raise ProductionGuardError(f"missing main items: {path}")
    raw = zstandard.ZstdDecompressor().decompress(path.read_bytes())
    rows = [json.loads(line) for line in raw.decode().splitlines() if line]
    if len(rows) != expected_items:
        raise ProductionGuardError(
            f"production must contain {expected_pairs} LIVE/DEAD pairs ({expected_items} rows); "
            f"got {len(rows) // 2} pairs / {len(rows)} rows"
        )
    ids = [r["item"]["item_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ProductionGuardError("duplicate item_id in main roster")
    roles = {r["pair_role"] for r in rows}
    if roles != {"live", "dead"}:
        raise ProductionGuardError(f"unexpected pair_role set: {roles}")
    n_live = sum(1 for r in rows if r["pair_role"] == "live")
    n_dead = sum(1 for r in rows if r["pair_role"] == "dead")
    if n_live != expected_pairs or n_dead != expected_pairs:
        raise ProductionGuardError(f"live/dead imbalance: live={n_live} dead={n_dead}")
    return rows


def _family_ids(rows: list[dict[str, Any]]) -> set[str]:
    return {str(r["item"]["family_id"]) for r in rows}


def assert_production_dataset(cfg: PilotConfig) -> dict[str, str]:
    """Verify frozen main hashes, zero pilot-family overlap, Panel A only."""
    if cfg.mode != "production":
        raise ProductionGuardError(f"assert_production_dataset called with mode={cfg.mode!r}")
    panel = Path(cfg.panel_dir)
    # Refuse Panel B paths / harder distractor panels by directory name.
    if "panel_b" in panel.as_posix().lower():
        raise ProductionGuardError("Panel B execution is forbidden in this runner")

    main_items = panel / "main" / "items.jsonl.zst"
    main_roster = panel / "main" / "roster.csv"
    pilot_items = panel / "pilot" / "items.jsonl.zst"
    pilot_roster = panel / "pilot" / "roster.csv"
    for path in (main_items, main_roster, pilot_items, pilot_roster):
        if not path.exists():
            raise ProductionGuardError(f"missing required dataset artifact: {path}")

    digests = {
        "main_items": sha256_file(main_items),
        "main_roster": sha256_file(main_roster),
        "pilot_items_for_overlap_check": sha256_file(pilot_items),
        "pilot_roster_for_overlap_check": sha256_file(pilot_roster),
    }
    if digests["main_items"] != HASH_MAIN_ITEMS:
        raise ProductionGuardError(
            f"main items SHA256 mismatch: got {digests['main_items']} want {HASH_MAIN_ITEMS}"
        )
    if digests["main_roster"] != HASH_MAIN_ROSTER:
        raise ProductionGuardError(
            f"main roster SHA256 mismatch: got {digests['main_roster']} want {HASH_MAIN_ROSTER}"
        )
    if digests["pilot_items_for_overlap_check"] != HASH_PILOT_ITEMS:
        raise ProductionGuardError(
            f"pilot items SHA256 mismatch during overlap check: "
            f"got {digests['pilot_items_for_overlap_check']} want {HASH_PILOT_ITEMS}"
        )
    if cfg.dataset_sha256 and digests["main_items"] != cfg.dataset_sha256:
        raise ProductionGuardError("main dataset SHA256 mismatch vs locked config")

    # Family-disjoint: load both rosters (pilot only for exclusion check — never scored).
    main_rows = load_main_items(
        panel,
        expected_items=int(cfg.expected_items),
        expected_pairs=int(cfg.expected_pairs),
    )
    pilot_raw = zstandard.ZstdDecompressor().decompress(pilot_items.read_bytes())
    pilot_rows = [json.loads(line) for line in pilot_raw.decode().splitlines() if line]
    overlap = _family_ids(main_rows) & _family_ids(pilot_rows)
    if overlap:
        raise ProductionGuardError(
            f"pilot/production family overlap ({len(overlap)} families); refuse production"
        )
    digests["pilot_main_family_overlap"] = "0"
    digests["n_main_pairs"] = str(int(cfg.expected_pairs))
    digests["n_main_families"] = str(len(_family_ids(main_rows)))

    # Distractors must stay in Panel A {0,1} — refuse if any item escapes.
    bad = []
    for r in main_rows:
        d = r["item"]["cell"].get("distractors")
        if d not in (0, 1):
            bad.append((r["item"]["item_id"], d))
            if len(bad) >= 5:
                break
    if bad:
        raise ProductionGuardError(f"Panel A distractors must be in {{0,1}}; examples={bad}")

    pred_dir = cfg.predictor_dir
    if pred_dir is not None:
        pred = Path(pred_dir) / "predictors.json"
        if pred.exists():
            digests["predictors"] = sha256_file(pred)
            want = cfg.predictor_sha256 or HASH_PREDICTORS
            if digests["predictors"] != want:
                raise ProductionGuardError(
                    f"predictors SHA256 mismatch: got {digests['predictors']} want {want}"
                )
    return digests


def make_production_config(
    *,
    panel_dir: Path,
    out_dir: Path,
    predictor_dir: Path | None = None,
    budget_rupees: float = DEFAULT_BUDGET_RUPEES,
    require_real_backend: bool = True,
    resume: bool = True,
    wall_limit_seconds: float | None = None,
    collect_reserve_seconds: float = COLLECT_RESERVE_SECONDS,
    a100_rupees_per_hour: float = A100_RUPEES_PER_HOUR,
    dataset_sha256: str | None = HASH_MAIN_ITEMS,
    predictor_sha256: str | None = HASH_PREDICTORS,
) -> PilotConfig:
    """Build a production-mode PilotConfig (separate from pilot CLI defaults)."""
    budget = float(budget_rupees)
    if budget <= 0:
        raise ProductionGuardError("budget_rupees must be positive")
    if budget > PRODUCTION_CEILING_RUPEES:
        raise ProductionGuardError(
            f"budget_rupees {budget} exceeds frozen production ceiling {PRODUCTION_CEILING_RUPEES}"
        )
    session = session_budget_seconds(budget, a100_rupees_per_hour)
    inference = session - int(collect_reserve_seconds)
    if wall_limit_seconds is None:
        wall_limit_seconds = float(inference)
    return PilotConfig(
        panel_dir=Path(panel_dir),
        out_dir=Path(out_dir),
        allow_production=True,  # production entrypoint only; pilot CLI still forbids this
        pilot_max_rupees=budget,  # session budget field reused for configurable production budget
        production_ceiling_rupees=PRODUCTION_CEILING_RUPEES,
        a100_rupees_per_hour=float(a100_rupees_per_hour),
        predictor_dir=predictor_dir,
        dataset_sha256=dataset_sha256,
        predictor_sha256=predictor_sha256,
        require_real_backend=require_real_backend,
        wall_limit_seconds=float(wall_limit_seconds),
        collect_reserve_seconds=float(collect_reserve_seconds),
        resume=resume,
        mode="production",
        expected_pairs=PRODUCTION_PAIRS,
        expected_items=PRODUCTION_ITEMS,
        summary_name=SUMMARY_NAME,
        runtime_name=RUNTIME_NAME,
    )


def run_production_pipeline(cfg: PilotConfig, backend=None, *, stages=None):
    if cfg.mode != "production":
        raise ProductionGuardError("run_production_pipeline requires mode='production'")
    if not cfg.allow_production:
        raise ProductionGuardError("production config must set allow_production=True")
    return run_pilot_pipeline(cfg, backend=backend, stages=stages or ("sft_dpo", "lock_predictions", "final_score"))


def production_cli_help() -> str:
    return """P1 Panel A production (1000 main pairs; pilot excluded)

  uv run python -m rc.exp.phase1.p1_production_cli preflight \\
    --panel research/p1/outputs/datasets/panel_a \\
    --out /tmp/p1_prod/runs/p1_panel_a \\
    --budget-rupees 150

  uv run python -m rc.exp.phase1.p1_production_cli run \\
    --panel research/p1/outputs/datasets/panel_a \\
    --out /tmp/p1_prod/runs/p1_panel_a \\
    --budget-rupees 150 \\
    --stage all --require-real --device cuda

Mac launcher (do not execute generation on the Mac):

  PINNED_IMPL_COMMIT=<sha> BUDGET_RUPEES=150 \\
    ./scripts/launch_p1_production_jarvis.sh start-and-watch

Budget is configurable (default ₹150). Frozen scientific stopping rules unchanged.
Pilot CLI remains the only path for the 40-pair feasibility roster.
"""
