"""P1 Panel B production runner — harder distribution-shift arm (distractors 2–5).

Separate from Panel A. Never pooled. Frozen predictors reused without refit.
Panel A production guards remain intact (Panel A runner still refuses panel_b).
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
from rc.exp.phase1.p1_production import (
    HASH_PREDICTORS,
    PRODUCTION_ITEMS,
    PRODUCTION_PAIRS,
    load_main_items,
    session_budget_seconds,
)

# Frozen Panel B hashes (build_summary.json / on-disk verification 14 Dec 2026).
HASH_MAIN_ITEMS = "e288e6851af9d739e9fb0d6e9f04dd571d5d6557386b407c275324746cc2d909"
HASH_MAIN_ROSTER = "1c28df573cce7a9b54fdc39589fb0f7ebc0a53084e72b53ca941d478a669b60d"
HASH_PILOT_ITEMS = "55394ed6528c3ac5f8b88262f049028738f4b30928751f1a7ef9661c8b9eee77"
HASH_PILOT_ROSTER = "955c1c79cf95cd574841b74a3c852cb894e6b7eaec99757f73a40e6072ce5cef"

# Panel A main families must remain disjoint (cross-panel independence).
HASH_PANEL_A_MAIN_ITEMS = "b58d5a32d4bfe99ce5e00c25c4afdf451f72e10b09712af773c30213acbe3f24"

DEFAULT_BUDGET_RUPEES = 150.0
SUMMARY_NAME = "production_summary.json"
RUNTIME_NAME = "runtime_report.json"
PANEL_B_DISTRACTORS = {2, 3, 4, 5}
MODE = "production_b"


class PanelBGuardError(PilotGuardError):
    """Panel B dataset / budget / independence invariant failure."""


def _family_ids(rows: list[dict[str, Any]]) -> set[str]:
    return {str(r["item"]["family_id"]) for r in rows}


def assert_panel_b_dataset(cfg: PilotConfig, *, panel_a_dir: Path | None = None) -> dict[str, str]:
    """Verify frozen Panel B main hashes, distractors ∈ {2..5}, zero pilot/A overlap."""
    if cfg.mode != MODE:
        raise PanelBGuardError(f"assert_panel_b_dataset called with mode={cfg.mode!r}")
    panel = Path(cfg.panel_dir)
    if "panel_b" not in panel.as_posix().lower():
        raise PanelBGuardError("Panel B runner requires a panel_b dataset directory")
    if "panel_a" in panel.as_posix().lower():
        raise PanelBGuardError("Panel A paths are forbidden in the Panel B runner")

    main_items = panel / "main" / "items.jsonl.zst"
    main_roster = panel / "main" / "roster.csv"
    pilot_items = panel / "pilot" / "items.jsonl.zst"
    pilot_roster = panel / "pilot" / "roster.csv"
    for path in (main_items, main_roster, pilot_items, pilot_roster):
        if not path.exists():
            raise PanelBGuardError(f"missing required dataset artifact: {path}")

    digests = {
        "main_items": sha256_file(main_items),
        "main_roster": sha256_file(main_roster),
        "pilot_items_for_overlap_check": sha256_file(pilot_items),
        "pilot_roster_for_overlap_check": sha256_file(pilot_roster),
    }
    if digests["main_items"] != HASH_MAIN_ITEMS:
        raise PanelBGuardError(
            f"Panel B main items SHA256 mismatch: got {digests['main_items']} want {HASH_MAIN_ITEMS}"
        )
    if digests["main_roster"] != HASH_MAIN_ROSTER:
        raise PanelBGuardError(
            f"Panel B main roster SHA256 mismatch: got {digests['main_roster']} want {HASH_MAIN_ROSTER}"
        )
    if digests["pilot_items_for_overlap_check"] != HASH_PILOT_ITEMS:
        raise PanelBGuardError(
            f"Panel B pilot items SHA256 mismatch: "
            f"got {digests['pilot_items_for_overlap_check']} want {HASH_PILOT_ITEMS}"
        )
    if cfg.dataset_sha256 and digests["main_items"] != cfg.dataset_sha256:
        raise PanelBGuardError("main dataset SHA256 mismatch vs locked config")

    main_rows = load_main_items(
        panel,
        expected_items=int(cfg.expected_items),
        expected_pairs=int(cfg.expected_pairs),
    )
    pilot_raw = zstandard.ZstdDecompressor().decompress(pilot_items.read_bytes())
    pilot_rows = [json.loads(line) for line in pilot_raw.decode().splitlines() if line]
    overlap_pilot = _family_ids(main_rows) & _family_ids(pilot_rows)
    if overlap_pilot:
        raise PanelBGuardError(
            f"Panel B pilot/production family overlap ({len(overlap_pilot)}); refuse"
        )

    # Cross-panel independence vs Panel A main (if available beside panel_b).
    if panel_a_dir is None:
        candidate = panel.parent / "panel_a"
        panel_a_dir = candidate if candidate.exists() else None
    if panel_a_dir is not None:
        a_items = Path(panel_a_dir) / "main" / "items.jsonl.zst"
        if a_items.exists():
            a_digest = sha256_file(a_items)
            digests["panel_a_main_items"] = a_digest
            if a_digest != HASH_PANEL_A_MAIN_ITEMS:
                raise PanelBGuardError(
                    f"adjacent Panel A main hash unexpected: {a_digest} want {HASH_PANEL_A_MAIN_ITEMS}"
                )
            a_raw = zstandard.ZstdDecompressor().decompress(a_items.read_bytes())
            a_rows = [json.loads(line) for line in a_raw.decode().splitlines() if line]
            overlap_a = _family_ids(main_rows) & _family_ids(a_rows)
            if overlap_a:
                raise PanelBGuardError(
                    f"Panel B/A family overlap ({len(overlap_a)}); refuse"
                )
            digests["panel_a_family_overlap"] = "0"

    digests["pilot_main_family_overlap"] = "0"
    digests["n_main_pairs"] = str(int(cfg.expected_pairs))
    digests["n_main_families"] = str(len(_family_ids(main_rows)))

    bad = []
    for r in main_rows:
        d = r["item"]["cell"].get("distractors")
        if d not in PANEL_B_DISTRACTORS:
            bad.append((r["item"]["item_id"], d))
            if len(bad) >= 5:
                break
    if bad:
        raise PanelBGuardError(f"Panel B distractors must be in {{2,3,4,5}}; examples={bad}")

    # Oracle distinctness on DEAD
    for r in main_rows:
        if r["pair_role"] != "dead":
            continue
        if int(r["v3"]["v"]) == int(r["v3"]["baseline"]):
            raise PanelBGuardError(f"DEAD assigned==baseline for {r['pair_id']}")

    pred_dir = cfg.predictor_dir
    if pred_dir is not None:
        pred = Path(pred_dir) / "predictors.json"
        if pred.exists():
            digests["predictors"] = sha256_file(pred)
            want = cfg.predictor_sha256 or HASH_PREDICTORS
            if digests["predictors"] != want:
                raise PanelBGuardError(
                    f"predictors SHA256 mismatch: got {digests['predictors']} want {want}"
                )
    return digests


def make_panel_b_config(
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
    budget = float(budget_rupees)
    if budget <= 0:
        raise PanelBGuardError("budget_rupees must be positive")
    # Panel B arm ceiling is ₹150 (stricter than provisional ₹430 production ceiling).
    if budget > DEFAULT_BUDGET_RUPEES + 1e-9:
        raise PanelBGuardError(
            f"budget_rupees {budget} exceeds Panel B arm ceiling {DEFAULT_BUDGET_RUPEES}"
        )
    if budget > PRODUCTION_CEILING_RUPEES:
        raise PanelBGuardError(
            f"budget_rupees {budget} exceeds frozen production ceiling {PRODUCTION_CEILING_RUPEES}"
        )
    session = session_budget_seconds(budget, a100_rupees_per_hour)
    inference = session - int(collect_reserve_seconds)
    if wall_limit_seconds is None:
        wall_limit_seconds = float(inference)
    return PilotConfig(
        panel_dir=Path(panel_dir),
        out_dir=Path(out_dir),
        allow_production=True,
        pilot_max_rupees=budget,
        production_ceiling_rupees=PRODUCTION_CEILING_RUPEES,
        a100_rupees_per_hour=float(a100_rupees_per_hour),
        predictor_dir=predictor_dir,
        dataset_sha256=dataset_sha256,
        predictor_sha256=predictor_sha256,
        require_real_backend=require_real_backend,
        wall_limit_seconds=float(wall_limit_seconds),
        collect_reserve_seconds=float(collect_reserve_seconds),
        resume=resume,
        mode=MODE,
        expected_pairs=PRODUCTION_PAIRS,
        expected_items=PRODUCTION_ITEMS,
        summary_name=SUMMARY_NAME,
        runtime_name=RUNTIME_NAME,
    )


def run_panel_b_pipeline(cfg: PilotConfig, backend=None, *, stages=None):
    if cfg.mode != MODE:
        raise PanelBGuardError("run_panel_b_pipeline requires mode='production_b'")
    if not cfg.allow_production:
        raise PanelBGuardError("production_b config must set allow_production=True")
    return run_pilot_pipeline(
        cfg, backend=backend, stages=stages or ("sft_dpo", "lock_predictions", "final_score")
    )


def panel_b_cli_help() -> str:
    return """P1 Panel B production (1000 main pairs; distractors 2–5; never pooled with A)

  uv run python -m rc.exp.phase1.p1_panel_b_cli preflight \\
    --panel research/p1/outputs/datasets/panel_b \\
    --out /tmp/p1_prod_b/runs/p1_panel_b \\
    --budget-rupees 150

  uv run python -m rc.exp.phase1.p1_panel_b_cli run \\
    --panel research/p1/outputs/datasets/panel_b \\
    --out /tmp/p1_prod_b/runs/p1_panel_b \\
    --budget-rupees 150 --stage all --require-real --device cuda

Mac launcher (do not execute generation on the Mac):

  PINNED_IMPL_COMMIT=<sha> BUDGET_RUPEES=150 \\
    ./scripts/launch_p1_panel_b_jarvis.sh start-and-watch

Budget default/ceiling for this arm: ₹150 (within provisional ₹430 production ceiling).
Report Panel B separately from Panel A. Do not pool.
"""
