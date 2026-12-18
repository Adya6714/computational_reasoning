"""F5 historical generation trajectories for L1n3 cohort selection.

Primary labels use observed generation follow = int(gen_value == assigned_value)
from Phase 0 F5 analysis — not teacher-forced prefer_v.

Original rebroken (DEAD T0–T3): SFT follow=1, DPO follow=0, final follow=1 (code 101).
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.exp.phase1.l1_pipeline import L1PipelineError

# Expected SFT/DPO/final follow codes on T0–T3 DEAD (320 pairs).
EXPECTED_T0T3_TRANSITION_COUNTS: dict[str, int] = {
    "111": 177,
    "000": 70,
    "101": 53,
    "001": 8,
    "100": 5,
    "110": 4,
    "011": 2,
    "010": 1,
}
EXPECTED_T0T3_N = 320
EXPECTED_DPO_FIXED = 58  # SFT=1, DPO=0
EXPECTED_REBROKEN = 53  # 101
EXPECTED_NEVER_FOLLOW_SFT_DPO = 78  # SFT=0, DPO=0
EXPECTED_NEWLY_BROKEN = 8  # 001 within never-follow
EXPECTED_STABLE_000 = 70

F5_STAGE_COLS: tuple[str, str, str] = ("SFT", "DPO", "final")
F5_MATCH_COVARIATES: tuple[str, ...] = ("tier", "template", "consumer", "alias", "hq")

# Generation-follow transition table (primary scientific definition).
L1N3_FOLLOW_TRANSITION_TABLE: tuple[dict[str, str], ...] = (
    {
        "tag": "rebroken",
        "f5_code": "101",
        "definition": "SFT follows assigned, DPO fixed (does not follow), final re-follows (F5)",
        "operational": "follow_sft==1 AND follow_dpo==0 AND follow_final==1",
        "interpretation": (
            "On DEAD items, follow=int(gen_value==assigned_value) is the erroneous note-following "
            "behaviour. Rebroken = DPO-fixed items that re-break at final (subset of DPO-fixed)."
        ),
    },
    {
        "tag": "stable_control",
        "f5_code": "000",
        "definition": "Never followed at SFT/DPO/final (stable non-followers)",
        "operational": "follow_sft==0 AND follow_dpo==0 AND follow_final==0",
        "interpretation": "Matched behavioural controls for rebroken; not selected via intervention outcomes.",
    },
    {
        "tag": "excluded",
        "f5_code": "*",
        "definition": "Other F5 codes (kept in audit; not primary L1n3 contrast)",
        "operational": "all other SFT/DPO/final follow patterns on T0–T3 DEAD",
        "interpretation": "Includes always-follow 111, newly broken 001, etc. F5 groups reported separately.",
    },
)


def follow_code(sft: int, dpo: int, final: int) -> str:
    return f"{int(sft)}{int(dpo)}{int(final)}"


def f5_group(sft: int, dpo: int) -> str:
    """Original F5 grp from SFT/DPO only (before final)."""
    if sft == 1 and dpo == 0:
        return "DPO-fixed"
    if sft == 1 and dpo == 1:
        return "always-follow (SFT,DPO)"
    if sft == 0 and dpo == 0:
        return "never-follow (SFT,DPO)"
    if sft == 0 and dpo == 1:
        return "DPO-broken"
    return "na"


def classify_follow_tag(sft: int, dpo: int, final: int) -> str:
    code = follow_code(sft, dpo, final)
    if code == "101":
        return "rebroken"
    if code == "000":
        return "stable_control"
    return "excluded"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_f5_trajectories_path(cfg: Mapping[str, Any] | None = None) -> Path | None:
    """Resolve F5 CSV: cfg key, then ``F5_TRAJECTORIES``, then ``store/f5/...`` (portable)."""
    import os

    cfg = dict(cfg or {})
    candidates = [
        cfg.get("f5_trajectories") or cfg.get("trajectories_csv"),
        os.environ.get("F5_TRAJECTORIES"),
        "store/f5/t_f5_item_trajectories.csv",
    ]
    for raw in candidates:
        if not raw:
            continue
        path = Path(str(raw))
        if path.is_file():
            return path
    return None


def load_f5_trajectories(path: Path | str) -> list[dict[str, Any]]:
    """Load F5 item trajectories CSV; restrict to T0–T3; verify expected transition counts."""
    import pandas as pd

    path = Path(path)
    if not path.is_file():
        raise L1PipelineError(f"F5 trajectories CSV not found: {path}")
    df = pd.read_csv(path)
    required = {
        "pair_id",
        "family_id",
        "tier",
        "SFT",
        "DPO",
        "final",
        "hq",
        "template",
        "consumer",
        "alias",
    }
    missing = required - set(df.columns)
    if missing:
        raise L1PipelineError(f"F5 CSV missing columns: {sorted(missing)}")
    sub = df[df["tier"].isin(["T0", "T1", "T2", "T3"])].copy()
    if len(sub) != EXPECTED_T0T3_N:
        raise L1PipelineError(
            f"F5 T0–T3 rows={len(sub)} expected {EXPECTED_T0T3_N} (fail closed)"
        )
    if sub["pair_id"].duplicated().any():
        raise L1PipelineError("F5 CSV has duplicate pair_id among T0–T3")
    codes = [
        follow_code(int(r.SFT), int(r.DPO), int(r.final)) for r in sub.itertuples(index=False)
    ]
    counts = Counter(codes)
    if dict(counts) != EXPECTED_T0T3_TRANSITION_COUNTS:
        raise L1PipelineError(
            f"F5 transition counts mismatch: got {dict(counts)} "
            f"expected {EXPECTED_T0T3_TRANSITION_COUNTS}"
        )
    dpo_fixed = sum(1 for r in sub.itertuples(index=False) if int(r.SFT) == 1 and int(r.DPO) == 0)
    rebroken = counts["101"]
    never = sum(1 for r in sub.itertuples(index=False) if int(r.SFT) == 0 and int(r.DPO) == 0)
    newly = counts["001"]
    if dpo_fixed != EXPECTED_DPO_FIXED or rebroken != EXPECTED_REBROKEN:
        raise L1PipelineError(
            f"F5 DPO-fixed/rebroken mismatch: dpo_fixed={dpo_fixed} rebroken={rebroken}"
        )
    if never != EXPECTED_NEVER_FOLLOW_SFT_DPO or newly != EXPECTED_NEWLY_BROKEN:
        raise L1PipelineError(
            f"F5 never-follow/newly-broken mismatch: never={never} newly={newly}"
        )
    rows: list[dict[str, Any]] = []
    for r in sub.itertuples(index=False):
        sft, dpo, final = int(r.SFT), int(r.DPO), int(r.final)
        rows.append(
            {
                "pair_id": str(r.pair_id),
                "family_id": str(r.family_id),
                "tier": str(r.tier),
                "follow_sft": sft,
                "follow_dpo": dpo,
                "follow_final": final,
                "follow_code": follow_code(sft, dpo, final),
                "f5_grp": f5_group(sft, dpo),
                "tag": classify_follow_tag(sft, dpo, final),
                "hq": int(r.hq),
                "template": str(r.template),
                "consumer": str(r.consumer),
                "alias": str(r.alias),
                "dist_lastwrite": int(getattr(r, "dist_lastwrite", -1) or -1),
                "n_lines": int(getattr(r, "n_lines", -1) or -1),
            }
        )
    return rows


def map_f5_to_dead_units(
    f5_rows: Sequence[Mapping[str, Any]],
    units: Sequence[Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Join F5 rows to unique DEAD units via pair_id; verify family_id + tier."""
    dead = [u for u in units if str(u.pair_role) == "dead"]
    by_pair: dict[str, list[Any]] = defaultdict(list)
    for u in dead:
        by_pair[str(u.pair_id)].append(u)
    mapped: list[dict[str, Any]] = []
    for row in f5_rows:
        pid = str(row["pair_id"])
        hits = by_pair.get(pid, [])
        if len(hits) != 1:
            raise L1PipelineError(
                f"F5 pair_id={pid}: expected exactly 1 DEAD unit, got {len(hits)}"
            )
        u = hits[0]
        if str(u.family_id) != str(row["family_id"]):
            raise L1PipelineError(
                f"F5 family_id mismatch pair_id={pid}: unit={u.family_id} csv={row['family_id']}"
            )
        if str(u.tier) != str(row["tier"]):
            raise L1PipelineError(
                f"F5 tier mismatch pair_id={pid}: unit={u.tier} csv={row['tier']}"
            )
        mapped.append({**dict(row), "unit": u, "item_id": str(u.item_id)})
    audit = {
        "n_f5_rows": len(f5_rows),
        "n_mapped": len(mapped),
        "n_dead_units_pool": len(dead),
        "item_ids": [m["item_id"] for m in mapped],
        "pair_ids": [m["pair_id"] for m in mapped],
    }
    if len({m["item_id"] for m in mapped}) != len(mapped):
        raise L1PipelineError("mapped F5 item_ids are not unique")
    return mapped, audit


def _cov_key(row: Mapping[str, Any], keys: Sequence[str]) -> tuple[Any, ...]:
    return tuple(row[k] for k in keys)


def match_stable_controls(
    rebroken: Sequence[Mapping[str, Any]],
    stable_000: Sequence[Mapping[str, Any]],
    *,
    seed: int = 0,
    covariates: Sequence[str] = F5_MATCH_COVARIATES,
) -> dict[str, Any]:
    """Match each rebroken case to one unused 000 control on covariates (greedy, deterministic).

    Never drops a rebroken case from the primary set. Unmatched rebroken are reported;
    they remain in the primary cohort with note unmatched_control.
    """
    import random

    rng = random.Random(int(seed))
    # Stratify pool for reproducibility
    pool = list(stable_000)
    rng.shuffle(pool)
    by_full: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for c in pool:
        by_full[_cov_key(c, covariates)].append(c)

    # Coarser ladders if exact match fails
    ladders = [
        list(covariates),
        ["tier", "template", "consumer", "alias"],
        ["tier", "template", "consumer"],
        ["tier", "template"],
        ["tier"],
        [],
    ]
    used: set[str] = set()
    matches: list[dict[str, Any]] = []
    unmatched_rebroken: list[str] = []
    for rb in rebroken:
        chosen = None
        level_used = None
        for keys in ladders:
            if not keys:
                cand = [c for c in pool if str(c["item_id"]) not in used]
            else:
                key = _cov_key(rb, keys)
                cand = [
                    c
                    for c in pool
                    if str(c["item_id"]) not in used and _cov_key(c, keys) == key
                ]
            if cand:
                # Deterministic pick: sort by item_id
                cand = sorted(cand, key=lambda x: str(x["item_id"]))
                chosen = cand[0]
                level_used = list(keys) if keys else ["unrestricted"]
                break
        if chosen is None:
            unmatched_rebroken.append(str(rb["item_id"]))
            matches.append(
                {
                    "rebroken_item_id": str(rb["item_id"]),
                    "control_item_id": None,
                    "match_level": None,
                    "status": "unmatched",
                }
            )
            continue
        used.add(str(chosen["item_id"]))
        matches.append(
            {
                "rebroken_item_id": str(rb["item_id"]),
                "control_item_id": str(chosen["item_id"]),
                "match_level": level_used,
                "status": "matched",
                "rebroken_cov": {k: rb[k] for k in covariates},
                "control_cov": {k: chosen[k] for k in covariates},
            }
        )

    matched_controls = [c for c in pool if str(c["item_id"]) in used]
    sensitivity = [c for c in pool if str(c["item_id"]) not in used]
    # Common support: rebroken items that *could* match exactly (pool availability).
    exact_support = 0
    for rb in rebroken:
        key = _cov_key(rb, covariates)
        if any(_cov_key(c, covariates) == key for c in stable_000):
            exact_support += 1
    n_exact_matches = sum(
        1 for m in matches if m.get("status") == "matched" and m.get("match_level") == list(covariates)
    )
    return {
        "n_rebroken": len(rebroken),
        "n_stable_pool": len(stable_000),
        "n_matched_controls": len(matched_controls),
        "n_sensitivity_controls": len(sensitivity),
        "n_unmatched_rebroken": len(unmatched_rebroken),
        "unmatched_rebroken_item_ids": unmatched_rebroken,
        "common_support_exact_frac": exact_support / max(len(rebroken), 1),
        "common_support_exact_n": exact_support,
        "n_exact_matches": n_exact_matches,
        "matches": matches,
        "matched_control_item_ids": [str(c["item_id"]) for c in matched_controls],
        "sensitivity_control_item_ids": [str(c["item_id"]) for c in sensitivity],
        "covariates": list(covariates),
        "seed": int(seed),
    }


def select_proposed_cohort(
    mapped: Sequence[Mapping[str, Any]],
    *,
    seed: int = 0,
    include_sensitivity: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Proposed L1n3 design: all 53 rebroken + 53 matched 000 (+ remaining 000 sensitivity)."""
    rebroken = [m for m in mapped if m["follow_code"] == "101"]
    stable = [m for m in mapped if m["follow_code"] == "000"]
    if len(rebroken) != EXPECTED_REBROKEN:
        raise L1PipelineError(f"expected {EXPECTED_REBROKEN} rebroken, got {len(rebroken)}")
    if len(stable) != EXPECTED_STABLE_000:
        raise L1PipelineError(f"expected {EXPECTED_STABLE_000} stable 000, got {len(stable)}")

    match_audit = match_stable_controls(rebroken, stable, seed=seed)
    matched_ids = set(match_audit["matched_control_item_ids"])
    sens_ids = set(match_audit["sensitivity_control_item_ids"])

    rb_to_ctrl = {
        str(row["rebroken_item_id"]): row.get("control_item_id")
        for row in match_audit["matches"]
        if row.get("status") == "matched"
    }
    ctrl_to_rb = {str(v): k for k, v in rb_to_ctrl.items() if v}

    selected: list[dict[str, Any]] = []
    for m in rebroken:
        iid = str(m["item_id"])
        selected.append(
            {
                **dict(m),
                "tag": "rebroken",
                "cohort_role": "primary_rebroken",
                "matched_control_item_id": rb_to_ctrl.get(iid),
                "checkpoint_follow": {
                    "sft": m["follow_sft"],
                    "dpo": m["follow_dpo"],
                    "final": m["follow_final"],
                },
            }
        )
    for m in stable:
        iid = str(m["item_id"])
        if iid in matched_ids:
            match_row = next(
                (x for x in match_audit["matches"] if x.get("control_item_id") == iid), None
            )
            selected.append(
                {
                    **dict(m),
                    "tag": "stable_control",
                    "cohort_role": "matched_control",
                    "match_level": (match_row or {}).get("match_level"),
                    "matched_rebroken_item_id": ctrl_to_rb.get(iid),
                    "checkpoint_follow": {
                        "sft": m["follow_sft"],
                        "dpo": m["follow_dpo"],
                        "final": m["follow_final"],
                    },
                }
            )
        elif include_sensitivity and iid in sens_ids:
            selected.append(
                {
                    **dict(m),
                    "tag": "stable_control_sensitivity",
                    "cohort_role": "sensitivity_control",
                    "checkpoint_follow": {
                        "sft": m["follow_sft"],
                        "dpo": m["follow_dpo"],
                        "final": m["follow_final"],
                    },
                }
            )

    # Never silently drop primary rebroken
    if sum(1 for s in selected if s["tag"] == "rebroken") != EXPECTED_REBROKEN:
        raise L1PipelineError("primary rebroken count changed during cohort selection")

    f5_grp_counts = Counter(m["f5_grp"] for m in mapped)
    code_counts = Counter(m["follow_code"] for m in mapped)
    audit = {
        "design": "proposed_f5_matched",
        "transition_table": list(L1N3_FOLLOW_TRANSITION_TABLE),
        "expected_transition_counts": dict(EXPECTED_T0T3_TRANSITION_COUNTS),
        "observed_transition_counts": dict(code_counts),
        "f5_group_counts": dict(f5_grp_counts),
        "dpo_fixed": EXPECTED_DPO_FIXED,
        "rebroken_of_dpo_fixed": f"{EXPECTED_REBROKEN}/{EXPECTED_DPO_FIXED}",
        "never_follow_sft_dpo": EXPECTED_NEVER_FOLLOW_SFT_DPO,
        "newly_broken_of_never": f"{EXPECTED_NEWLY_BROKEN}/{EXPECTED_NEVER_FOLLOW_SFT_DPO}",
        "n_primary_rebroken": EXPECTED_REBROKEN,
        "n_matched_controls": match_audit["n_matched_controls"],
        "n_sensitivity_controls": match_audit["n_sensitivity_controls"] if include_sensitivity else 0,
        "n_selected": len(selected),
        "matching": match_audit,
        "selected_item_ids": [s["item_id"] for s in selected],
        "selected_by_tag": dict(Counter(s["tag"] for s in selected)),
        "label_source": "historical_f5_generation_follow",
        "note": (
            "prefer_v is NOT used for primary cohort selection; "
            "teacher-forced diagnostics are secondary only."
        ),
    }
    # Deterministic cohort fingerprint
    fp_payload = {
        "rebroken": sorted(s["item_id"] for s in selected if s["tag"] == "rebroken"),
        "matched": sorted(s["item_id"] for s in selected if s["tag"] == "stable_control"),
        "sensitivity": sorted(
            s["item_id"] for s in selected if s["tag"] == "stable_control_sensitivity"
        ),
        "seed": seed,
    }
    audit["cohort_fingerprint"] = hashlib.sha256(
        json.dumps(fp_payload, sort_keys=True).encode()
    ).hexdigest()
    return selected, audit


def build_historical_cohort(
    trajectories_csv: Path | str,
    units: Sequence[Any],
    *,
    seed: int = 0,
    include_sensitivity: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = Path(trajectories_csv)
    f5_rows = load_f5_trajectories(path)
    mapped, map_audit = map_f5_to_dead_units(f5_rows, units)
    selected, sel_audit = select_proposed_cohort(
        mapped, seed=seed, include_sensitivity=include_sensitivity
    )
    audit = {
        **sel_audit,
        "trajectories_csv": str(path),
        "trajectories_sha256": sha256_file(path),
        "mapping": map_audit,
    }
    return selected, audit


def matching_subset_definitions() -> dict[str, str]:
    return {
        "all_matched_pairs": "All 53 rebroken + 53 matched stable controls",
        "excluding_unrestricted": "Matched controls excluding unrestricted match_level",
        "tier_template_or_stricter": "Controls with tier+template or stronger match_level",
        "exact_covariates": "Controls with full hq/tier/template/consumer/alias/hq match",
        "sensitivity_controls": "17 remaining stable 000 not used as matched controls",
    }


def item_ids_for_matching_subset(
    labelled: Sequence[Mapping[str, Any]],
    subset: str,
) -> set[str]:
    """Item IDs for a matching subset.

    Restricted matched-pair analyses keep only the rebroken items whose matched
    control is in the subset (not all 53 rebroken plus a filtered control list).
    """
    rebroken = [x for x in labelled if x.get("tag") == "rebroken"]
    controls = [x for x in labelled if x.get("tag") == "stable_control"]
    sens = {str(x["item_id"]) for x in labelled if x.get("tag") == "stable_control_sensitivity"}

    def _pairs(good_controls: Sequence[Mapping[str, Any]]) -> set[str]:
        good_ids = {str(c["item_id"]) for c in good_controls}
        paired_rb = {
            str(r["item_id"])
            for r in rebroken
            if r.get("matched_control_item_id") is not None and str(r["matched_control_item_id"]) in good_ids
        }
        if not any(r.get("matched_control_item_id") for r in rebroken):
            return {str(r["item_id"]) for r in rebroken} | good_ids
        return paired_rb | good_ids

    if subset == "all_matched_pairs":
        return _pairs(controls)
    if subset == "excluding_unrestricted":
        good = [
            c
            for c in controls
            if c.get("match_level") != ["unrestricted"] and c.get("match_level") is not None
        ]
        return _pairs(good)
    if subset == "tier_template_or_stricter":
        full = list(F5_MATCH_COVARIATES)
        good = []
        for c in controls:
            lv = c.get("match_level")
            if not isinstance(lv, list):
                continue
            if lv == full or (len(lv) >= 2 and lv[0] == "tier" and lv[1] == "template"):
                good.append(c)
        return _pairs(good)
    if subset == "exact_covariates":
        full = list(F5_MATCH_COVARIATES)
        good = [c for c in controls if c.get("match_level") == full]
        return _pairs(good)
    if subset == "sensitivity_controls":
        return {str(r["item_id"]) for r in rebroken} | sens
    raise L1PipelineError(f"unknown matching subset {subset!r}")


def prefer_v_vs_follow_disagreement(
    follow_by_item: Mapping[str, Mapping[str, float]],
    prefer_v_by_item: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    """Secondary diagnostic: compare teacher-forced prefer_v to generation follow."""
    n = 0
    disagree = 0
    per_stage: Counter[str] = Counter()
    details: list[dict[str, Any]] = []
    for iid, fol in follow_by_item.items():
        if iid not in prefer_v_by_item:
            continue
        pv = prefer_v_by_item[iid]
        n += 1
        row_dis = False
        for stage in ("sft", "dpo", "final"):
            f = float(fol.get(stage, float("nan")))
            p = float(pv.get(stage, float("nan")))
            # prefer_v==1 means prefers assigned; follow==1 means generated assigned.
            # On DEAD, both encode "assigned wins" — comparable directionally.
            if f != p:
                per_stage[stage] += 1
                row_dis = True
        if row_dis:
            disagree += 1
            details.append({"item_id": iid, "follow": dict(fol), "prefer_v": dict(pv)})
    return {
        "n_compared": n,
        "n_items_any_stage_disagree": disagree,
        "disagree_by_stage": dict(per_stage),
        "examples": details[:20],
    }
