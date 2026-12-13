"""D5 fetch-head discovery pool — separate from L1/L1n3 intervention evaluation.

Uses historical DPO generation-follow (F5 ``DPO`` column), not ``unit.gen_value``
and not the intervention cohort (which has DPO follow=0 for all selected items).

Discovery default: T0–T3 DEAD items whose ``family_id`` is disjoint from the
intervention evaluation families (168 items → 161 DPO-followed / 7 ignored in production).
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from rc.exp.phase1.l1_pipeline import L1PipelineError

RankingMethod = Literal["behavioural_contrast", "exploratory_mass_only"]


def load_dpo_follow_by_pair_id(trajectories_csv: Path | str) -> dict[str, int]:
    """Historical DPO follow = int(gen==assigned) keyed by pair_id (T0–T3)."""
    import pandas as pd

    df = pd.read_csv(Path(trajectories_csv))
    sub = df[df["tier"].isin(["T0", "T1", "T2", "T3"])].copy()
    out: dict[str, int] = {}
    for r in sub.itertuples(index=False):
        out[str(r.pair_id)] = int(r.DPO)
    return out


def build_discovery_pool(
    units: Sequence[Any],
    *,
    trajectories_csv: Path | str,
    evaluation_family_ids: set[str],
    evaluation_item_ids: set[str] | None = None,
    tiers: tuple[str, ...] = ("T0", "T1", "T2", "T3"),
) -> tuple[list[Any], dict[str, Any]]:
    """Family-disjoint DEAD discovery units with verified DPO follow labels."""
    dpo_follow = load_dpo_follow_by_pair_id(trajectories_csv)
    eval_fam = {str(x) for x in evaluation_family_ids}
    eval_items = {str(x) for x in (evaluation_item_ids or set())}
    keep_tiers = set(tiers)

    pool: list[Any] = []
    missing_label: list[str] = []
    overlap_items: list[str] = []
    overlap_families: set[str] = set()

    for u in units:
        if str(u.pair_role) != "dead":
            continue
        if str(u.tier) not in keep_tiers:
            continue
        iid = str(u.item_id)
        fam = str(u.family_id)
        if fam in eval_fam:
            overlap_families.add(fam)
            continue
        if eval_items and iid in eval_items:
            overlap_items.append(iid)
            continue
        pid = str(u.pair_id)
        if pid not in dpo_follow:
            missing_label.append(iid)
            continue
        pool.append(u)

    if missing_label:
        raise L1PipelineError(
            f"discovery pool: {len(missing_label)} items missing DPO follow in F5 CSV "
            f"(fail closed). e.g. {missing_label[0]}"
        )
    if overlap_items:
        raise L1PipelineError(
            f"discovery/evaluation item overlap after family exclusion: {overlap_items[:5]}"
        )

    follows = Counter(dpo_follow[str(u.pair_id)] for u in pool)
    fams: set[str] = {str(u.family_id) for u in pool}
    pool_item_ids = [str(u.item_id) for u in pool]
    audit = {
        "n_discovery_items": len(pool),
        "n_discovery_families": len(fams),
        "dpo_follow_counts": {str(k): v for k, v in sorted(follows.items())},
        "n_dpo_followed": int(follows.get(1, 0)),
        "n_dpo_ignored": int(follows.get(0, 0)),
        "evaluation_families_excluded": len(eval_fam),
        "overlap_families_removed": len(overlap_families),
        "overlap_items": overlap_items,
        "label_source": "f5_trajectories_DPO_column",
        "trajectories_csv": str(trajectories_csv),
        "tiers": list(tiers),
        "pool_item_ids": pool_item_ids,
        "pool_pair_ids": [str(u.pair_id) for u in pool],
        "pool_family_ids": sorted(fams),
    }
    audit["pool_fingerprint"] = hashlib.sha256(
        json.dumps(
            {
                "items": sorted(pool_item_ids),
                "families": sorted(fams),
                "follows": audit["dpo_follow_counts"],
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return pool, audit


def follow_label_for_unit(
    unit: Any,
    dpo_follow_by_pair: Mapping[str, int],
    *,
    context: str,
) -> bool:
    """DPO-era followed = historical generation follow (not gen_value, not LIVE default)."""
    pid = str(unit.pair_id)
    if pid not in dpo_follow_by_pair:
        raise L1PipelineError(f"{context}: missing DPO follow label for pair_id={pid}")
    return bool(int(dpo_follow_by_pair[pid]) == 1)


def rank_fetch_heads_conditional(
    item_masses: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 6,
    bootstrap_n: int = 200,
    bootstrap_seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rank heads by mean(mass|followed) - mean(mass|ignored); fail closed if either group empty.

    Each input row: layer, head, attn_mass, followed (bool).
    """
    import random

    by_head: dict[tuple[int, int], dict[str, list[float]]] = defaultdict(
        lambda: {"followed": [], "ignored": []}
    )
    for row in item_masses:
        key = (int(row["layer"]), int(row["head"]))
        mass = float(row["attn_mass"])
        if bool(row["followed"]):
            by_head[key]["followed"].append(mass)
        else:
            by_head[key]["ignored"].append(mass)

    n_followed_items = len({r.get("item_id") for r in item_masses if r.get("followed")})
    n_ignored_items = len({r.get("item_id") for r in item_masses if not r.get("followed")})

    # Item-level check (at least one mass row per item should exist)
    if n_followed_items == 0 or n_ignored_items == 0:
        raise L1PipelineError(
            f"D5 behavioural contrast: empty group followed={n_followed_items} "
            f"ignored={n_ignored_items} — refusing signed-average zero-fill ranking"
        )

    ranked: list[dict[str, Any]] = []
    per_head_stats: list[dict[str, Any]] = []
    for (layer, head), bags in sorted(by_head.items()):
        f = bags["followed"]
        ig = bags["ignored"]
        if not f or not ig:
            continue
        mean_f = sum(f) / len(f)
        mean_i = sum(ig) / len(ig)
        delta = mean_f - mean_i
        ranked.append(
            {
                "layer": layer,
                "head": head,
                "delta": float(delta),
                "mean_followed": float(mean_f),
                "mean_ignored": float(mean_i),
                "n_followed": len(f),
                "n_ignored": len(ig),
                "abs_delta": abs(float(delta)),
            }
        )
        per_head_stats.append(ranked[-1])

    if not ranked:
        raise L1PipelineError(
            "D5 behavioural contrast: no heads with both followed and ignored masses"
        )

    ranked.sort(key=lambda r: (-float(r["abs_delta"]), -abs(float(r["delta"]))))
    tops = ranked[:top_k]

    # Bootstrap head-rank stability: resample items, recompute top-1 head label
    rng = random.Random(int(bootstrap_seed))
    items_by_id: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in item_masses:
        items_by_id[str(row["item_id"])].append(row)
    item_ids = sorted(items_by_id)
    top1_hits: Counter[str] = Counter()
    if len(item_ids) >= 2 and bootstrap_n > 0:
        for _ in range(bootstrap_n):
            sample = [rng.choice(item_ids) for _ in range(len(item_ids))]
            sub_rows: list[Mapping[str, Any]] = []
            for iid in sample:
                sub_rows.extend(items_by_id[iid])
            try:
                sub_ranked, _ = rank_fetch_heads_conditional(sub_rows, top_k=1, bootstrap_n=0)
                if sub_ranked:
                    h = sub_ranked[0]
                    top1_hits[f"L{h['layer']}H{h['head']}"] += 1
            except L1PipelineError:
                pass

    audit = {
        "ranking_method": "behavioural_contrast",
        "definition": "mean(attn_mass | DPO_followed) - mean(attn_mass | DPO_ignored)",
        "n_followed_items": n_followed_items,
        "n_ignored_items": n_ignored_items,
        "n_heads_scored": len(ranked),
        "per_head": per_head_stats,
        "bootstrap_n": bootstrap_n,
        "bootstrap_top1_stability": dict(top1_hits),
        "imbalance_note": (
            "Severe class imbalance limits stability of ignored-stratum means; "
            "report bootstrap fractions and do not treat as high-powered discovery."
        ),
    }
    from rc.exp.phase1 import common as c

    for h in tops:
        h["label"] = c.head_label(int(h["layer"]), int(h["head"]))
    audit["ranking_fingerprint"] = hashlib.sha256(
        json.dumps(
            [{"layer": h["layer"], "head": h["head"], "delta": h["delta"]} for h in tops],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return tops, audit


def rank_fetch_heads_exploratory_mass(
    item_masses: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 6,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Exploratory: mean attention mass only (no behavioural contrast). Not confirmatory."""
    acc: dict[tuple[int, int], list[float]] = defaultdict(list)
    for row in item_masses:
        acc[(int(row["layer"]), int(row["head"]))].append(float(row["attn_mass"]))
    ranked = []
    for (layer, head), vals in acc.items():
        ranked.append(
            {
                "layer": layer,
                "head": head,
                "mean_mass": sum(vals) / len(vals),
                "n": len(vals),
            }
        )
    ranked.sort(key=lambda r: -float(r["mean_mass"]))
    tops = ranked[:top_k]
    from rc.exp.phase1 import common as c

    for h in tops:
        lbl = c.head_label(int(h["layer"]), int(h["head"]))
        h["label"] = lbl  # type: ignore[assignment]
        h["delta"] = float(h["mean_mass"])  # legacy key for parsers
    audit = {
        "ranking_method": "exploratory_mass_only",
        "definition": "mean(attn_mass) over discovery pool — NOT a followed-vs-ignored contrast",
        "n_items": len({str(r["item_id"]) for r in item_masses}),
    }
    return tops, audit


def discovery_strategy_report(pool_audit: Mapping[str, Any]) -> dict[str, Any]:
    """Document defensible discovery given imbalance; no invented thresholds."""
    nf = int(pool_audit.get("n_dpo_followed") or 0)
    ni = int(pool_audit.get("n_dpo_ignored") or 0)
    adequate_contrast = nf > 0 and ni > 0
    strategy = {
        "confirmatory": adequate_contrast,
        "recommended_primary_ranking": (
            "behavioural_contrast" if adequate_contrast else "exploratory_mass_only"
        ),
        "n_followed": nf,
        "n_ignored": ni,
        "imbalance_ratio_followed_to_ignored": (nf / ni) if ni else None,
        "limitations": [
            "Ignored stratum has very few items; conditional means are high-variance.",
            "Intervention cohort cannot be used for D5 discovery (all selected have DPO follow=0).",
            "Family exclusion prevents leakage but does not balance behavioural classes.",
            "Independent Qwen follow-up C D5 (exec_status_repr) is a separate model/dataset.",
        ],
        "existing_project_discovery_sets": [
            "exec_status_repr.fetch_vs_veto (Qwen3-4B, D5_LAYERS 19–25, short+v3 dead pool)",
            "L1 full-stage readout (320 pairs) — not family-disjoint from arbitrary eval subset",
        ],
        "production_default": (
            "Family-disjoint T0–T3 DEAD pool with F5 DPO follow labels; "
            "behavioural_contrast ranking when both classes non-empty."
        ),
    }
    return strategy