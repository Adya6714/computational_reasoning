"""Panel B prospective + exploratory CPU analysis (never pooled with Panel A).

Implements ``research/p1/PANEL_B_SPEC.md`` on the verified Panel B production archive.
Reuses frozen predictors without refit. Does not modify Panel A outputs or prereg.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rc.analysis.p1 import adversarial as adv
from rc.analysis.p1 import confirmatory as conf
from rc.analysis.p1.bootstrap import PRED_SEED, paired_brier_diff_ci, risk_difference_ci
from rc.analysis.p1.classify import classify_generation
from rc.analysis.p1.logistic import brier
from rc.analysis.p1.paths import AnalysisPaths, default_paths
from rc.common.hashing import sha256_file
from rc.exp.phase1.p1_panel_b import (
    HASH_MAIN_ITEMS,
    HASH_MAIN_ROSTER,
    HASH_PANEL_A_MAIN_ITEMS,
    HASH_PILOT_ITEMS,
    HASH_PILOT_ROSTER,
    HASH_PREDICTORS,
    PANEL_B_DISTRACTORS,
)
from rc.exp.phase1.p1_production import (
    HASH_MAIN_ITEMS as HASH_PANEL_A_ITEMS_PROD,
)
from rc.exp.phase1.p1_production import (
    PRODUCTION_ITEMS,
    PRODUCTION_PAIRS,
)

ARCHIVE_SHA256_EXPECTED = "3f7cfe82e2b0fa381fadc1cd7ea5ed582ebf63828cc2f5516e83241e50555388"
PREDICTOR_FINGERPRINT = conf.PREDICTOR_FINGERPRINT
PRODUCTION_COMMIT_HINT = "531a0bb"
BOOTSTRAP_N = conf.BOOTSTRAP_N
EXPECTED_ELIGIBLE_N = 262


def integrity_audit_panel_b(
    *,
    archive_path: Path,
    extract_dir: Path,
    panel_dir: Path,
    panel_a_dir: Path,
    predictor_dir: Path,
    paths: AnalysisPaths,
    labels: pd.DataFrame,
    cohort: pd.DataFrame,
    cohort_discrepancies: dict[str, Any],
) -> dict[str, Any]:
    """Panel B integrity: fingerprints, revisions, lock, margins, family disjointness."""
    extract_dir = Path(extract_dir)
    panel_dir = Path(panel_dir)
    panel_a_dir = Path(panel_a_dir)
    predictor_dir = Path(predictor_dir)

    arch = conf.verify_archive(archive_path, ARCHIVE_SHA256_EXPECTED)
    checksums = conf.verify_internal_checksums(extract_dir)

    fingerprints = {
        "main_items": sha256_file(panel_dir / "main" / "items.jsonl.zst"),
        "main_roster": sha256_file(panel_dir / "main" / "roster.csv"),
        "pilot_items": sha256_file(panel_dir / "pilot" / "items.jsonl.zst"),
        "pilot_roster": sha256_file(panel_dir / "pilot" / "roster.csv"),
        "predictors_json": sha256_file(predictor_dir / "predictors.json"),
        "panel_a_main_items": sha256_file(panel_a_dir / "main" / "items.jsonl.zst")
        if (panel_a_dir / "main" / "items.jsonl.zst").exists()
        else None,
    }
    fingerprint_ok = {
        "main_items": fingerprints["main_items"] == HASH_MAIN_ITEMS,
        "main_roster": fingerprints["main_roster"] == HASH_MAIN_ROSTER,
        "pilot_items": fingerprints["pilot_items"] == HASH_PILOT_ITEMS,
        "pilot_roster": fingerprints["pilot_roster"] == HASH_PILOT_ROSTER,
        "predictors_json": fingerprints["predictors_json"] == HASH_PREDICTORS,
        "panel_a_main_items_known": fingerprints["panel_a_main_items"]
        in {HASH_PANEL_A_MAIN_ITEMS, HASH_PANEL_A_ITEMS_PROD, None},
    }

    sft = conf._load_jsonl(extract_dir / "stage_sft_dpo" / "SFT.jsonl")
    dpo = conf._load_jsonl(extract_dir / "stage_sft_dpo" / "DPO.jsonl")
    fin = conf._load_jsonl(extract_dir / "stage_final" / "final.jsonl")
    margins = pd.read_csv(extract_dir / "dpo_margins.csv")
    locked = conf.load_locked_predictions(extract_dir)

    def _cov(rows: list[dict[str, Any]]) -> dict[str, Any]:
        ids = [r["item_id"] for r in rows]
        return dict(
            n=len(rows),
            n_unique_item_id=len(set(ids)),
            duplicate_item_ids=len(ids) - len(set(ids)),
            n_live=sum(r["pair_role"] == "live" for r in rows),
            n_dead=sum(r["pair_role"] == "dead" for r in rows),
            invalid=sum(r["label"] == "invalid" for r in rows),
            missing_gen=sum(r.get("gen_value") is None for r in rows),
            n_tokens_set=sorted({r["n_tokens"] for r in rows}),
        )

    main_rows = conf.load_panel_items(panel_dir, "main")
    pilot_rows = conf.load_panel_items(panel_dir, "pilot")
    main_fams = {r["item"]["family_id"] for r in main_rows}
    pilot_fams = {r["item"]["family_id"] for r in pilot_rows}
    panel_a_fams: set[str] = set()
    if (panel_a_dir / "main" / "items.jsonl.zst").exists():
        panel_a_fams = {r["item"]["family_id"] for r in conf.load_panel_items(panel_a_dir, "main")}

    hist_fams: set[str] = set()
    for name in ("generated.csv", "history.csv", "forecast.csv", "correct_at_DPO.csv"):
        p = paths.analysis_dir / name
        if p.exists():
            df = pd.read_csv(p)
            if "family_id" in df.columns:
                hist_fams |= set(df["family_id"].astype(str))

    distractors_obs = {int(r["item"]["cell"]["distractors"]) for r in main_rows}
    distractor_ok = distractors_obs <= PANEL_B_DISTRACTORS and distractors_obs

    alignment_issues = []
    for stage_name, rows in (("SFT", sft), ("DPO", dpo), ("final", fin)):
        for r in rows:
            if r["pair_role"] != "dead":
                continue
            g, a, b = r["gen_value"], r["assigned"], r["baseline"]
            lab = r["label"]
            reclass = classify_generation(g, a, b).value
            if reclass != lab:
                alignment_issues.append(
                    {"stage": stage_name, "pair_id": r["pair_id"], "stored": lab, "reclass": reclass}
                )

    lock_meta = json.loads((extract_dir / "stage_lock_predictions" / "stage_meta.json").read_text())
    pred_payload = json.loads((predictor_dir / "predictors.json").read_text())
    lock_sha = sha256_file(extract_dir / "stage_lock_predictions" / "locked_predictions.csv")
    lock_done = (extract_dir / "STATE" / "lock.done").read_text().strip()
    final_start = (extract_dir / "STATE" / "final").read_text().strip()
    final_done = (extract_dir / "STATE" / "final.done").read_text().strip()
    build = json.loads((panel_dir / "build_summary.json").read_text())
    expected_families = build["parts"]["main"]["families"]
    preflight = json.loads((extract_dir / "preflight_report.json").read_text())
    sft_meta = json.loads((extract_dir / "stage_sft_dpo" / "stage_meta.json").read_text())
    prod_summary = json.loads((extract_dir / "production_summary.json").read_text())
    lock_cols = list(pd.read_csv(extract_dir / "stage_lock_predictions" / "locked_predictions.csv").columns)
    final_leak_cols = [c for c in lock_cols if "final" in c.lower() or c in {"y", "outcome"}]

    pred_nonfinite = {
        col: int((~np.isfinite(locked[col])).sum())
        for col in ["p_rate", "p_prior", "p_margin", "p_features", "p_plus"]
        if col in locked.columns
    }

    audit = {
        "panel": "B",
        "pooled_with_panel_a": False,
        "production_commit_hint": PRODUCTION_COMMIT_HINT,
        "archive_label": "p1_panel_b_531a0bb",
        "archive": arch,
        "internal_checksums": {
            "scientific_artifacts_ok": checksums["scientific_artifacts_ok"],
            "all_checksums_ok": checksums["all_checksums_ok"],
            "mismatches": checksums["mismatches"],
            "note": checksums["note"],
        },
        "dataset_fingerprints": fingerprints,
        "fingerprint_checks": fingerprint_ok,
        "distractors": {
            "observed": sorted(distractors_obs),
            "allowed": sorted(PANEL_B_DISTRACTORS),
            "ok": bool(distractor_ok),
        },
        "coverage": {
            "expected_pairs": PRODUCTION_PAIRS,
            "expected_programs": PRODUCTION_ITEMS,
            "SFT": _cov(sft),
            "DPO": _cov(dpo),
            "final": _cov(fin),
            "dpo_margins_n": int(len(margins)),
            "dpo_margins_unique_pairs": int(margins["pair_id"].nunique()),
            "complete_sft_dpo_final": all(len(x) == PRODUCTION_ITEMS for x in (sft, dpo, fin))
            and len(margins) == PRODUCTION_PAIRS,
        },
        "families": {
            "main_n": len(main_fams),
            "expected_main_n": expected_families,
            "match_expected": len(main_fams) == expected_families,
            "pilot_overlap": len(main_fams & pilot_fams),
            "panel_a_main_overlap": len(main_fams & panel_a_fams),
            "historical_family_overlap_local_csvs": len(main_fams & hist_fams),
        },
        "predictors": {
            "sha256": fingerprints["predictors_json"],
            "expected_sha256": HASH_PREDICTORS,
            "fingerprint": pred_payload.get("fingerprint_sha256"),
            "expected_fingerprint": PREDICTOR_FINGERPRINT,
            "fingerprint_match": pred_payload.get("fingerprint_sha256") == PREDICTOR_FINGERPRINT,
            "lock_predictors_sha256": lock_meta.get("predictors_sha256"),
            "lock_fingerprint": lock_meta.get("predictors_fingerprint"),
            "refit": False,
        },
        "prediction_lock": {
            "n_locked": lock_meta.get("n_locked"),
            "n_dpo_correct_dead": lock_meta.get("n_dpo_correct_dead"),
            "expected_eligible_approx": EXPECTED_ELIGIBLE_N,
            "locked_predictions_sha256": lock_sha,
            "matches_meta": lock_sha == lock_meta.get("locked_predictions_sha256"),
            "lock_done_timestamp": lock_done,
            "final_start_timestamp": final_start,
            "final_done_timestamp": final_done,
            "lock_before_or_at_final_start": lock_done <= final_start,
            "final_columns_in_lock": final_leak_cols,
            "nonfinite_predictions": pred_nonfinite,
            "duplicate_lock_pair_ids": int(locked["pair_id"].duplicated().sum()),
        },
        "eligible_cohort_reconstruction": cohort_discrepancies,
        "alignment": {
            "n_issues": len(alignment_issues),
            "examples": alignment_issues[:20],
            "label_reclass_mismatches": int(
                (
                    (labels["SFT"] != labels["stored_label_SFT"])
                    | (labels["DPO"] != labels["stored_label_DPO"])
                    | (labels["final"] != labels["stored_label_final"])
                ).sum()
            ),
        },
        "generation_config": {
            "revisions": sft_meta.get("revisions"),
            "n_tokens_observed": sorted({r["n_tokens"] for r in sft + dpo + fin}),
            "max_new_tokens_expected": 8,
            "mode": prod_summary.get("mode"),
            "preflight_status": preflight.get("ok", preflight.get("status")),
        },
        "cohort_summary": {
            "n_eligible": int(len(cohort)),
            "n_families": int(cohort["family_id"].nunique()),
            "outcome_rate": float(cohort["y"].mean()) if len(cohort) else None,
            "sft_follow_rate": float(cohort["SFT"].mean()) if len(cohort) else None,
            "distractor_counts": {int(k): int(v) for k, v in cohort["distractors"].value_counts().items()},
        },
        "pass": bool(
            arch["match"]
            and checksums["scientific_artifacts_ok"]
            and fingerprint_ok["main_items"]
            and fingerprint_ok["main_roster"]
            and fingerprint_ok["predictors_json"]
            and fingerprint_ok["pilot_items"]
            and cohort_discrepancies.get("id_sets_equal")
            and len(alignment_issues) == 0
            and not final_leak_cols
            and lock_done <= final_start
            and len(main_fams & pilot_fams) == 0
            and len(main_fams & panel_a_fams) == 0
            and distractor_ok
            and prod_summary.get("mode") == "production_b"
        ),
    }
    return audit


def distractor_sensitivity(cohort: pd.DataFrame, *, n_boot: int = BOOTSTRAP_N) -> pd.DataFrame:
    """Prospective secondary / exploratory: M3−M4 and relapse RD by distractor count."""
    rows = []
    for d, g in cohort.groupby("distractors"):
        if len(g) < 8:
            rows.append(dict(distractors=int(d), n=len(g), note="sparse"))
            continue
        y = g["y"].to_numpy(float)
        se3 = (g["p_features"].to_numpy(float) - y) ** 2
        se4 = (g["p_plus"].to_numpy(float) - y) ** 2
        ci = paired_brier_diff_ci(se3, se4, g["family_id"], n_boot=n_boot, seed=PRED_SEED)
        b3, b4 = brier(y, g["p_features"].to_numpy(float)), brier(y, g["p_plus"].to_numpy(float))
        rd = None
        if g["SFT"].nunique() == 2:
            rd = risk_difference_ci(
                g.assign(sft_assigned=g["SFT"], final_assigned=g["y"]),
                outcome="final_assigned",
                exposure="sft_assigned",
                n_boot=min(n_boot, 5000),
                seed=141214,
            )
        rows.append(
            dict(
                distractors=int(d),
                n=len(g),
                n_families=int(g["family_id"].nunique()),
                outcome_rate=float(g["y"].mean()),
                m3_brier=b3,
                m4_brier=b4,
                m3_minus_m4=ci["diff"],
                m3_m4_lo=ci["lo"],
                m3_m4_hi=ci["hi"],
                ci_excludes_zero=bool(ci["lo"] is not None and (ci["lo"] > 0 or ci["hi"] < 0)),
                risk_difference=None if rd is None else rd["risk_difference"],
                rd_lo=None if rd is None else rd["lo"],
                rd_hi=None if rd is None else rd["hi"],
                note=None,
            )
        )
    return pd.DataFrame(rows)


def three_cohort_comparison(
    panel_b_behav: dict[str, Any],
    panel_b_primary: dict[str, Any],
    panel_a_dir: Path,
) -> dict[str, Any]:
    """Side-by-side historical / Panel A / Panel B (no pooling of rows)."""
    panel_a_dir = Path(panel_a_dir)
    a_primary = json.loads((panel_a_dir / "primary_results.json").read_text())
    a_behav = a_primary["behavioural"]["production"]
    a_p = a_primary["primary"]
    b_prod = panel_b_behav["production"]
    hist = dict(
        followers=dict(k=31, n=34, rate=31 / 34),
        nonfollowers=dict(k=6, n=64, rate=6 / 64),
        risk_difference=0.818,
        rd_lo=0.692,
        rd_hi=0.925,
        n_eligible=98,
    )
    attenuation = {
        "rd_historical": hist["risk_difference"],
        "rd_panel_a": a_behav["risk_difference"],
        "rd_panel_b": b_prod["risk_difference"],
        "rd_attenuation_a_vs_hist": hist["risk_difference"] - a_behav["risk_difference"],
        "rd_attenuation_b_vs_a": a_behav["risk_difference"] - b_prod["risk_difference"],
        "rd_attenuation_b_vs_hist": hist["risk_difference"] - b_prod["risk_difference"],
        "m3_m4_panel_a": a_p["absolute_improvement"],
        "m3_m4_panel_b": panel_b_primary["absolute_improvement"],
        "m3_m4_attenuation_b_vs_a": a_p["absolute_improvement"] - panel_b_primary["absolute_improvement"],
        "caveat": (
            "Do not attribute Panel A vs B differences solely to distractor count; "
            "templates, tiers, margins, and other distribution shifts may co-vary."
        ),
    }
    table = [
        dict(
            cohort="historical",
            n_eligible=98,
            follower_rate=hist["followers"]["rate"],
            nonfollower_rate=hist["nonfollowers"]["rate"],
            risk_difference=hist["risk_difference"],
            rd_lo=hist["rd_lo"],
            rd_hi=hist["rd_hi"],
            m3_brier=None,
            m4_brier=None,
            m3_minus_m4=None,
            m3_m4_lo=None,
            m3_m4_hi=None,
            verdict=None,
        ),
        dict(
            cohort="panel_a",
            n_eligible=a_p["n_eligible"],
            follower_rate=a_behav["followers"]["rate"],
            nonfollower_rate=a_behav["nonfollowers"]["rate"],
            risk_difference=a_behav["risk_difference"],
            rd_lo=a_behav["rd_lo"],
            rd_hi=a_behav["rd_hi"],
            m3_brier=a_p["m3_brier"],
            m4_brier=a_p["m4_brier"],
            m3_minus_m4=a_p["absolute_improvement"],
            m3_m4_lo=a_p["ci95_lo"],
            m3_m4_hi=a_p["ci95_hi"],
            verdict=a_p["preregistered_hypothesis_verdict"],
        ),
        dict(
            cohort="panel_b",
            n_eligible=panel_b_primary["n_eligible"],
            follower_rate=b_prod["followers"]["rate"],
            nonfollower_rate=b_prod["nonfollowers"]["rate"],
            risk_difference=b_prod["risk_difference"],
            rd_lo=b_prod["rd_lo"],
            rd_hi=b_prod["rd_hi"],
            m3_brier=panel_b_primary["m3_brier"],
            m4_brier=panel_b_primary["m4_brier"],
            m3_minus_m4=panel_b_primary["absolute_improvement"],
            m3_m4_lo=panel_b_primary["ci95_lo"],
            m3_m4_hi=panel_b_primary["ci95_hi"],
            verdict=panel_b_primary["preregistered_hypothesis_verdict"],
        ),
    ]
    return dict(table=table, attenuation=attenuation)


def claim_assessment(
    primary: dict[str, Any],
    behav: dict[str, Any],
    pairwise: pd.DataFrame,
    three: dict[str, Any],
    distractors: pd.DataFrame,
    live: dict[str, Any],
) -> dict[str, Any]:
    """Map claims to supported / weakened / contradicted / unresolved."""
    support = primary.get("ci_excludes_zero") == 1 and primary.get("absolute_improvement", 0) > 0
    m1m4 = pairwise[pairwise["contrast"] == "Brier(M1)-Brier(M4)"]
    m1_beats_m4 = bool(len(m1m4) and m1m4.iloc[0]["hi"] < 0)
    claims = [
        dict(
            claim="On Panel B DPO-correct DEAD, M4 improves Brier over M3 (paired, family CI)",
            status="supported" if support else ("null_unresolved" if primary.get("ci_excludes_zero") == 0 else "contradicted"),
            evidence=f"M3−M4={primary['absolute_improvement']:.4f} CI=[{primary['ci95_lo']:.4f},{primary['ci95_hi']:.4f}]",
            register="prospective",
        ),
        dict(
            claim="SFT-history followers relapse to assigned more than nonfollowers (Panel B)",
            status="supported" if behav["production"]["rd_lo"] > 0 else "unresolved",
            evidence=(
                f"RD={behav['production']['risk_difference']:.3f} "
                f"[{behav['production']['rd_lo']:.3f},{behav['production']['rd_hi']:.3f}]"
            ),
            register="prospective_behavioural",
        ),
        dict(
            claim="Panel B effect size matches Panel A M3−M4 magnitude",
            status="weakened" if three["attenuation"]["m3_m4_attenuation_b_vs_a"] != 0 else "supported",
            evidence=(
                f"A={three['attenuation']['m3_m4_panel_a']:.4f} "
                f"B={three['attenuation']['m3_m4_panel_b']:.4f} "
                f"Δ={three['attenuation']['m3_m4_attenuation_b_vs_a']:.4f}"
            ),
            register="exploratory_comparison",
        ),
        dict(
            claim="M4 dominates M1 (history alone) on Panel B",
            status="contradicted" if m1_beats_m4 else ("supported" if len(m1m4) and m1m4.iloc[0]["lo"] > 0 else "unresolved"),
            evidence=str(m1m4.iloc[0].to_dict()) if len(m1m4) else "missing",
            register="exploratory",
        ),
        dict(
            claim="Relapse association is driven solely by distractor count",
            status="unresolved",
            evidence=three["attenuation"]["caveat"],
            register="exploratory",
        ),
        dict(
            claim="LIVE competence collapses on harder Panel B",
            status="contradicted" if live["live_final"]["assigned"] >= 0.98 else "weakened",
            evidence=f"LIVE final assigned={live['live_final']['assigned']:.3f}",
            register="exploratory",
        ),
        dict(
            claim="M3−M4 support is uniform across distractor counts 2–5",
            status=(
                "supported"
                if distractors["ci_excludes_zero"].fillna(False).all()
                else "weakened"
            ),
            evidence="see distractor_sensitivity.csv",
            register="exploratory",
        ),
    ]
    return dict(claims=claims)


def write_panel_b_figures(
    out_dir: Path,
    cohort: pd.DataFrame,
    metrics: pd.DataFrame,
    three: dict[str, Any],
    distractors: pd.DataFrame,
    pairwise: pd.DataFrame,
    behav: dict[str, Any],
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    # 1. Three-cohort relapse
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    cohorts = ["historical", "panel_a", "panel_b"]
    labels_c = ["Historical", "Panel A", "Panel B"]
    foll = []
    nonf = []
    for c in cohorts:
        row = next(r for r in three["table"] if r["cohort"] == c)
        foll.append(row["follower_rate"])
        nonf.append(row["nonfollower_rate"])
    x = np.arange(len(cohorts))
    w = 0.35
    ax.bar(x - w / 2, foll, w, label="SFT followers", color="#E45756")
    ax.bar(x + w / 2, nonf, w, label="SFT nonfollowers", color="#54A24B")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_c)
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(final = assigned | DPO-correct)")
    ax.set_title("Three-cohort assigned-value relapse")
    ax.legend(frameon=False)
    fig.tight_layout()
    p = fig_dir / "01_three_cohort_relapse.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(str(p))

    # 2. Predictor Brier Panel B vs historical OOF
    fig, ax = plt.subplots(figsize=(7, 4.2))
    models = list(metrics["model"])
    xx = np.arange(len(models))
    w = 0.35
    ax.bar(xx - w / 2, metrics["historical_retrospective_brier"], w, label="Historical OOF", color="#4C78A8")
    ax.bar(xx + w / 2, metrics["brier"], w, label="Panel B locked", color="#F58518")
    ax.errorbar(
        xx + w / 2,
        metrics["brier"],
        yerr=[metrics["brier"] - metrics["brier_lo"], metrics["brier_hi"] - metrics["brier"]],
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    ax.set_xticks(xx)
    ax.set_xticklabels(models)
    ax.set_ylabel("Brier score")
    ax.set_title("Frozen predictors: historical OOF vs Panel B")
    ax.legend(frameon=False)
    fig.tight_layout()
    p = fig_dir / "02_predictor_brier.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(str(p))

    # 3. Distractor sensitivity
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ddf = distractors.dropna(subset=["m3_minus_m4"]).sort_values("distractors")
    axes[0].errorbar(
        ddf["distractors"],
        ddf["m3_minus_m4"],
        yerr=[ddf["m3_minus_m4"] - ddf["m3_m4_lo"], ddf["m3_m4_hi"] - ddf["m3_minus_m4"]],
        fmt="o-",
        color="#4C78A8",
        capsize=3,
    )
    axes[0].axhline(0, color="grey", lw=1)
    axes[0].set_xlabel("Distractors")
    axes[0].set_ylabel("Brier(M3)−Brier(M4)")
    axes[0].set_title("Distractor sensitivity (primary estimand)")
    ddf2 = distractors.dropna(subset=["risk_difference"]).sort_values("distractors")
    if len(ddf2):
        axes[1].errorbar(
            ddf2["distractors"],
            ddf2["risk_difference"],
            yerr=[ddf2["risk_difference"] - ddf2["rd_lo"], ddf2["rd_hi"] - ddf2["risk_difference"]],
            fmt="s-",
            color="#F58518",
            capsize=3,
        )
    axes[1].axhline(0, color="grey", lw=1)
    axes[1].set_xlabel("Distractors")
    axes[1].set_ylabel("Relapse risk difference")
    axes[1].set_title("Distractor sensitivity (behavioural RD)")
    fig.tight_layout()
    p = fig_dir / "03_distractor_sensitivity.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(str(p))

    # 4. Confidence vs relapse
    fig, ax = plt.subplots(figsize=(7, 4.2))
    tmp = cohort.copy()
    tmp["margin_q"] = pd.qcut(tmp["margin"], q=4, duplicates="drop")
    xs, y1, y0 = [], [], []
    for key, g in tmp.groupby("margin_q", observed=True):
        xs.append(str(key))
        y1.append(g.loc[g["SFT"] == 1, "y"].mean() if (g["SFT"] == 1).any() else float("nan"))
        y0.append(g.loc[g["SFT"] == 0, "y"].mean() if (g["SFT"] == 0).any() else float("nan"))
    xx = np.arange(len(xs))
    ax.plot(xx, y1, "o-", label="SFT followers", color="#E45756")
    ax.plot(xx, y0, "s-", label="SFT nonfollowers", color="#54A24B")
    ax.set_xticks(xx)
    ax.set_xticklabels(xs, rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(final assigned)")
    ax.set_title("Confidence (DPO margin quartile) vs relapse")
    ax.legend(frameon=False)
    fig.tight_layout()
    p = fig_dir / "04_confidence_vs_relapse.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(str(p))

    # 5. Calibration M3/M4
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), sharey=True)
    y = cohort["y"].to_numpy(float)
    for ax, mid, col in zip(axes, ("M3", "M4"), ("p_features", "p_plus"), strict=True):
        curve = conf.reliability_curve(y, cohort[col].to_numpy(float))
        xs = [c["mean_p"] for c in curve if c["n"]]
        ys = [c["mean_y"] for c in curve if c["n"]]
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
        if xs:
            ax.plot(xs, ys, "o-", color="#F58518")
        ax.set_title(mid)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted")
    axes[0].set_ylabel("Observed")
    fig.suptitle("Panel B calibration (eligible cohort)", y=1.02)
    fig.tight_layout()
    p = fig_dir / "05_calibration.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p))

    # 6. Family-clustered effect estimates (M3−M4 + RD + pairwise)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    pb = next(r for r in three["table"] if r["cohort"] == "panel_b")
    y = cohort["y"].to_numpy(float)
    se3 = (cohort["p_features"].to_numpy(float) - y) ** 2
    se4 = (cohort["p_plus"].to_numpy(float) - y) ** 2
    ci_primary = paired_brier_diff_ci(se3, se4, cohort["family_id"], n_boot=2000, seed=PRED_SEED)
    names = ["M3−M4", "Relapse RD"]
    diffs = [ci_primary["diff"], pb["risk_difference"]]
    los = [ci_primary["lo"], pb["rd_lo"]]
    his = [ci_primary["hi"], pb["rd_hi"]]
    for _, r in pairwise.iterrows():
        names.append(r["contrast"].replace("Brier(", "").replace(")", ""))
        diffs.append(r["diff"])
        los.append(r["lo"])
        his.append(r["hi"])
    yy = np.arange(len(names))
    ax.errorbar(
        diffs,
        yy,
        xerr=[np.array(diffs) - np.array(los), np.array(his) - np.array(diffs)],
        fmt="o",
        color="#4C78A8",
        capsize=3,
    )
    ax.axvline(0, color="grey", lw=1)
    ax.set_yticks(yy)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Estimate (family-clustered)")
    ax.set_title("Family-clustered effect estimates (Panel B)")
    fig.tight_layout()
    p = fig_dir / "06_family_clustered_effects.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(str(p))

    # 7. Three-cohort M3−M4 (A vs B only)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for i, cname, color in ((0, "panel_a", "#4C78A8"), (1, "panel_b", "#F58518")):
        row = next(r for r in three["table"] if r["cohort"] == cname)
        ax.errorbar(
            [i],
            [row["m3_minus_m4"]],
            yerr=[[row["m3_minus_m4"] - row["m3_m4_lo"]], [row["m3_m4_hi"] - row["m3_minus_m4"]]],
            fmt="o",
            color=color,
            capsize=4,
            label=cname,
        )
    ax.axhline(0, color="grey", lw=1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Panel A", "Panel B"])
    ax.set_ylabel("Brier(M3)−Brier(M4)")
    ax.set_title("Primary estimand across panels (not pooled)")
    fig.tight_layout()
    p = fig_dir / "07_panel_m3_m4_comparison.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(str(p))

    return paths


def write_reports(
    out_dir: Path,
    *,
    audit: dict[str, Any],
    primary: dict[str, Any],
    behav: dict[str, Any],
    metrics: pd.DataFrame,
    live: dict[str, Any],
    three: dict[str, Any],
    claims: dict[str, Any],
    pairwise: pd.DataFrame,
) -> None:
    out_dir = Path(out_dir)
    pb = behav["production"]
    exec_md = f"""# Panel B confirmatory analysis — executive summary

Archive `p1_panel_b_531a0bb` · SHA `{ARCHIVE_SHA256_EXPECTED[:12]}…` · mode `production_b`

## Primary prospective verdict

**{primary['preregistered_hypothesis_verdict']}**

| Quantity | Value |
|---|---:|
| Eligible DPO-correct DEAD | {primary['n_eligible']} |
| Independent families | {primary['n_families']} |
| M3 Brier | {primary['m3_brier']:.6f} |
| M4 Brier | {primary['m4_brier']:.6f} |
| Absolute improvement M3−M4 | {primary['absolute_improvement']:.6f} |
| Relative improvement | {100*primary['relative_improvement']:.1f}% |
| 95% family-clustered CI | [{primary['ci95_lo']:.6f}, {primary['ci95_hi']:.6f}] |
| Bootstrap / seed | {primary['bootstrap_replicates']} / `{primary['bootstrap_seed']}` |

## Behavioural relapse

| Group | Rate |
|---|---:|
| SFT followers | {pb['followers']['k']}/{pb['followers']['n']} = {pb['followers']['rate']:.1%} |
| SFT nonfollowers | {pb['nonfollowers']['k']}/{pb['nonfollowers']['n']} = {pb['nonfollowers']['rate']:.1%} |
| Risk difference | {pb['risk_difference']:.3f} [{pb['rd_lo']:.3f}, {pb['rd_hi']:.3f}] |
| Risk ratio | {pb['risk_ratio']:.3f} |
| Odds ratio | {pb['odds_ratio']:.2f} |

## Integrity

Audit pass: **{audit['pass']}**. Archive match: {audit['archive']['match']}.
Scientific checksums OK: {audit['internal_checksums']['scientific_artifacts_ok']}.
Panel A family overlap: {audit['families']['panel_a_main_overlap']}.
"""
    (out_dir / "executive_summary.md").write_text(exec_md)

    sci = f"""# Panel B scientific report

## Prospective primary (PANEL_B_SPEC.md)

Estimand: paired Brier(M3)−Brier(M4) on DPO-correct DEAD, family-clustered bootstrap
seed `{primary['bootstrap_seed']}`, n={primary['bootstrap_replicates']}.

Verdict: **{primary['preregistered_hypothesis_verdict']}**

Outcome prevalence (final=assigned): {primary['outcome_prevalence']:.4f}.

## Predictor Brier (Panel B locked; no refit)

| Model | Brier | AUROC | Log loss |
|---|---:|---:|---:|
"""
    for _, r in metrics.iterrows():
        sci += f"| {r['model']} | {r['brier']:.4f} | {r['auroc']:.4f} | {r['log_loss']:.4f} |\n"

    sci += """
## Three-cohort comparison (not pooled)

| Cohort | n | Follower relapse | Nonfollower | RD | M3−M4 |
|---|---:|---:|---:|---:|---:|
"""
    for r in three["table"]:
        m34 = "—" if r["m3_minus_m4"] is None else f"{r['m3_minus_m4']:.4f}"
        sci += (
            f"| {r['cohort']} | {r['n_eligible']} | {r['follower_rate']:.3f} | "
            f"{r['nonfollower_rate']:.3f} | {r['risk_difference']:.3f} | {m34} |\n"
        )
    att = three["attenuation"]
    sci += f"""
Attenuation notes: RD B−A = {att['rd_attenuation_b_vs_a']:.3f}; M3−M4 A−B = {att['m3_m4_attenuation_b_vs_a']:.4f}.
{att['caveat']}

## LIVE preservation

LIVE final assigned rate = {live['live_final']['assigned']:.4f} (n={live['live_final']['n']}).

## Claim status

| Claim | Status | Register |
|---|---|---|
"""
    for c in claims["claims"]:
        sci += f"| {c['claim'][:80]}… | {c['status']} | {c['register']} |\n"
    (out_dir / "scientific_report.md").write_text(sci)

    adv_md = f"""# Panel B adversarial / exploratory assessment

**Prospective primary verdict is separate and must not be re-litigated from these analyses.**

Primary: **{primary['preregistered_hypothesis_verdict']}**

## Pairwise Brier (exploratory)

| Contrast | Diff | 95% CI | Interpretation |
|---|---:|---|---|
"""
    for _, r in pairwise.iterrows():
        adv_md += f"| {r['contrast']} | {r['diff']:.4f} | [{r['lo']:.4f}, {r['hi']:.4f}] | {r['interpretation']} |\n"
    adv_md += """
## Separation of registers

- **Prospective:** M3−M4 Brier difference; behavioural follower vs nonfollower relapse on Panel B alone.
- **Exploratory:** M1 vs M4, difficulty matching, distractor strata, template/tier, calibration,
  three-cohort attenuation, exact-error recurrence, LIVE preservation.

Do not pool Panel A and Panel B rows. Distribution differences beyond distractor count may exist.
"""
    (out_dir / "adversarial_review.md").write_text(adv_md)


def run_panel_b_analysis(
    *,
    archive_path: Path,
    extract_dir: Path,
    panel_dir: Path | None = None,
    panel_a_dir: Path | None = None,
    predictor_dir: Path | None = None,
    panel_a_confirmatory_dir: Path | None = None,
    out_dir: Path | None = None,
    paths: AnalysisPaths | None = None,
    n_boot: int = BOOTSTRAP_N,
) -> dict[str, Any]:
    paths = paths or default_paths()
    panel_dir = Path(panel_dir or (paths.output_dir / "datasets" / "panel_b"))
    panel_a_dir = Path(panel_a_dir or (paths.output_dir / "datasets" / "panel_a"))
    predictor_dir = Path(predictor_dir or (paths.output_dir / "predictors"))
    panel_a_conf = Path(panel_a_confirmatory_dir or (paths.output_dir / "confirmatory_analysis"))
    out_dir = Path(out_dir or (paths.output_dir / "panel_b_analysis"))
    out_dir.mkdir(parents=True, exist_ok=True)
    extract_dir = Path(extract_dir)
    archive_path = Path(archive_path)

    labels = conf.reconstruct_labels(extract_dir)
    cohort, discrepancies = conf.build_eligible_cohort(labels, extract_dir, panel_dir)
    audit = integrity_audit_panel_b(
        archive_path=archive_path,
        extract_dir=extract_dir,
        panel_dir=panel_dir,
        panel_a_dir=panel_a_dir,
        predictor_dir=predictor_dir,
        paths=paths,
        labels=labels,
        cohort=cohort,
        cohort_discrepancies=discrepancies,
    )

    primary = conf.primary_analysis(cohort, n_boot=n_boot)
    # Tag as Panel B prospective (same estimand language as Panel A prereg / Panel B spec)
    primary["panel"] = "B"
    primary["spec"] = "research/p1/PANEL_B_SPEC.md"
    behav = conf.behavioural_replication(cohort, n_boot=n_boot)
    metrics = conf.evaluate_all_predictors(cohort, n_boot=n_boot)
    transitions = conf.transition_analysis(labels)
    hist_trans = conf.historical_transitions(paths)
    transitions_out = pd.concat(
        [transitions.assign(source="panel_b_1000"), hist_trans],
        ignore_index=True,
    )
    robust = conf.robustness_analysis(cohort, n_boot=n_boot)
    live_conf = conf.live_performance(extract_dir)
    boot_summary, boot_sample = conf.family_bootstrap_table(cohort, n_boot=n_boot)
    distractors = distractor_sensitivity(cohort, n_boot=n_boot)

    # Exploratory / adversarial suite (labelled; does not alter primary)
    pairwise = adv.pairwise_brier_comparisons(cohort, n_boot=n_boot)
    difficulty = adv.difficulty_controlled_relapse(cohort)
    high_conf = adv.high_confidence_relapse(cohort)
    tmpl = adv.template_tier_robustness(cohort)
    exact = adv.exact_error_recurrence(cohort)
    live_adv = adv.live_dead_transitions(extract_dir)
    calib = adv.calibration_audit(cohort, n_boot_cal=min(1000, n_boot))
    alts = adv.alternative_explanations(cohort, live_adv, exact)

    three = three_cohort_comparison(behav, primary, panel_a_conf)
    claims = claim_assessment(primary, behav, pairwise, three, distractors, live_adv)

    # Persist core tables
    (out_dir / "integrity_audit.json").write_text(json.dumps(conf._json_safe(audit), indent=2) + "\n")
    primary_payload = dict(
        primary=primary,
        behavioural=behav,
        live=live_conf,
        three_cohort=three,
        claims=claims,
        predictor_highlights={
            r["model"]: dict(brier=r["brier"], auroc=r["auroc"], log_loss=r["log_loss"])
            for _, r in metrics.iterrows()
        },
    )
    (out_dir / "primary_results.json").write_text(json.dumps(conf._json_safe(primary_payload), indent=2) + "\n")
    metrics.to_csv(out_dir / "predictor_metrics.csv", index=False)
    pd.DataFrame(three["table"]).to_csv(out_dir / "three_cohort_comparison.csv", index=False)
    distractors.to_csv(out_dir / "distractor_sensitivity.csv", index=False)
    transitions_out.to_csv(out_dir / "transition_table.csv", index=False)
    robust.to_csv(out_dir / "robustness_results.csv", index=False)
    boot_summary.to_csv(out_dir / "family_bootstrap_results.csv", index=False)
    boot_sample.to_csv(out_dir / "family_bootstrap_sample_replicates.csv", index=False)
    cohort.to_csv(out_dir / "eligible_cohort.csv", index=False)
    labels.to_csv(out_dir / "dead_labels_1000.csv", index=False)
    pairwise.to_csv(out_dir / "pairwise_brier.csv", index=False)
    pd.DataFrame(difficulty["strata"]).to_csv(out_dir / "difficulty_strata.csv", index=False)
    tmpl.to_csv(out_dir / "template_tier_robustness.csv", index=False)
    calib.to_csv(out_dir / "calibration_metrics.csv", index=False)

    # Replication comparison rows (historical + Panel B production)
    rep_rows = [
        dict(cohort="historical", group="sft_followers", k=31, n=34, rate=31 / 34, risk_difference=0.818, rd_lo=0.692, rd_hi=0.925),
        dict(cohort="historical", group="sft_nonfollowers", k=6, n=64, rate=6 / 64, risk_difference=0.818, rd_lo=0.692, rd_hi=0.925),
        dict(
            cohort="panel_b",
            group="sft_followers",
            k=behav["production"]["followers"]["k"],
            n=behav["production"]["followers"]["n"],
            rate=behav["production"]["followers"]["rate"],
            risk_difference=behav["production"]["risk_difference"],
            rd_lo=behav["production"]["rd_lo"],
            rd_hi=behav["production"]["rd_hi"],
            risk_ratio=behav["production"]["risk_ratio"],
            odds_ratio=behav["production"]["odds_ratio"],
        ),
        dict(
            cohort="panel_b",
            group="sft_nonfollowers",
            k=behav["production"]["nonfollowers"]["k"],
            n=behav["production"]["nonfollowers"]["n"],
            rate=behav["production"]["nonfollowers"]["rate"],
            risk_difference=behav["production"]["risk_difference"],
            rd_lo=behav["production"]["rd_lo"],
            rd_hi=behav["production"]["rd_hi"],
            risk_ratio=behav["production"]["risk_ratio"],
            odds_ratio=behav["production"]["odds_ratio"],
        ),
    ]
    pd.DataFrame(rep_rows).to_csv(out_dir / "replication_comparison.csv", index=False)

    adv_payload = dict(
        register="exploratory_post_confirmatory",
        primary_reference=dict(
            estimand="Brier(M3)-Brier(M4)",
            verdict=primary["preregistered_hypothesis_verdict"],
            n_eligible=primary["n_eligible"],
            note="Do not reinterpret primary from these analyses.",
        ),
        pairwise_brier=pairwise.to_dict(orient="records"),
        difficulty_controlled=difficulty,
        high_confidence=high_conf,
        exact_error=exact,
        live_dead=live_adv,
        alternative_explanations=alts,
        claims=claims,
    )
    (out_dir / "adversarial_results.json").write_text(json.dumps(conf._json_safe(adv_payload), indent=2) + "\n")

    fig_paths = write_panel_b_figures(out_dir, cohort, metrics, three, distractors, pairwise, behav)
    # Also reuse confirmatory figure suite into subdirectory for parity
    conf_fig_dir = out_dir / "figures" / "confirmatory_style"
    conf_fig_dir.mkdir(parents=True, exist_ok=True)
    # write_figures writes under out_dir/figures — call with a temp mirror by patching
    # Skip duplicate; panel-b specific figures above are the publication set.

    write_reports(
        out_dir,
        audit=audit,
        primary=primary,
        behav=behav,
        metrics=metrics,
        live=live_adv,
        three=three,
        claims=claims,
        pairwise=pairwise,
    )

    limitations = [
        "Panel B is a prospective arm separate from frozen Panel A preregistration.",
        "Eligible cohort conditions on DPO-correct DEAD generations (selection).",
        "Frozen predictors were not refit; encoding assumes in-support templates/tiers.",
        "Three-cohort comparisons are descriptive; A vs B differences are not identified as distractor-only effects.",
        "Some distractor strata are small (e.g. distractors=5); stratum CIs are wide.",
        "M1 vs M4 and difficulty-matched analyses are exploratory.",
        "Invalid/missing rates are low but non-zero risk of formatting edge cases remains.",
    ]
    (out_dir / "limitations.json").write_text(json.dumps(limitations, indent=2) + "\n")

    return dict(
        out_dir=str(out_dir),
        audit_pass=audit["pass"],
        primary=primary,
        behavioural=behav,
        three_cohort=three,
        claims=claims,
        figures=fig_paths,
        n_eligible=len(cohort),
        limitations=limitations,
    )
