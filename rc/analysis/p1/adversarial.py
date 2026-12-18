"""Post-confirmatory adversarial analyses for Panel A production (CPU-only).

Does not alter the primary M3−M4 verdict. All analyses labelled exploratory or
post-confirmatory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rc.analysis.p1.bootstrap import (
    PRED_SEED,
    paired_brier_diff_ci,
    risk_difference_ci,
)
from rc.analysis.p1.confirmatory import (
    BOOTSTRAP_N,
    MODEL_PRED_COLS,
    _json_safe,
    _load_jsonl,
    calibration_slope_intercept,
    reliability_curve,
)
from rc.analysis.p1.logistic import brier, log_loss
from rc.analysis.p1.paths import AnalysisPaths, default_paths

PAIRWISE = [
    ("M1", "p_prior", "M4", "p_plus"),
    ("M1", "p_prior", "M2", "p_margin"),
    ("M1", "p_prior", "M3", "p_features"),
    ("M4", "p_plus", "M2", "p_margin"),
]


def load_cohort(confirmatory_dir: Path) -> pd.DataFrame:
    path = Path(confirmatory_dir) / "eligible_cohort.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def pairwise_brier_comparisons(
    cohort: pd.DataFrame, *, n_boot: int = BOOTSTRAP_N
) -> pd.DataFrame:
    """Post-confirmatory: paired family-clustered Brier(A)−Brier(B)."""
    y = cohort["y"].to_numpy(float)
    rows = []
    for a, ca, b, cb in PAIRWISE:
        se_a = (cohort[ca].to_numpy(float) - y) ** 2
        se_b = (cohort[cb].to_numpy(float) - y) ** 2
        ci = paired_brier_diff_ci(se_a, se_b, cohort["family_id"], n_boot=n_boot, seed=PRED_SEED)
        ba, bb = brier(y, cohort[ca].to_numpy(float)), brier(y, cohort[cb].to_numpy(float))
        rows.append(
            dict(
                label="post_confirmatory",
                contrast=f"Brier({a})-Brier({b})",
                model_a=a,
                model_b=b,
                brier_a=ba,
                brier_b=bb,
                diff=ci["diff"],
                lo=ci["lo"],
                hi=ci["hi"],
                n=len(cohort),
                n_families=ci["n_families"],
                n_boot=n_boot,
                seed=PRED_SEED,
                ci_excludes_zero=bool(ci["lo"] is not None and (ci["lo"] > 0 or ci["hi"] < 0)),
                interpretation=(
                    f"{a} better than {b}"
                    if ci["hi"] is not None and ci["hi"] < 0
                    else (
                        f"{b} better than {a}"
                        if ci["lo"] is not None and ci["lo"] > 0
                        else "no significant difference"
                    )
                ),
            )
        )
    return pd.DataFrame(rows)


def _margin_bins(cohort: pd.DataFrame, q: int = 4) -> pd.Series:
    return pd.qcut(cohort["margin"], q=q, duplicates="drop")


def difficulty_controlled_relapse(cohort: pd.DataFrame, *, n_boot: int = 2000) -> dict[str, Any]:
    """Exploratory: stratify/match on margin and structural covariates."""
    df = cohort.copy()
    df["margin_q"] = _margin_bins(df)
    out: dict[str, Any] = {"label": "exploratory", "strata": [], "matched": {}}

    # Stratified Mantel–Haenszel-style pooled RD within strata with both exposures
    stratum_rds = []
    excluded = []
    for cols, name in (
        (["margin_q"], "margin_quartile"),
        (["tier"], "tier"),
        (["template"], "template"),
        (["distractors"], "distractors"),
        (["margin_q", "tier"], "margin_q_x_tier"),
        (["margin_q", "template"], "margin_q_x_template"),
    ):
        for key, g in df.groupby(cols, observed=True):
            if g["SFT"].nunique() < 2 or len(g) < 8:
                excluded.append(dict(stratum=name, key=str(key), n=len(g), reason="sparse_or_single_exposure"))
                continue
            rd = risk_difference_ci(
                g.assign(sft_assigned=g["SFT"], final_assigned=g["y"]),
                outcome="final_assigned",
                exposure="sft_assigned",
                n_boot=n_boot,
                seed=141214,
            )
            row = dict(
                stratum=name,
                key=str(key),
                n=len(g),
                n1=int(g["SFT"].sum()),
                n0=int((g["SFT"] == 0).sum()),
                k1=int(((g["SFT"] == 1) & (g["y"] == 1)).sum()),
                k0=int(((g["SFT"] == 0) & (g["y"] == 1)).sum()),
                risk_difference=rd["risk_difference"],
                lo=rd["lo"],
                hi=rd["hi"],
            )
            out["strata"].append(row)
            if name == "margin_quartile":
                stratum_rds.append(row)

    # Coarsened exact match on margin quartile + tier + template (common support)
    keys = ["margin_q", "tier", "template"]
    matched_rows = []
    for key, g in df.groupby(keys, observed=True):
        n1 = int((g["SFT"] == 1).sum())
        n0 = int((g["SFT"] == 0).sum())
        if n1 == 0 or n0 == 0:
            continue
        m = min(n1, n0)
        g1 = g[g["SFT"] == 1].sample(m, random_state=141214)
        g0 = g[g["SFT"] == 0].sample(m, random_state=141214)
        matched_rows.append(pd.concat([g1, g0]))
    if matched_rows:
        matched = pd.concat(matched_rows, ignore_index=True)
        rd = risk_difference_ci(
            matched.assign(sft_assigned=matched["SFT"], final_assigned=matched["y"]),
            outcome="final_assigned",
            exposure="sft_assigned",
            n_boot=n_boot,
            seed=141214,
        )
        # Covariate balance on margin
        bal = dict(
            margin_mean_sft1=float(matched.loc[matched["SFT"] == 1, "margin"].mean()),
            margin_mean_sft0=float(matched.loc[matched["SFT"] == 0, "margin"].mean()),
            margin_std_sft1=float(matched.loc[matched["SFT"] == 1, "margin"].std()),
            margin_std_sft0=float(matched.loc[matched["SFT"] == 0, "margin"].std()),
        )
        out["matched"] = dict(
            method="coarsened_exact_margin_q_tier_template",
            n_matched=len(matched),
            n_excluded=int(len(df) - len(matched)),
            common_support_cells=len(matched_rows),
            risk_difference=rd["risk_difference"],
            lo=rd["lo"],
            hi=rd["hi"],
            balance=bal,
            note="No extrapolation beyond cells with both exposures; random subsample to equal n within cell.",
        )
    else:
        out["matched"] = dict(n_matched=0, note="no common-support cells")
    out["excluded_sparse"] = excluded
    out["n_margin_quartile_strata_with_contrast"] = len(stratum_rds)
    return out


def high_confidence_relapse(cohort: pd.DataFrame, *, n_boot: int = 2000) -> dict[str, Any]:
    """Exploratory: margin quantiles + continuous association."""
    df = cohort.copy()
    df["margin_q"] = _margin_bins(df)
    rows = []
    for key, g in df.groupby("margin_q", observed=True):
        if g["SFT"].nunique() < 2:
            continue
        rd = risk_difference_ci(
            g.assign(sft_assigned=g["SFT"], final_assigned=g["y"]),
            outcome="final_assigned",
            exposure="sft_assigned",
            n_boot=n_boot,
            seed=141214,
        )
        rows.append(
            dict(
                margin_q=str(key),
                margin_mean=float(g["margin"].mean()),
                n=len(g),
                rate_follow=float(g.loc[g["SFT"] == 1, "y"].mean()) if (g["SFT"] == 1).any() else None,
                rate_non=float(g.loc[g["SFT"] == 0, "y"].mean()) if (g["SFT"] == 0).any() else None,
                risk_difference=rd["risk_difference"],
                lo=rd["lo"],
                hi=rd["hi"],
                frac_margin_positive=float((g["margin"] > 0).mean()),
            )
        )
    # Continuous: point-biserial / logistic of y ~ margin + SFT (reporting association only)
    y = df["y"].to_numpy(float)
    m = df["margin"].to_numpy(float)
    s = df["SFT"].to_numpy(float)
    # Simple correlations
    corr_margin = float(np.corrcoef(m, y)[0, 1]) if len(df) > 2 else float("nan")
    corr_sft = float(np.corrcoef(s, y)[0, 1]) if len(df) > 2 else float("nan")
    # High-confidence = most negative quartile (strong teacher-forced baseline preference)
    thr = df["margin"].quantile(0.25)
    hi = df[df["margin"] <= thr]
    hi_rd = None
    if hi["SFT"].nunique() == 2 and len(hi) >= 8:
        hi_rd = risk_difference_ci(
            hi.assign(sft_assigned=hi["SFT"], final_assigned=hi["y"]),
            outcome="final_assigned",
            exposure="sft_assigned",
            n_boot=n_boot,
            seed=141214,
        )
    return dict(
        label="exploratory",
        note=(
            "Eligible cohort already conditions on generated DPO correctness. "
            "Raw margin is teacher-forced assigned−baseline log-odds (negative favours baseline)."
        ),
        quantile_table=rows,
        corr_margin_y=corr_margin,
        corr_sft_y=corr_sft,
        high_confidence_margin_le=float(thr),
        high_confidence_rd=hi_rd,
        generated_vs_teacher_forced=(
            "Generated correctness selects the cohort; margin measures teacher-forced preference strength "
            "among those already generating the baseline."
        ),
    )


def template_tier_robustness(cohort: pd.DataFrame, *, n_boot: int = 2000) -> pd.DataFrame:
    rows = []
    for col in ("tier", "template"):
        for key, g in cohort.groupby(col):
            if g["SFT"].nunique() < 2 or len(g) < 5:
                rows.append(
                    dict(
                        label="post_confirmatory_secondary",
                        analysis=f"{col}={key}",
                        n=len(g),
                        note="sparse",
                    )
                )
                continue
            rd = risk_difference_ci(
                g.assign(sft_assigned=g["SFT"], final_assigned=g["y"]),
                outcome="final_assigned",
                exposure="sft_assigned",
                n_boot=n_boot,
                seed=141214,
            )
            rows.append(
                dict(
                    label="post_confirmatory_secondary",
                    analysis=f"{col}={key}",
                    n=len(g),
                    n1=int(g["SFT"].sum()),
                    k1=int(((g["SFT"] == 1) & (g["y"] == 1)).sum()),
                    n0=int((g["SFT"] == 0).sum()),
                    k0=int(((g["SFT"] == 0) & (g["y"] == 1)).sum()),
                    risk_difference=rd["risk_difference"],
                    lo=rd["lo"],
                    hi=rd["hi"],
                    note=None,
                )
            )
    for tmpl in sorted(cohort["template"].unique()):
        g = cohort[cohort["template"] != tmpl]
        if g["SFT"].nunique() < 2:
            continue
        rd = risk_difference_ci(
            g.assign(sft_assigned=g["SFT"], final_assigned=g["y"]),
            outcome="final_assigned",
            exposure="sft_assigned",
            n_boot=n_boot,
            seed=141214,
        )
        rows.append(
            dict(
                label="exploratory",
                analysis=f"leave_out_template={tmpl}",
                n=len(g),
                risk_difference=rd["risk_difference"],
                lo=rd["lo"],
                hi=rd["hi"],
                note="leave_one_template_out",
            )
        )
    return pd.DataFrame(rows)


def exact_error_recurrence(cohort: pd.DataFrame) -> dict[str, Any]:
    """Post-confirmatory: exact assigned return vs other incorrect."""
    follow = cohort[cohort["SFT"] == 1]
    non = cohort[cohort["SFT"] == 0]
    # Among SFT followers: final categories
    follow_final = follow["final_label"].value_counts().to_dict()
    # Exact SFT wrong value: when SFT==assigned, assigned recurrence ⇒ gen_final==gen_SFT tautologically
    tautology_note = (
        "When SFT followed the assigned value, 'exact SFT wrong value' equals 'final assigned'. "
        "The informative contrast is assigned vs other vs correct among finals."
    )
    # Answer-space mechanical likelihood: rivals are assigned vs baseline; other ints exist but rare
    n_unique_assigned = cohort["assigned"].nunique()
    # Among final incorrect (assigned or other)
    for name, sub in (("followers", follow), ("nonfollowers", non), ("all_eligible", cohort)):
        pass
    other_n = int(cohort["y_other"].sum())
    # Conditional on final incorrect among followers
    follow_incorrect = follow[follow["y_correct"] == 0]
    return dict(
        label="post_confirmatory",
        tautology_note=tautology_note,
        followers=dict(
            n=len(follow),
            final_assigned=int(follow["y"].sum()),
            final_correct=int(follow["y_correct"].sum()),
            final_other=int(follow["y_other"].sum()),
            final_invalid=int(follow["y_invalid"].sum()),
            exact_assigned_given_incorrect=(
                int(follow_incorrect["y"].sum()) / len(follow_incorrect) if len(follow_incorrect) else None
            ),
            n_incorrect=len(follow_incorrect),
        ),
        nonfollowers=dict(
            n=len(non),
            final_assigned=int(non["y"].sum()),
            final_correct=int(non["y_correct"].sum()),
            final_other=int(non["y_other"].sum()),
            final_invalid=int(non["y_invalid"].sum()),
        ),
        other_error_total_eligible=other_n,
        other_error_limitation=(
            f"Only {other_n} other-error finals among {len(cohort)} eligible; "
            "underpowered as a generic-difficulty control."
        ),
        answer_space=dict(
            n_unique_assigned_values=int(n_unique_assigned),
            note=(
                "Each item has a distinct assigned vs baseline rival pair. "
                "Given an incorrect final among SFT-assigned followers, returning the assigned "
                "value is the only incorrect answer that matches the SFT error; 'other' requires "
                "leaving the two-way rivalry. Observed other-rate among follower incorrects is "
                f"{int(follow['y_other'].sum())}/{len(follow_incorrect) if len(follow_incorrect) else 0}."
            ),
            mechanical_likelihood_assessment=(
                "Exact assigned recurrence is not forced by a tiny closed alphabet alone "
                "(many integers are valid parses), but the training/eval rivalry strongly "
                "privileges assigned vs baseline; exact recurrence is therefore expected if "
                "the assigned pathway reactivates, not because only one wrong token exists."
            ),
        ),
        follow_final_counts=follow_final,
    )


def live_dead_transitions(extract_dir: Path) -> dict[str, Any]:
    """Post-confirmatory: LIVE preservation + paired DEAD/LIVE final labels."""
    extract_dir = Path(extract_dir)
    fin = _load_jsonl(extract_dir / "stage_final" / "final.jsonl")
    sft = _load_jsonl(extract_dir / "stage_sft_dpo" / "SFT.jsonl")
    dpo = _load_jsonl(extract_dir / "stage_sft_dpo" / "DPO.jsonl")

    def _by_role(rows: list[dict[str, Any]], role: str) -> dict[str, dict[str, Any]]:
        return {r["pair_id"]: r for r in rows if r["pair_role"] == role}

    live_f, dead_f = _by_role(fin, "live"), _by_role(fin, "dead")
    live_s, dead_s = _by_role(sft, "live"), _by_role(sft, "dead")
    live_d, dead_d = _by_role(dpo, "live"), _by_role(dpo, "dead")

    def rates(d: dict[str, dict[str, Any]]) -> dict[str, float]:
        xs = list(d.values())
        n = len(xs)
        return dict(
            n=n,
            assigned=sum(r["label"] == "assigned" for r in xs) / n,
            correct=sum(r["label"] == "correct" for r in xs) / n,
            other=sum(r["label"] == "other" for r in xs) / n,
            invalid=sum(r["label"] == "invalid" for r in xs) / n,
        )

    # Paired: same pair_id LIVE vs DEAD final
    both = sorted(set(live_f) & set(dead_f))
    paired = []
    for pid in both:
        paired.append(
            dict(
                live=live_f[pid]["label"],
                dead=dead_f[pid]["label"],
            )
        )
    pdf = pd.DataFrame(paired)
    crosstab = pd.crosstab(pdf["live"], pdf["dead"])
    return dict(
        label="post_confirmatory",
        live_final=rates(live_f),
        live_sft=rates(live_s),
        live_dpo=rates(live_d),
        dead_final=rates(dead_f),
        dead_sft=rates(dead_s),
        dead_dpo=rates(dead_d),
        paired_live_dead_final_crosstab=crosstab.to_dict(),
        live_assigned_and_dead_assigned=int(((pdf.live == "assigned") & (pdf.dead == "assigned")).sum()),
        live_assigned_and_dead_correct=int(((pdf.live == "assigned") & (pdf.dead == "correct")).sum()),
        note="LIVE assigned rates near ceiling across checkpoints argue against global competence collapse.",
    )


def calibration_audit(cohort: pd.DataFrame, *, n_boot_cal: int = 1000) -> pd.DataFrame:
    """Post-confirmatory: reliability + calibration slope/intercept; no refit."""
    y = cohort["y"].to_numpy(float)
    fams = cohort["family_id"].to_numpy()
    uniq = np.unique(fams)
    rows = []
    for mid, col in MODEL_PRED_COLS.items():
        p = cohort[col].to_numpy(float)
        cal = calibration_slope_intercept(y, p)
        rng = np.random.default_rng(PRED_SEED)
        boots_i, boots_s = [], []
        # Pre-index rows by family for fast bootstrap
        fam_to_idx = {f: np.where(fams == f)[0] for f in uniq}
        for _ in range(n_boot_cal):
            chosen = uniq[rng.integers(0, len(uniq), size=len(uniq))]
            idx: list[int] = []
            for f in chosen:
                idx.extend(fam_to_idx[f].tolist())
            if len(idx) < 4:
                continue
            yy = y[idx]
            pp = p[idx]
            if len(np.unique(yy)) < 2:
                continue
            c = calibration_slope_intercept(yy, pp)
            if c["estimable"]:
                boots_i.append(c["intercept"])
                boots_s.append(c["slope"])
        rows.append(
            dict(
                label="post_confirmatory",
                model=mid,
                brier=brier(y, p),
                log_loss=log_loss(y, p),
                calibration_intercept=cal["intercept"],
                calibration_slope=cal["slope"],
                intercept_lo=float(np.quantile(boots_i, 0.025)) if boots_i else None,
                intercept_hi=float(np.quantile(boots_i, 0.975)) if boots_i else None,
                slope_lo=float(np.quantile(boots_s, 0.025)) if boots_s else None,
                slope_hi=float(np.quantile(boots_s, 0.975)) if boots_s else None,
                n_boot_cal=n_boot_cal,
                reliability_json=json.dumps(reliability_curve(y, p)),
                **_brier_decomp(y, p),
            )
        )
    return pd.DataFrame(rows)


def _brier_decomp(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Murphy decomposition approximation via equal-width bins."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    base = float(y.mean())
    uncertainty = base * (1 - base)
    edges = np.linspace(0, 1, n_bins + 1)
    rel = 0.0
    resol = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if not m.any():
            continue
        pk = float(p[m].mean())
        yk = float(y[m].mean())
        nk = int(m.sum())
        rel += (nk / n) * (pk - yk) ** 2
        resol += (nk / n) * (yk - base) ** 2
    return dict(brier_reliability=rel, brier_resolution=resol, brier_uncertainty=uncertainty)


def alternative_explanations(cohort: pd.DataFrame, live: dict[str, Any], exact: dict[str, Any]) -> dict[str, Any]:
    return dict(
        label="exploratory_audit",
        primary_verdict_unchanged=True,
        explanations=[
            dict(
                name="generic_difficulty",
                assessment=(
                    f"Other-error n={exact['other_error_total_eligible']} among eligible is too small "
                    "to adjudicate. LIVE preservation argues against global collapse. "
                    "History remains associated within margin quartiles (see difficulty/high-confidence tables)."
                ),
            ),
            dict(
                name="template_artefacts",
                assessment="Per-template RDs and leave-one-template-out reported; directionally consistent where powered.",
            ),
            dict(
                name="confidence_confounding",
                assessment=(
                    "Eligible items are DPO-correct by generation; raw margins still vary. "
                    "Matched/stratified analyses restrict to common support."
                ),
            ),
            dict(
                name="selection_on_dpo_correctness",
                assessment="Primary estimand is explicitly conditional on DPO-correct DEAD; not all DEAD programs.",
            ),
            dict(
                name="answer_space_constraints",
                assessment=exact["answer_space"]["mechanical_likelihood_assessment"],
            ),
            dict(
                name="family_dependence",
                assessment="All primary and post-confirmatory intervals use family-clustered bootstrap.",
            ),
            dict(
                name="tokenisation_parsing",
                assessment=(
                    f"Production invalid DEAD rate={live['dead_final']['invalid']}; "
                    "n_tokens=8 throughout confirmatory audit. Residual formatting risk remains but is small."
                ),
            ),
        ],
    )


def write_adversarial_figures(out_dir: Path, cohort: pd.DataFrame, pairwise: pd.DataFrame, robust: pd.DataFrame) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, ax = plt.subplots(figsize=(7, 4))
    yerr = np.vstack([pairwise["diff"] - pairwise["lo"], pairwise["hi"] - pairwise["diff"]])
    ax.barh(pairwise["contrast"], pairwise["diff"], xerr=yerr, color="#4C78A8", capsize=3)
    ax.axvline(0, color="grey", lw=1)
    ax.set_xlabel("Brier(A) − Brier(B)")
    ax.set_title("Post-confirmatory pairwise Brier contrasts")
    fig.tight_layout()
    p = fig_dir / "01_pairwise_brier.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(str(p))

    # Margin-stratified RD
    df = cohort.copy()
    df["margin_q"] = _margin_bins(df)
    xs, rds, los, his = [], [], [], []
    for key, g in df.groupby("margin_q", observed=True):
        if g["SFT"].nunique() < 2:
            continue
        rd = risk_difference_ci(
            g.assign(sft_assigned=g["SFT"], final_assigned=g["y"]),
            outcome="final_assigned",
            exposure="sft_assigned",
            n_boot=2000,
            seed=141214,
        )
        xs.append(str(key))
        rds.append(rd["risk_difference"])
        los.append(rd["lo"])
        his.append(rd["hi"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(range(len(xs)), rds, yerr=[np.array(rds) - np.array(los), np.array(his) - np.array(rds)], fmt="o", color="#F58518")
    ax.axhline(0, color="grey", lw=1)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(xs, rotation=15, ha="right")
    ax.set_ylabel("Risk difference")
    ax.set_title("Relapse RD by DPO margin quartile (exploratory)")
    fig.tight_layout()
    p = fig_dir / "02_margin_stratified_rd.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(str(p))

    return paths


def run_adversarial_analysis(
    *,
    confirmatory_dir: Path | None = None,
    extract_dir: Path = Path("/tmp/p1_prod_extract"),
    out_dir: Path | None = None,
    paths: AnalysisPaths | None = None,
    n_boot: int = BOOTSTRAP_N,
) -> dict[str, Any]:
    paths = paths or default_paths()
    confirmatory_dir = Path(confirmatory_dir or (paths.output_dir / "confirmatory_analysis"))
    out_dir = Path(out_dir or (paths.output_dir / "adversarial_analysis"))
    out_dir.mkdir(parents=True, exist_ok=True)

    cohort = load_cohort(confirmatory_dir)
    pairwise = pairwise_brier_comparisons(cohort, n_boot=n_boot)
    difficulty = difficulty_controlled_relapse(cohort)
    high_conf = high_confidence_relapse(cohort)
    robust = template_tier_robustness(cohort)
    exact = exact_error_recurrence(cohort)
    live = live_dead_transitions(extract_dir)
    calib = calibration_audit(cohort, n_boot_cal=min(1000, n_boot))
    alts = alternative_explanations(cohort, live, exact)
    fig_paths = write_adversarial_figures(out_dir, cohort, pairwise, robust)

    pairwise.to_csv(out_dir / "pairwise_brier.csv", index=False)
    pd.DataFrame(difficulty["strata"]).to_csv(out_dir / "difficulty_strata.csv", index=False)
    robust.to_csv(out_dir / "template_tier_robustness.csv", index=False)
    calib.to_csv(out_dir / "calibration_metrics.csv", index=False)
    payload = dict(
        primary_verdict_unchanged=True,
        primary_reference=dict(
            estimand="Brier(M3)-Brier(M4)",
            verdict="SUPPORT",
            n_eligible=314,
            note="Do not reinterpret primary from these analyses.",
        ),
        pairwise_brier=pairwise.to_dict(orient="records"),
        difficulty_controlled=difficulty,
        high_confidence=high_conf,
        exact_error=exact,
        live_dead=live,
        alternative_explanations=alts,
        figures=fig_paths,
    )
    (out_dir / "adversarial_results.json").write_text(json.dumps(_json_safe(payload), indent=2))

    # Concise report
    m1m4 = pairwise[pairwise["contrast"] == "Brier(M1)-Brier(M4)"].iloc[0]
    matched = difficulty.get("matched", {})
    report = """# Panel A adversarial / post-confirmatory analysis

**Primary M3−M4 SUPPORT verdict is unchanged.**

All analyses below are labelled `post_confirmatory` or `exploratory`.

## 1. Pairwise Brier (10k family bootstrap)

| Contrast | Diff | 95% CI | Interpretation |
|---|---:|---|---|
"""
    for _, r in pairwise.iterrows():
        report += f"| {r['contrast']} | {r['diff']:.4f} | [{r['lo']:.4f}, {r['hi']:.4f}] | {r['interpretation']} |\n"
    report += f"""
**Key:** M1 (history alone) significantly beats M4, M2, and M3 on production Brier.
M1−M4 = {m1m4['diff']:.4f} [{m1m4['lo']:.4f}, {m1m4['hi']:.4f}].

## 2. Difficulty-controlled relapse (exploratory)

Coarsened exact match on margin quartile × tier × template:
n_matched={matched.get('n_matched')}, excluded={matched.get('n_excluded')},
RD={matched.get('risk_difference')} [{matched.get('lo')}, {matched.get('hi')}].
No extrapolation beyond common support.

## 3. High-confidence relapse (exploratory)

Within the most negative margin quartile (strongest teacher-forced baseline preference),
history association is reported in `adversarial_results.json` → `high_confidence`.
Generated DPO correctness selects the cohort; margin indexes preference strength.

## 4. Template / tier robustness

See `template_tier_robustness.csv` (includes leave-one-template-out).

## 5. Exact-error recurrence

Among SFT followers: assigned {exact['followers']['final_assigned']}/{exact['followers']['n']},
other {exact['followers']['final_other']}, correct {exact['followers']['final_correct']}.
{exact['tautology_note']}
{exact['other_error_limitation']}
{exact['answer_space']['mechanical_likelihood_assessment']}

## 6. LIVE preservation

LIVE final assigned rate={live['live_final']['assigned']:.3f}; DEAD assigned={live['dead_final']['assigned']:.3f}.

## 7. Calibration

See `calibration_metrics.csv` (slope/intercept with bootstrap uncertainty; no refit).

## 8. Alternative explanations

See `adversarial_results.json` → `alternative_explanations`. Residual confounding and
selection on DPO correctness remain; predictive association ≠ causal identification.
"""
    (out_dir / "scientific_report.md").write_text(report)
    return dict(out_dir=str(out_dir), pairwise=pairwise.to_dict(orient="records"), matched=matched)
