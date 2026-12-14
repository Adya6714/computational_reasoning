"""Task 3: discrete-time relapse timing across RLVR checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _HAS_MPL = True
except ImportError:  # pragma: no cover
    _HAS_MPL = False

from rc.analysis.p1.paths import AnalysisPaths, default_paths

CHECKPOINTS = ["S25", "S300", "S575", "S825", "S1100", "S1375", "final"]
# Index into CHECKPOINTS; 7 means never relapsed through final.


def first_event_index(matrix: np.ndarray) -> np.ndarray:
    """First True along axis=1; len(cols) if never."""
    # append sentinel True column
    aug = np.concatenate([matrix.astype(bool), np.ones((len(matrix), 1), dtype=bool)], axis=1)
    return aug.argmax(axis=1)


def first_sustained_index(matrix: np.ndarray) -> np.ndarray:
    """First index from which all subsequent checkpoints (incl. final) are True."""
    m = matrix.astype(bool)
    # reverse cumulative AND
    sustained_from = np.minimum.accumulate(m[:, ::-1], axis=1)[:, ::-1]
    aug = np.concatenate([sustained_from, np.ones((len(m), 1), dtype=bool)], axis=1)
    return aug.argmax(axis=1)


def classify_trajectory(row: np.ndarray) -> str:
    """Distinguish first relapse / sustained / temporary / never."""
    followed = row.astype(bool)
    if not followed.any():
        return "never_observed_relapse"
    first = int(followed.argmax())
    # sustained through final from some point
    sust = first_sustained_index(row.reshape(1, -1))[0]
    if sust < len(CHECKPOINTS) and followed[-1]:
        # temporary if any False after first True before sustained-through-final
        if sust > first:
            return "temporary_then_sustained"
        return "first_sustained_through_final"
    if followed[-1]:
        return "relapsed_at_final_without_full_sustain_marker"
    return "temporary_relapse_then_recovery"


def cohort_frame(forecast_like: pd.DataFrame, which: str) -> pd.DataFrame:
    x = forecast_like.copy()
    if which == "strict34":
        return x[(x["SFT"] == 1) & (x.get("hit", True))].copy() if "hit" in x.columns else x[x["SFT"] == 1].copy()
    if which == "broad58":
        # DPO-fixed: SFT follow, DPO non-follow (historical 53+?); use history grp or SFT=1,DPO=0
        return x[(x["SFT"] == 1) & (x["DPO"] == 0)].copy()
    if which == "correct98":
        return x.copy()
    raise ValueError(which)


def analyse_cohort(df: pd.DataFrame, name: str) -> dict[str, Any]:
    missing = [c for c in CHECKPOINTS if c not in df.columns]
    if missing:
        raise KeyError(f"{name} missing checkpoints {missing}")
    m = df[CHECKPOINTS].to_numpy(dtype=float)
    # treat nan as 0 (not followed)
    m = np.nan_to_num(m, nan=0.0)
    first = first_event_index(m)
    sust = first_sustained_index(m)
    kinds = [classify_trajectory(row) for row in m]
    out = df.copy()
    out["first_relapse_idx"] = first
    out["first_sustained_idx"] = sust
    out["trajectory_class"] = kinds
    out["first_relapse_label"] = [
        CHECKPOINTS[i] if i < len(CHECKPOINTS) else "never" for i in first
    ]
    out["first_sustained_label"] = [
        CHECKPOINTS[i] if i < len(CHECKPOINTS) else "never" for i in sust
    ]

    first_counts = {CHECKPOINTS[i] if i < 7 else "never": int((first == i).sum()) for i in range(8)}
    sust_counts = {CHECKPOINTS[i] if i < 7 else "never": int((sust == i).sum()) for i in range(8)}
    class_counts = pd.Series(kinds).value_counts().to_dict()

    # Discrete-time hazards: among those not yet relapsed, P(relapse at t)
    at_risk = []
    relapsed_so_far = np.zeros(len(m), dtype=bool)
    for i, cp in enumerate(CHECKPOINTS):
        risk_set = ~relapsed_so_far
        n_risk = int(risk_set.sum())
        event = risk_set & m[:, i].astype(bool)
        n_event = int(event.sum())
        at_risk.append(dict(checkpoint=cp, n_risk=n_risk, n_event=n_event, hazard=n_event / n_risk if n_risk else None))
        relapsed_so_far |= m[:, i].astype(bool)

    associations: dict[str, Any] = {}
    # Only among items with an observed first relapse (not censored/never)
    observed = first < len(CHECKPOINTS)
    if "margin" in out.columns and observed.sum() >= 5:
        associations["margin_vs_first"] = float(spearmanr(out.loc[observed, "margin"], first[observed]).statistic)
        associations["margin_vs_sustained"] = float(
            spearmanr(out.loc[observed, "margin"], sust[observed]).statistic
        )
    if "tier" in out.columns:
        tier_code = out["tier"].astype("category").cat.codes.to_numpy()
        associations["tier_vs_first"] = float(spearmanr(tier_code[observed], first[observed]).statistic) if observed.any() else None
    for col in ["template", "alias", "consumer", "hq"]:
        if col in out.columns:
            associations[f"crosstab_{col}_first"] = (
                pd.crosstab(out[col], out["first_relapse_label"]).to_dict()
            )
    if "n_lines" in out.columns and observed.sum() >= 5:
        associations["n_lines_vs_first"] = float(spearmanr(out.loc[observed, "n_lines"], first[observed]).statistic)
    if "dist_lastwrite" in out.columns and observed.sum() >= 5:
        associations["dist_lastwrite_vs_first"] = float(
            spearmanr(out.loc[observed, "dist_lastwrite"], first[observed]).statistic
        )

    return dict(
        name=name,
        n=len(out),
        n_families=int(out["family_id"].nunique()) if "family_id" in out.columns else None,
        first_relapse_counts=first_counts,
        first_sustained_counts=sust_counts,
        trajectory_class_counts=class_counts,
        discrete_hazards=at_risk,
        associations=associations,
        frame=out,
        limitations=(
            "Checkpoint observations are discrete; never-relapsed items are right-censored and "
            "are not treated as observed final events. n is small for strict34; associations are exploratory."
        ),
    )


def plot_curves(results: dict[str, dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Always write numeric curve tables for reproducibility without matplotlib.
    cum_rows = []
    prev_rows = []
    for name, block in results.items():
        counts = block["first_relapse_counts"]
        n = block["n"]
        total = 0
        for cp in CHECKPOINTS:
            total += counts.get(cp, 0)
            cum_rows.append(dict(cohort=name, checkpoint=cp, cumulative_first_relapse=total / n, n=n))
        frame = block["frame"]
        for cp in CHECKPOINTS:
            prev_rows.append(dict(cohort=name, checkpoint=cp, prevalence=float(frame[cp].mean()), n=n))
    pd.DataFrame(cum_rows).to_csv(out_dir / "first_relapse_curves.csv", index=False)
    pd.DataFrame(prev_rows).to_csv(out_dir / "prevalence_curves.csv", index=False)
    if not _HAS_MPL:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, block in results.items():
        counts = block["first_relapse_counts"]
        n = block["n"]
        cum = []
        total = 0
        for cp in CHECKPOINTS:
            total += counts.get(cp, 0)
            cum.append(total / n)
        ax.plot(CHECKPOINTS, cum, marker="o", label=f"{name} (n={n})")
    ax.set_ylabel("Cumulative first relapse share")
    ax.set_xlabel("Checkpoint")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("First observed relapse (discrete checkpoints)")
    fig.tight_layout()
    fig.savefig(out_dir / "first_relapse_curves.png", dpi=150)
    fig.savefig(out_dir / "first_relapse_curves.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, block in results.items():
        frame = block["frame"]
        rates = [float(frame[cp].mean()) for cp in CHECKPOINTS]
        ax.plot(CHECKPOINTS, rates, marker="o", label=f"{name} (n={block['n']})")
    ax.set_ylabel("Assignment-follow prevalence")
    ax.set_xlabel("Checkpoint")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("Assignment-follow prevalence by checkpoint")
    fig.tight_layout()
    fig.savefig(out_dir / "prevalence_curves.png", dpi=150)
    fig.savefig(out_dir / "prevalence_curves.pdf")
    plt.close(fig)


def run_relapse_timing(paths: AnalysisPaths | None = None) -> dict[str, Any]:
    paths = paths or default_paths()
    forecast = pd.read_csv(paths.forecast_csv)
    history = pd.read_csv(paths.history_csv)
    correct = pd.read_csv(paths.correct_at_dpo_csv)

    # Broad 58 from history: SFT=1, DPO=0
    broad = history[(history["SFT"] == 1) & (history["DPO"] == 0)].copy()
    # Merge margins from forecast where available
    if "margin" in forecast.columns:
        broad = broad.merge(forecast[["pair_id", "margin"]], on="pair_id", how="left")

    strict = correct[correct["SFT"] == 1].copy()
    if "margin" not in strict.columns and "margin" in forecast.columns:
        strict = strict.merge(forecast[["pair_id", "margin"]], on="pair_id", how="left")

    full98 = forecast.copy() if "margin" in forecast.columns else correct.copy()
    if "margin" not in full98.columns and "margin" in forecast.columns:
        full98 = full98.merge(forecast[["pair_id", "margin"]], on="pair_id", how="left")

    results = {
        "broad58": analyse_cohort(broad, "broad58"),
        "strict34": analyse_cohort(strict, "strict34"),
        "correct98": analyse_cohort(full98, "correct98"),
    }

    # Verify preliminary first-relapse counts for strict34
    expected = {"S25": 0, "S300": 17, "S575": 8, "S825": 5, "S1100": 2, "S1375": 0, "final": 0, "never": 2}
    observed = results["strict34"]["first_relapse_counts"]
    verify = {k: observed.get(k) == v for k, v in expected.items()}
    verify["all_match"] = all(verify.values())

    out = paths.output_dir / "relapse_timing"
    out.mkdir(parents=True, exist_ok=True)
    plot_curves({k: {**v, "frame": v["frame"]} for k, v in results.items()}, out)

    serialisable = {}
    for name, block in results.items():
        frame = block["frame"]
        frame.to_csv(out / f"{name}_trajectories.csv", index=False)
        # per-template table
        if "template" in frame.columns:
            pd.crosstab(frame["template"], frame["first_relapse_label"]).to_csv(
                out / f"{name}_by_template.csv"
            )
            pd.crosstab(frame["tier"], frame["first_relapse_label"]).to_csv(out / f"{name}_by_tier.csv")
        serialisable[name] = {k: v for k, v in block.items() if k != "frame"}

    report = dict(
        preliminary_strict_first_relapse=expected,
        verified_strict_first_relapse=observed,
        verify_match=verify,
        cohorts=serialisable,
    )
    (out / "relapse_timing_report.json").write_text(json.dumps(report, indent=2, default=str))
    return report
