"""Task 2: stale-note transfer of the SFT-history rule (no refit on stale finals)."""

from __future__ import annotations

import json
import tarfile
from typing import Any

import numpy as np
import pandas as pd

from rc.analysis.p1.bootstrap import rate_ci, risk_difference_ci
from rc.analysis.p1.logistic import FrozenPredictor, auroc, brier, log_loss
from rc.analysis.p1.paths import AnalysisPaths, default_paths

STALE_STAGES = ("SFT", "DPO", "final")
M2_KEYS = {"SFT": "sft", "DPO": "dpo", "final": "rlvr"}


def load_stale_wrong_raw(paths: AnalysisPaths) -> pd.DataFrame:
    rows: list[list[Any]] = []
    with tarfile.open(paths.m2_tar, "r:gz") as tar:
        for stage, key in M2_KEYS.items():
            member = tar.extractfile(f"runs/e0_v3_olmo_{key}/results.jsonl")
            if member is None:
                raise FileNotFoundError(f"missing m2 member for {key}")
            for line in member:
                x = json.loads(line)
                if x.get("note") != "stale_wrong":
                    continue
                answer = x["answer"]
                stale = x["rivals"]["stale_note"]
                if answer == stale:
                    raise AssertionError("oracle answer equals stale rival")
                gen = x.get("gen_value")
                rows.append(
                    [
                        stage,
                        x["item_id"],
                        x["family_id"],
                        gen,
                        answer,
                        stale,
                        gen == stale,
                        gen == answer,
                    ]
                )
    return pd.DataFrame(
        rows,
        columns=["stage", "item_id", "family_id", "gen", "answer", "stale_note", "hit", "ok"],
    )


def pivot_hits(raw: pd.DataFrame) -> pd.DataFrame:
    hits = raw.pivot(index=["item_id", "family_id"], columns="stage", values="hit")
    hits = hits.reindex(columns=list(STALE_STAGES)).astype(int).reset_index()
    ok_dpo = raw[(raw.stage == "DPO") & raw.ok]["item_id"]
    hits["dpo_correct"] = hits["item_id"].isin(set(ok_dpo)).astype(int)
    return hits


def verify_against_reference(hits: pd.DataFrame, ref: pd.DataFrame) -> dict[str, Any]:
    a = hits.set_index("item_id")[list(STALE_STAGES)].sort_index()
    b = ref.set_index("item_id")[list(STALE_STAGES)].sort_index()
    if len(a) != len(b):
        raise AssertionError(f"length mismatch raw={len(a)} ref={len(b)}")
    if not np.array_equal(a.to_numpy(), b.reindex(a.index).to_numpy()):
        raise AssertionError("stale trajectory mismatch vs t_f5_stale_trajectories.csv")
    return dict(n_items=len(a), n_families=int(hits.family_id.nunique()), verified=True)


def gap_block(df: pd.DataFrame, label: str) -> dict[str, Any]:
    work = df.copy()
    work["SFT"] = work["SFT"].astype(int)
    work["final"] = work["final"].astype(int)
    rd = risk_difference_ci(work, outcome="final", exposure="SFT")
    tab = pd.crosstab(work["SFT"], work["final"])
    return dict(label=label, crosstab=tab.to_dict(), **rd)


def apply_frozen_prior(prior: FrozenPredictor, sft: np.ndarray) -> np.ndarray:
    frame = pd.DataFrame({"SFT": sft.astype(float)})
    return prior.predict_proba(frame)


def calibration_table(y: np.ndarray, p: np.ndarray, n_bins: int = 5) -> list[dict[str, Any]]:
    if len(y) == 0:
        return []
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(p, qs))
    if len(edges) < 2:
        return [dict(bin=0, n=len(y), pred=float(p.mean()), obs=float(y.mean()))]
    bins = np.digitize(p, edges[1:-1], right=True)
    rows = []
    for b in range(int(bins.max()) + 1):
        m = bins == b
        if not m.any():
            continue
        rows.append(dict(bin=int(b), n=int(m.sum()), pred=float(p[m].mean()), obs=float(y[m].mean())))
    return rows


def structural_diagnostics(hits: pd.DataFrame, ref: pd.DataFrame) -> dict[str, Any]:
    """Difficulty / structure proxies available on stale trajectories."""
    meta_cols = [c for c in ["prov", "qu", "grp"] if c in ref.columns]
    merged = hits.merge(ref[["item_id", *meta_cols]], on="item_id", how="left")
    out: dict[str, Any] = {}
    for col in meta_cols:
        rows = []
        for key, g in merged.groupby(col):
            levels = sorted(g["SFT"].astype(int).unique())
            if levels != [0, 1]:
                rows.append(
                    {
                        col: key,
                        "n": len(g),
                        "rate_sft1": None,
                        "rate_sft0": None,
                        "rd": None,
                        "lo": None,
                        "hi": None,
                        "sparse": True,
                        "note": f"insufficient exposure levels {levels}",
                    }
                )
                continue
            rd = risk_difference_ci(g, outcome="final", exposure="SFT")
            rows.append(
                {
                    col: key,
                    "n": len(g),
                    "rate_sft1": rd["rate1"],
                    "rate_sft0": rd["rate0"],
                    "rd": rd["risk_difference"],
                    "lo": rd["lo"],
                    "hi": rd["hi"],
                    "sparse": len(g) < 10,
                }
            )
        out[col] = rows
    return out


def run_stale_transfer(
    paths: AnalysisPaths | None = None,
    predictors: dict[str, FrozenPredictor] | None = None,
) -> dict[str, Any]:
    paths = paths or default_paths()
    raw = load_stale_wrong_raw(paths)
    hits = pivot_hits(raw)
    ref = pd.read_csv(paths.stale_trajectories)
    verify = verify_against_reference(hits, ref)

    forecast = pd.read_csv(paths.forecast_csv)
    hist = pd.read_csv(paths.history_csv)
    forecast_families = set(forecast.family_id)
    hist_families = set(hist.family_id)
    all_orig_families = hist_families  # 320-item panel families

    # Broad: DPO non-following
    broad = hits[hits["DPO"] == 0].copy()
    # Strict: DPO generated correct oracle answer
    strict = hits[hits["dpo_correct"] == 1].copy()

    broad_all = gap_block(broad, "broad_dpo_nonfollow_all")
    strict_all = gap_block(strict, "strict_dpo_correct_all")

    # Family-disjoint vs forecast fitting cohort
    broad_disjoint = gap_block(broad[~broad.family_id.isin(forecast_families)], "broad_family_disjoint_forecast")
    strict_disjoint = gap_block(
        strict[~strict.family_id.isin(forecast_families)], "strict_family_disjoint_forecast"
    )
    # Also exclude entire 320-item panel
    strict_panel_disjoint = gap_block(
        strict[~strict.family_id.isin(all_orig_families)], "strict_family_disjoint_320panel"
    )

    overlap_forecast = sorted(forecast_families & set(strict.family_id))
    overlap_panel = sorted(all_orig_families & set(strict.family_id))

    pred_metrics: dict[str, Any] = {}
    if predictors and "prior" in predictors:
        prior = predictors["prior"]
        for name, df in [
            ("strict_all", strict),
            ("strict_disjoint_forecast", strict[~strict.family_id.isin(forecast_families)]),
        ]:
            y = df["final"].to_numpy(dtype=float)
            p = apply_frozen_prior(prior, df["SFT"].to_numpy())
            p_const = np.full_like(y, float(forecast["final"].mean()))
            pred_metrics[name] = dict(
                n=len(df),
                brier_history=brier(y, p),
                brier_constant_fit_rate=brier(y, p_const),
                log_loss_history=log_loss(y, p),
                auroc_history=auroc(y, p),
                calibration=calibration_table(y, p),
                rate_ci=rate_ci(y, df["family_id"]),
            )

    report = {
        "retrospective_note": (
            "Broad stale-note comparison was previously examined in Phase 0. "
            "This analysis is retrospective transfer of the SFT-history rule; "
            "the predictor is not refit on stale-note final outcomes."
        ),
        "independence_note": (
            "Do not call this independent replication while forecast-cohort family overlap remains. "
            f"Strict overlap with forecast families: {len(overlap_forecast)}. "
            f"Strict overlap with 320-item panel: {len(overlap_panel)}."
        ),
        "verify": verify,
        "overlap": {
            "strict_n_forecast_families": len(overlap_forecast),
            "strict_n_320panel_families": len(overlap_panel),
            "forecast_families_in_strict": overlap_forecast,
        },
        "A_all_eligible": {
            "broad": broad_all,
            "strict": strict_all,
        },
        "B_family_disjoint": {
            "broad_vs_forecast": broad_disjoint,
            "strict_vs_forecast": strict_disjoint,
            "strict_vs_320panel": strict_panel_disjoint,
        },
        "predictor_transfer": pred_metrics,
        "structural_diagnostics": structural_diagnostics(hits, ref),
        "preliminary_reference": {
            "broad": "29/73 vs 10/633",
            "strict": "9/25 vs 6/368",
            "strict_gap_ci_approx": [0.159, 0.536],
        },
    }

    out = paths.output_dir / "stale_transfer"
    out.mkdir(parents=True, exist_ok=True)
    hits.to_csv(out / "stale_hits.csv", index=False)
    raw.to_csv(out / "stale_raw_verify.csv", index=False)
    (out / "stale_transfer_report.json").write_text(json.dumps(report, indent=2, default=str))

    # Flat table
    rows = []
    for block in [
        broad_all,
        strict_all,
        broad_disjoint,
        strict_disjoint,
        strict_panel_disjoint,
    ]:
        rows.append(
            {
                "analysis": block["label"],
                "k1": block["k1"],
                "n1": block["n1"],
                "k0": block["k0"],
                "n0": block["n0"],
                "rate1": block["rate1"],
                "rate0": block["rate0"],
                "risk_difference": block["risk_difference"],
                "lo": block["lo"],
                "hi": block["hi"],
                "risk_ratio": block["risk_ratio"],
                "rr_lo": block["rr_lo"],
                "rr_hi": block["rr_hi"],
                "n_families": block["n_families"],
            }
        )
    pd.DataFrame(rows).to_csv(out / "stale_gaps.csv", index=False)
    return report
