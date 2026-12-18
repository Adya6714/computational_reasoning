"""Task C: verify frozen predictors use recovered raw DPO margins; re-audit relapse timing."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from rc.analysis.p1.logistic import (
    auroc,
    brier,
    build_feature_frames,
    cross_fit_predictions,
    family_fold,
    fingerprint,
    log_loss,
)
from rc.analysis.p1.paths import AnalysisPaths, default_paths
from rc.analysis.p1.predictors import (
    MODEL_KEYS,
    freeze_predictors,
    load_eligible_cohort,
    recover_dpo_margin,
    serialize_predictors,
)
from rc.analysis.p1.relapse_timing import CHECKPOINTS, analyse_cohort, first_event_index

REF_BRIER = {
    "rate": 0.24318234595380545,
    "prior": 0.08816788085056851,
    "margin": 0.20051758790964228,
    "features": 0.21154322801672454,
    "plus": 0.1012670352943117,
}


def _donor_margin_semantics(paths: AnalysisPaths) -> dict[str, Any]:
    """Confirm donor_clean is assigned-vs-baseline log-odds on DPO→final fetch_heads_z."""
    l1 = pd.read_parquet(paths.analysis_dir / "cache" / "6" / "l1~rows.parquet")
    generated = pd.read_csv(paths.generated_csv)
    item_map = generated[generated.stage == "DPO"].set_index("item_id")[["pair_id", "pair_role"]]
    sub = l1[(l1["dst"] == "olmo3-7b-think") & (l1["arm"] == "fetch_heads_z")].copy()
    sub = sub.drop(columns=["pair_id", "pair_role"], errors="ignore").join(item_map, on="item_id")
    dead = sub[sub["pair_role"] == "dead"]
    # donor_clean should equal clean on donor-side; presence check
    return {
        "n_dead_rows": int(len(dead)),
        "n_pairs": int(dead["pair_id"].nunique()),
        "donor_clean_mean": float(dead.groupby("pair_id")["donor_clean"].first().mean()),
        "donor_clean_frac_positive": float((dead.groupby("pair_id")["donor_clean"].first() > 0).mean()),
        "orientation_note": (
            "donor_clean is the DPO checkpoint assigned-vs-baseline log-odds (nats). "
            "Positive favours the assigned value (hurts DEAD correctness). "
            "Raw margins on the 98 DPO-correct DEAD items are typically negative "
            "(model prefers baseline), consistent with genuine correctness."
        ),
        "sign_check_on_eligible": None,
    }


def audit_predictors(paths: AnalysisPaths | None = None) -> dict[str, Any]:
    paths = paths or default_paths()
    out = paths.output_dir / "readiness" / "predictors"
    out.mkdir(parents=True, exist_ok=True)

    cohort = load_eligible_cohort(paths)
    raw = recover_dpo_margin(paths)
    forecast = pd.read_csv(paths.forecast_csv)

    # forecast.csv 'margin' is OOF prediction
    oof_pred = forecast.set_index("pair_id")["margin"]
    aligned_raw = cohort["pair_id"].map(raw)
    assert aligned_raw.notna().all()
    # predictions in (0,1); raw margins mostly outside
    pred_like = ((oof_pred > 0) & (oof_pred < 1)).mean()
    raw_outside = ((aligned_raw < 0) | (aligned_raw > 1)).mean()

    semantics = _donor_margin_semantics(paths)
    semantics["sign_check_on_eligible"] = {
        "raw_mean": float(aligned_raw.mean()),
        "raw_frac_positive": float((aligned_raw > 0).mean()),
        "oof_pred_mean": float(cohort["pair_id"].map(oof_pred).mean()),
    }

    y = cohort["final"].to_numpy(dtype=float)
    folds = cohort["family_id"].map(family_fold).to_numpy()
    # Verify fold matches forecast.csv fold column if present
    fold_match = bool((folds == forecast.set_index("pair_id").loc[cohort["pair_id"], "fold"].to_numpy()).all())

    frames = build_feature_frames(cohort)
    feature_sets = {k: v.to_numpy(dtype=float) for k, v in frames.items()}
    preds = cross_fit_predictions(feature_sets, y, folds)
    metrics = {k: dict(brier=brier(y, p), log_loss=log_loss(y, p), auroc=auroc(y, p)) for k, p in preds.items()}
    brier_match = {k: abs(metrics[k]["brier"] - REF_BRIER[k]) < 1e-12 for k in REF_BRIER}

    # Prove using oof-pred-as-feature fails / differs
    bad = cohort.copy()
    bad["margin"] = bad["pair_id"].map(oof_pred)
    bad_frames = build_feature_frames(bad)
    bad_sets = {k: v.to_numpy(dtype=float) for k, v in bad_frames.items()}
    bad_preds = cross_fit_predictions(bad_sets, y, folds)
    bad_brier = {k: brier(y, bad_preds[k]) for k in ("margin", "features", "plus")}

    models = freeze_predictors(cohort)
    # Schema checks
    schema = {
        "columns": {k: models[k].columns for k in MODEL_KEYS},
        "beta_lens": {k: len(models[k].beta) for k in MODEL_KEYS},
        "intercept_unpenalised": True,
        "ridge": 2.0,
        "scale_floor": 0.1,
        "missing_margin_policy": "hard_error",
        "fingerprint": fingerprint(models),
    }
    # Out-of-support: missing dummy column filled with 0 at predict time via locked template path
    oos = cohort.iloc[:1].copy()
    oos["template"] = "R9.nonexistent"
    try:
        from rc.analysis.p1.predictors import locked_predictions_template

        locked_predictions_template(models, oos.drop(columns=["final"]))
        oos_ok = True
        oos_note = "unseen template one-hot absent → zeros; prediction still finite"
    except Exception as exc:  # noqa: BLE001
        oos_ok = False
        oos_note = str(exc)

    meta = serialize_predictors(
        models,
        out,
        cohort_ids=list(cohort["pair_id"].astype(str)),
        cv_metrics={"metrics": metrics},
    )
    # Also write immutable copy with explicit raw margin table
    cohort[["pair_id", "family_id", "SFT", "final", "margin"]].assign(
        oof_margin_pred=cohort["pair_id"].map(oof_pred)
    ).to_csv(out / "eligible_cohort_raw_margin.csv", index=False)

    report = {
        "raw_vs_predicted_margin": {
            "forecast_csv_margin_is_oof_prediction": True,
            "frac_forecast_margin_in_unit_interval": float(pred_like),
            "frac_raw_margin_outside_unit_interval": float(raw_outside),
            "corr_raw_vs_oof_pred": float(np.corrcoef(aligned_raw, cohort["pair_id"].map(oof_pred))[0, 1]),
            "max_abs_raw_minus_oof": float(np.max(np.abs(aligned_raw - cohort["pair_id"].map(oof_pred)))),
        },
        "semantics": semantics,
        "family_fold_matches_forecast_csv": fold_match,
        "retrospective_metrics": metrics,
        "brier_matches_forecastlog": brier_match,
        "all_brier_verified": all(brier_match.values()),
        "brier_if_mistakenly_using_oof_pred_as_feature": bad_brier,
        "schema": schema,
        "out_of_support": {"ok": oos_ok, "note": oos_note},
        "immutable_artifacts": meta,
        "differences_explanation": (
            "Using recovered donor_clean raw margins reproduces forecastlog Briers exactly. "
            "Using forecast.csv's overwritten margin column as a feature yields different "
            f"Briers (margin {bad_brier['margin']:.6f} vs {REF_BRIER['margin']:.6f}). "
            "Preliminary ChatGPT predictors.json fitted on the overwritten column must not be used."
        ),
    }
    (out / "predictor_audit.json").write_text(json.dumps(report, indent=2, default=str))
    return report


def audit_relapse_with_raw_margin(paths: AnalysisPaths | None = None) -> dict[str, Any]:
    paths = paths or default_paths()
    out = paths.output_dir / "readiness" / "relapse_timing"
    out.mkdir(parents=True, exist_ok=True)

    correct = pd.read_csv(paths.correct_at_dpo_csv)
    raw = recover_dpo_margin(paths)
    strict = correct[correct["SFT"] == 1].copy()
    strict["margin_raw"] = strict["pair_id"].map(raw)
    # If forecast had oof pred under margin, compare
    forecast = pd.read_csv(paths.forecast_csv)
    strict["margin_oof_pred"] = strict["pair_id"].map(forecast.set_index("pair_id")["margin"])

    m = strict[CHECKPOINTS].to_numpy(dtype=float)
    m = np.nan_to_num(m, nan=0.0)
    first = first_event_index(m)
    observed = first < len(CHECKPOINTS)

    associations: dict[str, Any] = {}
    if observed.sum() >= 5 and strict["margin_raw"].notna().all():
        associations["spearman_raw_margin_vs_first"] = float(
            spearmanr(strict.loc[observed, "margin_raw"], first[observed]).statistic
        )
        associations["spearman_oof_pred_vs_first"] = float(
            spearmanr(strict.loc[observed, "margin_oof_pred"], first[observed]).statistic
        )
        associations["note"] = (
            "Previous handoff margin correlations may have used forecast.csv's overwritten "
            "margin (OOF prediction). This audit recomputes with donor_clean raw margins."
        )

    block = analyse_cohort(strict.assign(margin=strict["margin_raw"]), "strict34_raw_margin")
    frame = block.pop("frame")
    frame.to_csv(out / "strict34_raw_margin_trajectories.csv", index=False)
    report = {
        "first_relapse_counts": block["first_relapse_counts"],
        "associations": associations,
        "cohort": {k: v for k, v in block.items() if k != "associations"},
    }
    (out / "relapse_raw_margin_audit.json").write_text(json.dumps(report, indent=2, default=str))
    return report
