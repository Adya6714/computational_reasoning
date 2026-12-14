"""Task 4: freeze M0–M4 predictors on the original eligible cohort."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from rc.analysis.p1.bootstrap import paired_brier_diff_ci
from rc.analysis.p1.logistic import (
    FrozenPredictor,
    auroc,
    brier,
    build_feature_frames,
    cross_fit_predictions,
    family_fold,
    fingerprint,
    fit_full,
    log_loss,
)
from rc.analysis.p1.paths import AnalysisPaths, default_paths

MODEL_KEYS = ("rate", "prior", "margin", "features", "plus")
MODEL_ALIASES = {
    "M0": "rate",
    "M1": "prior",
    "M2": "margin",
    "M3": "features",
    "M4": "plus",
}


def recover_dpo_margin(paths: AnalysisPaths) -> pd.Series:
    """Recover raw DPO→final donor_clean margins.

    ``forecast.csv`` overwrites the ``margin`` column with out-of-fold *predictions*
    after fitting (see analysis ``forecast.py``). The raw feature must be rejoined from
    L1 ``fetch_heads_z`` rows via DPO ``item_id`` ↔ ``pair_id``.
    """
    l1_path = paths.analysis_dir / "cache" / "6" / "l1~rows.parquet"
    if not l1_path.exists():
        raise FileNotFoundError(f"L1 rows required to recover raw margin: {l1_path}")
    l1 = pd.read_parquet(l1_path)
    generated = pd.read_csv(paths.generated_csv)
    item_to_pair = generated[generated.stage == "DPO"].set_index("item_id")[["pair_id", "pair_role"]]
    sub = l1[(l1["dst"] == "olmo3-7b-think") & (l1["arm"] == "fetch_heads_z")].copy()
    sub = sub.drop(columns=["pair_id", "pair_role"], errors="ignore").join(item_to_pair, on="item_id")
    dead = sub[sub["pair_role"] == "dead"]
    return dead.groupby("pair_id")["donor_clean"].first()


def load_eligible_cohort(paths: AnalysisPaths) -> pd.DataFrame:
    """Original DPO-correct DEAD forecasting cohort (98 items) with raw DPO margin."""
    forecast = pd.read_csv(paths.forecast_csv)
    required = ["pair_id", "family_id", "SFT", "final", "tier", "template", "consumer", "alias", "hq"]
    missing = [c for c in required if c not in forecast.columns]
    if missing:
        raise KeyError(f"forecast.csv missing {missing}")
    raw = recover_dpo_margin(paths)
    out = forecast.copy()
    # Preserve OOF prediction columns under explicit names if present.
    if "margin" in out.columns:
        out = out.rename(columns={"margin": "oof_margin_pred"})
    out["margin"] = out["pair_id"].map(raw)
    if out["margin"].isna().any():
        raise AssertionError("missing DPO margin on eligible cohort")
    return out


def freeze_predictors(df: pd.DataFrame) -> dict[str, FrozenPredictor]:
    frames = build_feature_frames(df)
    y = df["final"].to_numpy(dtype=float)
    return {name: fit_full(name, frames[name], y) for name in MODEL_KEYS}


def retrospective_cv_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Reproduce forecast.py family-fold metrics for verification."""
    frames = build_feature_frames(df)
    y = df["final"].to_numpy(dtype=float)
    folds = df["family_id"].map(family_fold).to_numpy()
    feature_sets = {k: v.to_numpy(dtype=float) for k, v in frames.items()}
    preds = cross_fit_predictions(feature_sets, y, folds)
    metrics = {}
    for key, p in preds.items():
        metrics[key] = dict(brier=brier(y, p), log_loss=log_loss(y, p), auroc=auroc(y, p))
    se_f = (preds["features"] - y) ** 2
    se_p = (preds["plus"] - y) ** 2
    diff = paired_brier_diff_ci(se_f, se_p, df["family_id"])
    return dict(metrics=metrics, brier_features_minus_plus=diff, folds=preds, y=y)


def verify_against_forecastlog(metrics: dict[str, Any], atol: float = 1e-9) -> dict[str, bool]:
    """Reference values from analysis forecastlog."""
    ref = {
        "rate": 0.24318234595380545,
        "prior": 0.08816788085056851,
        "margin": 0.20051758790964228,
        "features": 0.21154322801672454,
        "plus": 0.1012670352943117,
    }
    ok = {}
    for k, expected in ref.items():
        ok[k] = abs(metrics["metrics"][k]["brier"] - expected) < 1e-8
    ok["diff"] = abs(metrics["brier_features_minus_plus"]["diff"] - 0.11027619272241282) < 1e-8
    return ok


def serialize_predictors(
    models: dict[str, FrozenPredictor],
    out_dir: Path,
    *,
    cohort_ids: list[str],
    cv_metrics: dict[str, Any],
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {k: models[k].to_dict() for k in MODEL_KEYS}
    # Also emit M0–M4 aliases
    aliased = {alias: payload[key] for alias, key in MODEL_ALIASES.items()}
    blob = {
        "models": payload,
        "aliases": aliased,
        "fingerprint_sha256": fingerprint(models),
        "cohort_n": len(cohort_ids),
        "cohort_pair_id_sha256": hashlib.sha256("\n".join(sorted(cohort_ids)).encode()).hexdigest(),
        "schema": {
            "structural_features": ["tier", "template", "consumer", "alias", "hq"],
            "ridge": 2.0,
            "scale_floor": 0.1,
            "intercept_unpenalised": True,
            "standardisation": "training_mean_std",
            "missing_margin": "forbidden",
            "outcome": "final_assigned_among_dpo_correct_dead",
        },
        "retrospective_cv_brier": {k: cv_metrics["metrics"][k]["brier"] for k in MODEL_KEYS},
    }
    text = json.dumps(blob, indent=2, sort_keys=True)
    path = out_dir / "predictors.json"
    path.write_text(text)
    sha = hashlib.sha256(text.encode()).hexdigest()
    (out_dir / "predictors.sha256").write_text(sha + "  predictors.json\n")
    # Per-model coefficient tables
    rows = []
    for name, model in models.items():
        for i, coef in enumerate(model.beta):
            feat = "intercept" if i == 0 else model.columns[i - 1]
            rows.append(dict(model=name, alias={v: k for k, v in MODEL_ALIASES.items()}[name], feature=feat, beta=coef))
    pd.DataFrame(rows).to_csv(out_dir / "coefficients.csv", index=False)
    return dict(path=str(path), sha256=sha, fingerprint=blob["fingerprint_sha256"], n=len(cohort_ids))


def locked_predictions_template(models: dict[str, FrozenPredictor], items: pd.DataFrame) -> pd.DataFrame:
    """Generate locked pre-final predictions (no final labels required).

    Raises if ``final`` is present in ``items`` to prevent accidental leakage into the lock step.
    """
    if "final" in items.columns:
        raise ValueError("final outcomes must not enter locked prediction features")
    required = ["pair_id", "family_id", "SFT", "margin", "tier", "template", "consumer", "alias", "hq"]
    missing = [c for c in required if c not in items.columns]
    if missing:
        raise KeyError(missing)
    frames = build_feature_frames(items)
    out = items[["pair_id", "family_id"]].copy()
    for name, model in models.items():
        feat = frames[name].copy()
        for col in model.columns:
            if col not in feat.columns:
                feat[col] = 0.0
        aligned = feat.reindex(columns=list(model.columns), fill_value=0.0) if model.columns else feat
        out[name] = model.predict_proba(aligned)
    return out


def run_freeze_predictors(paths: AnalysisPaths | None = None) -> dict[str, Any]:
    paths = paths or default_paths()
    df = load_eligible_cohort(paths)
    models = freeze_predictors(df)
    cv = retrospective_cv_metrics(df)
    verify = verify_against_forecastlog(cv)
    out = paths.output_dir / "predictors"
    meta = serialize_predictors(models, out, cohort_ids=list(df["pair_id"].astype(str)), cv_metrics=cv)
    # Save OOF predictions for audit
    oof = df[["pair_id", "family_id", "final", "SFT", "margin"]].copy()
    for k, p in cv["folds"].items():
        oof[f"oof_{k}"] = p
    oof.to_csv(out / "retrospective_oof_predictions.csv", index=False)
    report = dict(
        verify_cv_brier=verify,
        all_verified=all(verify.values()),
        fingerprint=meta["fingerprint"],
        predictors_sha256=meta["sha256"],
        coefficients_path=str(out / "coefficients.csv"),
        n_eligible=len(df),
        models={k: models[k].to_dict() for k in MODEL_KEYS},
    )
    (out / "freeze_report.json").write_text(json.dumps(report, indent=2, default=str))
    return report
