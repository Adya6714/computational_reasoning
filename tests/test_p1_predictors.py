"""Frozen predictor reproducibility and schema checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rc.analysis.p1.logistic import FrozenPredictor, build_feature_frames, family_fold, fingerprint
from rc.analysis.p1.paths import default_paths
from rc.analysis.p1.predictors import (
    freeze_predictors,
    load_eligible_cohort,
    retrospective_cv_metrics,
    verify_against_forecastlog,
)


@pytest.fixture(scope="module")
def forecast_df() -> pd.DataFrame:
    paths = default_paths()
    if not paths.forecast_csv.exists():
        pytest.skip("Phase-1 forecast.csv not available")
    if not (paths.analysis_dir / "cache" / "6" / "l1~rows.parquet").exists():
        pytest.skip("L1 cache required to recover raw margin")
    return load_eligible_cohort(paths)


def test_family_fold_deterministic():
    assert family_fold("a4879bf880f9974d") == family_fold("a4879bf880f9974d")
    assert 0 <= family_fold("a4879bf880f9974d") < 5


def test_retrospective_brier_matches_forecastlog(forecast_df):
    cv = retrospective_cv_metrics(forecast_df)
    assert all(verify_against_forecastlog(cv).values())


def test_frozen_predictor_roundtrip(forecast_df):
    models = freeze_predictors(forecast_df)
    fp = fingerprint(models)
    payload = {k: m.to_dict() for k, m in models.items()}
    restored = {k: FrozenPredictor.from_dict(k, v) for k, v in payload.items()}
    assert fingerprint(restored) == fp
    p0 = models["prior"].predict_proba(forecast_df)
    p1 = restored["prior"].predict_proba(forecast_df)
    np.testing.assert_allclose(p0, p1)


def test_schema_drift_detected(forecast_df):
    models = freeze_predictors(forecast_df)
    bad = dict(models["plus"].to_dict())
    bad["columns"] = bad["columns"] + ["extra_feature"]
    bad["mean"] = bad["mean"] + [0.0]
    bad["scale"] = bad["scale"] + [1.0]
    bad["beta"] = bad["beta"] + [0.0]
    drifted = FrozenPredictor.from_dict("plus", bad)
    assert fingerprint({"plus": drifted}) != fingerprint({"plus": models["plus"]})


def test_feature_frame_column_stability(forecast_df):
    frames = build_feature_frames(forecast_df)
    assert list(frames["prior"].columns) == ["SFT"]
    assert list(frames["margin"].columns) == ["margin"]
    assert frames["features"].columns[0] == "margin"
    assert "SFT" in frames["plus"].columns
