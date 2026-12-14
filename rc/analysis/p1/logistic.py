"""Frozen ridge-logistic predictors matching forecast.py encoding."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

STRUCTURAL_COLS = ["tier", "template", "consumer", "alias", "hq"]
RIDGE = 2.0
MAX_ITERS = 40
TOL = 1e-8
SCALE_FLOOR = 0.1
N_FOLDS = 5


def structural_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """One-hot encode structural features with pandas get_dummies (float)."""
    dummies = pd.get_dummies(df[STRUCTURAL_COLS], dtype=float)
    return dummies, dummies.to_numpy(dtype=float)


def family_fold(family_id: str, n_folds: int = N_FOLDS) -> int:
    return int(hashlib.sha256(family_id.encode()).hexdigest(), 16) % n_folds


def fit_ridge_logit(
    X: np.ndarray,
    y: np.ndarray,
    *,
    ridge: float = RIDGE,
    max_iters: int = MAX_ITERS,
    tol: float = TOL,
) -> np.ndarray:
    """Fit intercept + standardised features with intercept-unpenalised ridge IRLS.

    ``X`` must already include a leading column of ones; columns 1.. are standardised
    by the caller using training mean/std.
    """
    beta = np.zeros(X.shape[1], dtype=float)
    penalty = np.eye(X.shape[1]) * ridge
    penalty[0, 0] = 0.0
    for _ in range(max_iters):
        q = 1.0 / (1.0 + np.exp(-X @ beta))
        w = q * (1.0 - q)
        hess = X.T @ (X * w[:, None]) + penalty
        grad = X.T @ (q - y) + penalty @ beta
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.linalg.norm(step) < tol:
            break
    if not np.isfinite(beta).all():
        raise RuntimeError("non-finite logistic coefficients")
    if np.linalg.norm(step) >= tol:
        raise RuntimeError("logistic IRLS failed to converge")
    return beta


@dataclass
class FrozenPredictor:
    name: str
    columns: list[str]
    mean: list[float]
    scale: list[float]
    beta: list[float]

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.columns:
            z = np.zeros((len(frame), 0), dtype=float)
        else:
            z = frame[self.columns].to_numpy(dtype=float)
        mean = np.asarray(self.mean, dtype=float)
        scale = np.asarray(self.scale, dtype=float)
        x = np.c_[np.ones(len(frame)), (z - mean) / scale] if len(self.columns) else np.ones((len(frame), 1))
        beta = np.asarray(self.beta, dtype=float)
        return 1.0 / (1.0 + np.exp(-x @ beta))

    def to_dict(self) -> dict[str, Any]:
        return dict(columns=self.columns, mean=self.mean, scale=self.scale, beta=self.beta)

    @classmethod
    def from_dict(cls, name: str, payload: dict[str, Any]) -> FrozenPredictor:
        return cls(
            name=name,
            columns=list(payload["columns"]),
            mean=list(payload["mean"]),
            scale=list(payload["scale"]),
            beta=list(payload["beta"]),
        )


def fit_full(
    name: str,
    features: pd.DataFrame,
    y: np.ndarray,
) -> FrozenPredictor:
    """Fit on the full cohort (prospective frozen artifact)."""
    X_raw = features.to_numpy(dtype=float) if len(features.columns) else np.zeros((len(features), 0))
    mean = X_raw.mean(axis=0) if X_raw.size else np.zeros(0)
    scale = np.maximum(X_raw.std(axis=0), SCALE_FLOOR) if X_raw.size else np.zeros(0)
    design = np.c_[np.ones(len(features)), (X_raw - mean) / scale] if X_raw.size else np.ones((len(features), 1))
    beta = fit_ridge_logit(design, np.asarray(y, dtype=float))
    return FrozenPredictor(
        name=name,
        columns=list(features.columns),
        mean=mean.tolist(),
        scale=scale.tolist(),
        beta=beta.tolist(),
    )


def cross_fit_predictions(
    feature_sets: dict[str, np.ndarray],
    y: np.ndarray,
    folds: np.ndarray,
) -> dict[str, np.ndarray]:
    """Family-fold out-of-fold predictions matching forecast.py."""
    preds: dict[str, np.ndarray] = {k: np.zeros(len(y)) for k in feature_sets}
    for f in range(int(folds.max()) + 1):
        test = folds == f
        train = ~test
        for key, Z in feature_sets.items():
            if Z.shape[1] == 0:
                mean = np.zeros(0)
                scale = np.zeros(0)
                design = np.ones((len(y), 1))
            else:
                mean = Z[train].mean(axis=0)
                scale = np.maximum(Z[train].std(axis=0), SCALE_FLOOR)
                design = np.c_[np.ones(len(y)), (Z - mean) / scale]
            beta = fit_ridge_logit(design[train], y[train])
            preds[key][test] = 1.0 / (1.0 + np.exp(-design[test] @ beta))
    return preds


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def log_loss(y: np.ndarray, p: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    n_pos = float(y.sum())
    n_neg = float(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(p).rank().to_numpy()
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def fingerprint(models: dict[str, FrozenPredictor]) -> str:
    payload = {k: models[k].to_dict() for k in sorted(models)}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def build_feature_frames(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """M0–M4 feature frames. Column order matches get_dummies on STRUCTURAL_COLS."""
    dummies, _ = structural_matrix(df)
    margin = df[["margin"]].copy()
    features = pd.concat([margin, dummies], axis=1)
    plus = features.join(df[["SFT"]])
    return {
        "rate": df[[]].copy(),
        "prior": df[["SFT"]].copy(),
        "margin": margin,
        "features": features,
        "plus": plus,
    }
