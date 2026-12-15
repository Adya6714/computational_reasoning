"""S1 probes: linear, capacity-controlled nonlinear, controls, transfer.

Prevents trivial lexical decoding from being interpreted as computational state.
Must not import torch at module top level.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ProbeResult:
    name: str
    metric: str
    value: float
    null_mean: float
    null_std: float
    n: int
    n_families: int
    endpoint: str  # primary | exploratory
    notes: str = ""


def _group_folds(family_ids: Sequence[str], n_folds: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    families = np.array(sorted(set(family_ids)))
    rng.shuffle(families)
    folds = np.array_split(families, n_folds)
    fam_to_fold = {}
    for i, fold in enumerate(folds):
        for f in fold:
            fam_to_fold[str(f)] = i
    return [np.array([fam_to_fold[str(f)] for f in family_ids], dtype=np.int32)]


def family_group_cv_indices(
    family_ids: Sequence[str],
    n_folds: int = 5,
    seed: int = 20261215,
) -> list[tuple[np.ndarray, np.ndarray]]:
    fold_ids = _group_folds(family_ids, n_folds, seed)[0]
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_folds):
        te = np.where(fold_ids == k)[0]
        tr = np.where(fold_ids != k)[0]
        if len(te) == 0 or len(tr) == 0:
            continue
        out.append((tr, te))
    return out


def _standardize(x_tr: np.ndarray, x_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-6)
    return (x_tr - mu) / sd, (x_te - mu) / sd


def fit_linear_probe_oof(
    x: np.ndarray,
    y: np.ndarray,
    family_ids: Sequence[str],
    *,
    n_folds: int = 5,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Ridge multiclass / regression OOF score with family-grouped CV."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import accuracy_score, r2_score

    y = np.asarray(y)
    x = np.asarray(x, dtype=np.float64)
    folds = family_group_cv_indices(family_ids, n_folds=n_folds, seed=seed)
    if not folds:
        raise ValueError("no valid family folds")
    pred = np.empty(len(y), dtype=np.float64)
    pred[:] = np.nan
    classification = y.dtype.kind in "iu" or len(np.unique(y)) <= max(20, int(0.2 * len(y)))
    # Prefer classification when labels look discrete and few.
    if classification and len(np.unique(y)) >= 2:
        for tr, te in folds:
            xtr, xte = _standardize(x[tr], x[te])
            clf = LogisticRegression(max_iter=200, solver="lbfgs")
            clf.fit(xtr, y[tr])
            pred[te] = clf.predict(xte)
        mask = np.isfinite(pred)
        metric = float(accuracy_score(y[mask], pred[mask]))
        metric_name = "accuracy"
    else:
        for tr, te in folds:
            xtr, xte = _standardize(x[tr], x[te])
            reg = Ridge(alpha=1.0)
            reg.fit(xtr, y[tr].astype(np.float64))
            pred[te] = reg.predict(xte)
        mask = np.isfinite(pred)
        metric = float(r2_score(y[mask], pred[mask]))
        metric_name = "r2"
    return {
        "metric": metric_name,
        "value": metric,
        "n": int(mask.sum()),
        "n_families": len(set(family_ids)),
        "predictions": pred,
        "classification": bool(classification and len(np.unique(y)) >= 2),
    }


def permutation_null(
    x: np.ndarray,
    y: np.ndarray,
    family_ids: Sequence[str],
    *,
    n_perm: int = 20,
    seed: int = 20261215,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    vals = []
    for i in range(n_perm):
        yp = y.copy()
        rng.shuffle(yp)
        vals.append(fit_linear_probe_oof(x, yp, family_ids, seed=seed + i + 1)["value"])
    arr = np.asarray(vals, dtype=np.float64)
    return {"null_mean": float(arr.mean()), "null_std": float(arr.std(ddof=1) if len(arr) > 1 else 0.0)}


def lexical_baseline(
    token_ids: Sequence[Sequence[int]],
    y: np.ndarray,
    family_ids: Sequence[str],
    *,
    cutoffs: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Bag-of-token baseline up to optional cutoff (blocks lexical-only claims)."""
    from scipy import sparse

    rows = []
    cols = []
    data = []
    for i, ids in enumerate(token_ids):
        lim = int(cutoffs[i]) if cutoffs is not None else len(ids)
        for t in ids[:lim]:
            rows.append(i)
            cols.append(int(t) % 50_000)
            data.append(1.0)
    x = sparse.csr_matrix((data, (rows, cols)), shape=(len(token_ids), 50_000))
    # Always project — avoids multi-GB dense bags on Mac-limited disks.
    rng = np.random.default_rng(0)
    proj = rng.standard_normal((50_000, 64))
    xd = x @ proj
    return fit_linear_probe_oof(np.asarray(xd), y, family_ids)


def positional_baseline(
    positions: Sequence[int],
    y: np.ndarray,
    family_ids: Sequence[str],
) -> dict[str, Any]:
    x = np.asarray(positions, dtype=np.float64).reshape(-1, 1)
    return fit_linear_probe_oof(x, y, family_ids)


def mlp_probe(
    x: np.ndarray,
    y: np.ndarray,
    family_ids: Sequence[str],
    *,
    hidden: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    """Capacity-controlled 1-hidden-layer MLP classifier/regressor (exploratory)."""
    from sklearn.metrics import accuracy_score, r2_score
    from sklearn.neural_network import MLPClassifier, MLPRegressor

    y = np.asarray(y)
    x = np.asarray(x, dtype=np.float64)
    folds = family_group_cv_indices(family_ids, seed=seed)
    pred = np.full(len(y), np.nan)
    classification = len(np.unique(y)) <= max(20, int(0.2 * len(y)))
    for tr, te in folds:
        xtr, xte = _standardize(x[tr], x[te])
        if classification:
            clf = MLPClassifier(
                hidden_layer_sizes=(hidden,),
                max_iter=200,
                random_state=seed,
            )
            clf.fit(xtr, y[tr])
            pred[te] = clf.predict(xte)
        else:
            reg = MLPRegressor(
                hidden_layer_sizes=(hidden,),
                max_iter=200,
                random_state=seed,
            )
            reg.fit(xtr, y[tr].astype(np.float64))
            pred[te] = reg.predict(xte)
    mask = np.isfinite(pred)
    if classification:
        value = float(accuracy_score(y[mask], pred[mask]))
        metric = "accuracy"
    else:
        value = float(r2_score(y[mask], pred[mask]))
        metric = "r2"
    return {
        "metric": metric,
        "value": value,
        "n": int(mask.sum()),
        "hidden": hidden,
        "endpoint": "exploratory",
    }


def selectivity_gap(task_metric: float, lexical_metric: float) -> float:
    return float(task_metric - lexical_metric)


def cross_checkpoint_transfer(
    x_src: np.ndarray,
    y_src: np.ndarray,
    x_tgt: np.ndarray,
    y_tgt: np.ndarray,
) -> dict[str, Any]:
    """Fit on source checkpoint activations; evaluate on target (exploratory)."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import accuracy_score, r2_score

    y_src = np.asarray(y_src)
    y_tgt = np.asarray(y_tgt)
    xtr, xte = _standardize(np.asarray(x_src, dtype=np.float64), np.asarray(x_tgt, dtype=np.float64))
    if len(np.unique(y_src)) <= 20:
        clf = LogisticRegression(max_iter=200)
        clf.fit(xtr, y_src)
        pred = clf.predict(xte)
        return {
            "metric": "accuracy",
            "value": float(accuracy_score(y_tgt, pred)),
            "endpoint": "exploratory",
        }
    reg = Ridge(alpha=1.0)
    reg.fit(xtr, y_src.astype(np.float64))
    pred = reg.predict(xte)
    return {
        "metric": "r2",
        "value": float(r2_score(y_tgt, pred)),
        "endpoint": "exploratory",
    }


def decode_correct_state_given_incorrect_output(
    x: np.ndarray,
    oracle_y: np.ndarray,
    generated_correct: np.ndarray,
    family_ids: Sequence[str],
) -> dict[str, Any]:
    """Primary: correct-state decodability conditional on incorrect outputs."""
    mask = ~np.asarray(generated_correct, dtype=bool)
    if mask.sum() < 5:
        return {
            "metric": "accuracy",
            "value": None,
            "n": int(mask.sum()),
            "note": "insufficient incorrect-output subset",
            "endpoint": "primary",
        }
    fam = [family_ids[i] for i, m in enumerate(mask) if m]
    fit = fit_linear_probe_oof(x[mask], np.asarray(oracle_y)[mask], fam)
    fit["endpoint"] = "primary"
    fit["subset"] = "incorrect_generated"
    return fit


def run_probe_battery(
    x: np.ndarray,
    y: np.ndarray,
    family_ids: Sequence[str],
    *,
    token_ids: Sequence[Sequence[int]] | None = None,
    positions: Sequence[int] | None = None,
    n_perm: int = 10,
) -> list[ProbeResult]:
    linear = fit_linear_probe_oof(x, y, family_ids)
    null = permutation_null(x, y, family_ids, n_perm=n_perm)
    results = [
        ProbeResult(
            name="linear",
            metric=linear["metric"],
            value=float(linear["value"]),
            null_mean=null["null_mean"],
            null_std=null["null_std"],
            n=int(linear["n"]),
            n_families=int(linear["n_families"]),
            endpoint="primary",
        )
    ]
    if token_ids is not None:
        lex = lexical_baseline(token_ids, y, family_ids)
        results.append(
            ProbeResult(
                name="lexical_baseline",
                metric=lex["metric"],
                value=float(lex["value"]),
                null_mean=null["null_mean"],
                null_std=null["null_std"],
                n=int(lex["n"]),
                n_families=int(lex["n_families"]),
                endpoint="primary",
                notes=f"selectivity_gap={selectivity_gap(linear['value'], lex['value']):.4f}",
            )
        )
    if positions is not None:
        pos = positional_baseline(positions, y, family_ids)
        results.append(
            ProbeResult(
                name="positional_baseline",
                metric=pos["metric"],
                value=float(pos["value"]),
                null_mean=null["null_mean"],
                null_std=null["null_std"],
                n=int(pos["n"]),
                n_families=int(pos["n_families"]),
                endpoint="primary",
            )
        )
    nl = mlp_probe(x, y, family_ids)
    results.append(
        ProbeResult(
            name="mlp_capacity_controlled",
            metric=nl["metric"],
            value=float(nl["value"]),
            null_mean=null["null_mean"],
            null_std=null["null_std"],
            n=int(nl["n"]),
            n_families=len(set(family_ids)),
            endpoint="exploratory",
        )
    )
    return results
