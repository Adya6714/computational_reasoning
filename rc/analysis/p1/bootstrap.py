"""Family-clustered bootstrap helpers for binary rates and risk differences."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# Match Phase-1 analysis settings.json prediction/contrast seeds where relevant.
DEFAULT_REPLICATES = 5000
PRIMARY_BRIER_REPLICATES = 10_000
DEFAULT_SEED = 141214
RATE_SEED = 141226
PRED_SEED = 141228


def rate_ci(
    outcomes: np.ndarray | pd.Series,
    families: np.ndarray | pd.Series,
    *,
    n_boot: int = DEFAULT_REPLICATES,
    seed: int = RATE_SEED,
) -> dict[str, Any]:
    """Item-pooled rate with family bootstrap percentile CI."""
    y = np.asarray(outcomes, dtype=float)
    fam = np.asarray(families)
    if len(y) == 0:
        return dict(n=0, k=0, rate=None, lo=None, hi=None, n_families=0)
    g = pd.DataFrame({"y": y, "family_id": fam}).groupby("family_id")["y"].agg(["sum", "size"])
    z = g.to_numpy(dtype=float)
    rate = float(y.sum() / len(y))
    if len(z) < 2:
        return dict(n=int(len(y)), k=int(y.sum()), rate=rate, lo=None, hi=None, n_families=int(len(z)))
    rng = np.random.default_rng(seed)
    draws = z[rng.integers(len(z), size=(n_boot, len(z)))].sum(axis=1)
    boot = draws[:, 0] / np.maximum(draws[:, 1], 1e-12)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        n=int(len(y)),
        k=int(y.sum()),
        rate=rate,
        lo=float(lo),
        hi=float(hi),
        n_families=int(len(z)),
    )


def risk_difference_ci(
    df: pd.DataFrame,
    *,
    outcome: str,
    exposure: str,
    family_col: str = "family_id",
    n_boot: int = DEFAULT_REPLICATES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Risk difference exposed(1) - unexposed(0) with joint family bootstrap.

    Families may contain both exposure levels; cells are summed within
    (family, exposure) then resampled at the family level.
    """
    work = df[[family_col, exposure, outcome]].dropna().copy()
    work[exposure] = work[exposure].astype(int)
    work[outcome] = work[outcome].astype(float)
    levels = sorted(work[exposure].unique())
    if levels != [0, 1]:
        raise ValueError(f"exposure must be binary 0/1, got {levels}")
    counts = (
        work.groupby([family_col, exposure])[outcome]
        .agg(["sum", "size"])
        .unstack(fill_value=0)
    )
    # columns MultiIndex: ('sum',0), ('sum',1), ('size',0), ('size',1)
    mat = counts.values.astype(float)
    # Ensure column order sum0,sum1,size0,size1
    expected = [("sum", 0), ("sum", 1), ("size", 0), ("size", 1)]
    if list(counts.columns) != expected:
        counts = counts.reindex(columns=pd.MultiIndex.from_tuples(expected), fill_value=0)
        mat = counts.values.astype(float)
    n0, n1 = int(mat[:, 2].sum()), int(mat[:, 3].sum())
    k0, k1 = float(mat[:, 0].sum()), float(mat[:, 1].sum())
    r0 = k0 / n0 if n0 else float("nan")
    r1 = k1 / n1 if n1 else float("nan")
    rd = r1 - r0
    rr = (r1 / r0) if r0 > 0 else float("nan")
    out: dict[str, Any] = dict(
        n0=n0,
        k0=int(k0),
        rate0=r0,
        n1=n1,
        k1=int(k1),
        rate1=r1,
        risk_difference=rd,
        risk_ratio=rr,
        n_families=int(len(mat)),
        lo=None,
        hi=None,
        rr_lo=None,
        rr_hi=None,
    )
    if len(mat) < 2 or n0 == 0 or n1 == 0:
        return out
    rng = np.random.default_rng(seed)
    boot = mat[rng.integers(len(mat), size=(n_boot, len(mat)))].sum(axis=1)
    # boot columns: sum0,sum1,size0,size1
    with np.errstate(divide="ignore", invalid="ignore"):
        r0b = boot[:, 0] / np.maximum(boot[:, 2], 1e-12)
        r1b = boot[:, 1] / np.maximum(boot[:, 3], 1e-12)
        rdb = r1b - r0b
        rrb = r1b / np.maximum(r0b, 1e-12)
    out["lo"], out["hi"] = (float(x) for x in np.quantile(rdb, [0.025, 0.975]))
    finite = np.isfinite(rrb)
    if finite.any():
        out["rr_lo"], out["rr_hi"] = (float(x) for x in np.quantile(rrb[finite], [0.025, 0.975]))
    return out


def paired_brier_diff_ci(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    families: np.ndarray | pd.Series,
    *,
    n_boot: int = DEFAULT_REPLICATES,
    seed: int = PRED_SEED,
) -> dict[str, Any]:
    """Family-clustered CI for mean(loss_a - loss_b)."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    fam = np.asarray(families)
    g = pd.DataFrame({"d": d, "family_id": fam}).groupby("family_id")["d"].agg(["sum", "size"])
    z = g.to_numpy(dtype=float)
    mean = float(d.mean())
    if len(z) < 2:
        return dict(diff=mean, lo=None, hi=None, n_families=int(len(z)))
    rng = np.random.default_rng(seed)
    boot = z[rng.integers(len(z), size=(n_boot, len(z)))].sum(axis=1)
    vals = boot[:, 0] / np.maximum(boot[:, 1], 1e-12)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return dict(diff=mean, lo=float(lo), hi=float(hi), n_families=int(len(z)))
