"""Statistics for gate criteria: family bootstrap, leave-one-family-out range, TOST, paired seed intervals, Holm.

Template families are the independent units for item-level estimates, and seeds are the independent
units for training comparisons. With fewer than MIN_CLUSTERS families no bootstrap interval is
reported. numpy and scipy only; no top-level torch or pandas.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

MIN_CLUSTERS = 5
WEIGHTINGS = ("item", "family")


def _family_sums(values, families):
    v = np.asarray(values, float)
    f = np.asarray(families)
    if v.ndim != 1 or v.shape != f.shape:
        raise ValueError("values and families must be 1-D and the same length")
    if not np.all(np.isfinite(v)):
        raise ValueError("values must be finite")
    uniq, inv = np.unique(f, return_inverse=True)
    sums = np.bincount(inv, weights=v, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq)).astype(float)
    return uniq, sums, counts


def _estimate(sums, counts, weighting: str) -> float:
    if weighting == "item":
        return float(sums.sum() / counts.sum())
    if weighting == "family":
        return float((sums / counts).mean())
    raise ValueError(f"weighting must be one of {WEIGHTINGS}")


def expanded_alpha(alpha: float, n_units: int) -> float:
    """Percentile level for the expanded percentile bootstrap (Hesterberg 2015).

    The plain percentile interval under-covers with few resampled units because the bootstrap
    variance carries a factor (n - 1) / n and ignores t tails. The expanded interval uses the
    percentiles at alpha' / 2 = Phi(-sqrt(n / (n - 1)) * t(1 - alpha / 2, n - 1)).
    """
    from scipy import stats as st

    if n_units < 2:
        raise ValueError("need at least two units")
    z = np.sqrt(n_units / (n_units - 1)) * st.t.ppf(1 - alpha / 2, n_units - 1)
    return float(2 * st.norm.cdf(-z))


def family_bootstrap(
    values, families, n_boot: int = 4000, seed: int = 0, alpha: float = 0.05,
    weighting: str = "item", min_families: int = MIN_CLUSTERS, method: str = "expanded",
) -> dict[str, Any]:
    """Mean with a bootstrap interval from resampling whole families with replacement.

    weighting="item" pools items (each item counts once); weighting="family" averages family means.
    method="expanded" (default) uses the expanded percentile interval, method="percentile" the plain one.
    Returns dict(estimate, lo, hi, n_families, n_items, interval_ok); lo and hi are None when there are
    fewer than min_families families.
    """
    if method not in ("expanded", "percentile"):
        raise ValueError("method must be 'expanded' or 'percentile'")
    uniq, sums, counts = _family_sums(values, families)
    if len(uniq) == 0:
        raise ValueError("no values")
    est = _estimate(sums, counts, weighting)
    out: dict[str, Any] = dict(estimate=est, lo=None, hi=None, n_families=int(len(uniq)),
                               n_items=int(counts.sum()), interval_ok=False)
    if len(uniq) < min_families:
        return out
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    if weighting == "item":
        boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    else:
        boot = (sums / counts)[draws].mean(axis=1)
    a = expanded_alpha(alpha, len(uniq)) if method == "expanded" else alpha
    lo, hi = np.percentile(boot, [100 * a / 2, 100 * (1 - a / 2)])
    out.update(lo=float(lo), hi=float(hi), interval_ok=True)
    return out


def lofo_range(values, families, weighting: str = "item") -> dict[str, Any]:
    """Leave-one-family-out estimates. Returns dict(estimate, lo, hi, by_family, n_families).

    by_family maps each family to the estimate computed without it; lo and hi are its min and max.
    """
    uniq, sums, counts = _family_sums(values, families)
    if len(uniq) < 2:
        raise ValueError("leave-one-family-out needs at least two families")
    by_family = {}
    for i, fam in enumerate(uniq):
        keep = np.arange(len(uniq)) != i
        by_family[str(fam)] = _estimate(sums[keep], counts[keep], weighting)
    vals = list(by_family.values())
    return dict(estimate=_estimate(sums, counts, weighting), lo=min(vals), hi=max(vals),
                by_family=by_family, n_families=int(len(uniq)))


def tost(x, low: float, high: float, alpha: float = 0.05, families=None) -> dict[str, Any]:
    """Two one-sided t-tests that the mean of x lies inside the equivalence margin (low, high).

    When families is given, x is first reduced to one mean per family and families are the units.
    Returns dict(mean, n, p_lower, p_upper, p, equivalent, lo, hi) where lo and hi are the
    (1 - 2 alpha) confidence interval; equivalent is True when p < alpha.
    """
    from scipy import stats as st

    if not low < high:
        raise ValueError("need low < high")
    v = np.asarray(x, float)
    if families is not None:
        uniq, sums, counts = _family_sums(v, families)
        v = sums / counts
    n = len(v)
    if n < 2:
        raise ValueError("TOST needs at least two units")
    mean = float(v.mean())
    se = float(v.std(ddof=1) / np.sqrt(n))
    df = n - 1
    if se == 0.0:
        p_lower = 0.0 if mean > low else 1.0
        p_upper = 0.0 if mean < high else 1.0
        lo = hi = mean
    else:
        p_lower = float(st.t.sf((mean - low) / se, df))
        p_upper = float(st.t.cdf((mean - high) / se, df))
        t = float(st.t.ppf(1 - alpha, df))
        lo, hi = mean - t * se, mean + t * se
    p = max(p_lower, p_upper)
    return dict(mean=mean, n=n, p_lower=p_lower, p_upper=p_upper, p=p, equivalent=bool(p < alpha),
                lo=float(lo), hi=float(hi))


def paired_seed_ci(a, b, alpha: float = 0.05) -> dict[str, Any]:
    """t-interval for the mean of per-seed differences a - b. Seeds are the independent units.

    Returns dict(n, mean, sd, lo, hi, n_pos, n_neg, diffs); sd, lo and hi are None with one seed.
    """
    from scipy import stats as st

    a_, b_ = np.asarray(a, float), np.asarray(b, float)
    if a_.shape != b_.shape or a_.ndim != 1 or len(a_) == 0:
        raise ValueError("a and b must be non-empty 1-D arrays of the same length (one value per seed)")
    d = a_ - b_
    n = len(d)
    out: dict[str, Any] = dict(n=n, mean=float(d.mean()), sd=None, lo=None, hi=None,
                               n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()), diffs=[float(x) for x in d])
    if n > 1:
        sd = float(d.std(ddof=1))
        half = float(st.t.ppf(1 - alpha / 2, n - 1)) * sd / np.sqrt(n)
        out.update(sd=sd, lo=out["mean"] - half, hi=out["mean"] + half)
    return out


def holm(pvalues: Sequence[float] | Mapping[str, float], alpha: float = 0.05) -> dict[str, Any]:
    """Holm step-down adjustment. Returns dict(adjusted, reject) in the input order, or keyed like the input."""
    keys = list(pvalues.keys()) if isinstance(pvalues, Mapping) else None
    p = np.asarray(list(pvalues.values()) if isinstance(pvalues, Mapping) else list(pvalues), float)
    if np.any((p < 0) | (p > 1)) or np.any(~np.isfinite(p)):
        raise ValueError("p-values must lie in [0, 1]")
    m = len(p)
    order = np.argsort(p, kind="stable")
    stepped = np.maximum.accumulate((m - np.arange(m)) * p[order])
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(stepped, 1.0)
    reject = adjusted <= alpha
    if keys is not None:
        return dict(adjusted={k: float(x) for k, x in zip(keys, adjusted)},
                    reject={k: bool(r) for k, r in zip(keys, reject)})
    return dict(adjusted=[float(x) for x in adjusted], reject=[bool(r) for r in reject])


def cluster_bootstrap(values, clusters, n: int = 4000, seed: int = 0, alpha: float = 0.05) -> dict[str, Any]:
    """Item-pooled family bootstrap under the older key names: dict(mean, lo, hi, n_clusters, interval_ok)."""
    r = family_bootstrap(values, clusters, n_boot=n, seed=seed, alpha=alpha)
    return dict(mean=r["estimate"], lo=r["lo"], hi=r["hi"], n_clusters=r["n_families"], interval_ok=r["interval_ok"])


def per_cluster_means(values, clusters) -> dict[str, float]:
    v, c = np.asarray(values, float), np.asarray(clusters)
    return {str(u): float(v[c == u].mean()) for u in np.unique(c)}


def selectivity(effect_targeted, effect_control):
    """Per-unit selectivity: targeted effect minus control effect on the same units."""
    return np.asarray(effect_targeted, float) - np.asarray(effect_control, float)


def paired_seed_summary(a, b) -> dict[str, Any]:
    """Paired per-seed differences a - b at 95%; see paired_seed_ci."""
    return paired_seed_ci(a, b)
