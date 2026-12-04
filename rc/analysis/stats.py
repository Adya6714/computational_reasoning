"""SWARM-GENERATED | role=analysis | item=6.6 | date=2026-12-04
Clustered bootstrap, paired seed statistics, selectivity. numpy only (no top-level torch/pandas).
With fewer than MIN_CLUSTERS independent clusters no interval is reported (hard rule of the protocol)."""
from __future__ import annotations

import numpy as np

MIN_CLUSTERS = 5


def cluster_bootstrap(values, clusters, n: int = 4000, seed: int = 0, alpha: float = 0.05):
    """Mean with cluster-resampling percentile interval. Returns dict(mean, lo, hi, n_clusters, interval_ok).
    lo/hi are None when n_clusters < MIN_CLUSTERS."""
    v = np.asarray(values, float)
    c = np.asarray(clusters)
    uniq = np.unique(c)
    mean = float(v.mean()) if len(v) else float("nan")
    if len(uniq) < MIN_CLUSTERS:
        return dict(mean=mean, lo=None, hi=None, n_clusters=int(len(uniq)), interval_ok=False)
    rng = np.random.default_rng(seed)
    groups = [v[c == u] for u in uniq]
    stats = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        stats[i] = np.concatenate([groups[j] for j in pick]).mean()
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return dict(mean=mean, lo=float(lo), hi=float(hi), n_clusters=int(len(uniq)), interval_ok=True)


def per_cluster_means(values, clusters):
    v, c = np.asarray(values, float), np.asarray(clusters)
    return {str(u): float(v[c == u].mean()) for u in np.unique(c)}


def selectivity(effect_targeted, effect_control):
    """Per-unit selectivity = targeted - control (same units)."""
    return np.asarray(effect_targeted, float) - np.asarray(effect_control, float)


def paired_seed_summary(a, b):
    """Paired per-seed differences a-b: mean, sd, t-interval, sign counts. Seeds are the independent units."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    out = dict(n=n, mean=float(d.mean()), sd=float(d.std(ddof=1)) if n > 1 else float("nan"),
               n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()), diffs=[float(x) for x in d])
    if n > 1:
        from scipy import stats as st
        se = out["sd"] / np.sqrt(n)
        t = st.t.ppf(0.975, n - 1)
        out["lo"], out["hi"] = out["mean"] - t * se, out["mean"] + t * se
    return out
