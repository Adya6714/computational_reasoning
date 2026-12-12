"""SWARM-GENERATED | role=analysis | item=6.6 | date=2026-12-04  Planted-effect and null-coverage tests."""
import numpy as np

from rc.analysis.stats import cluster_bootstrap, paired_seed_summary


def sim(effect, n_clusters, per, sd_c, sd_e, rng):
    c = np.repeat(np.arange(n_clusters), per)
    return effect + rng.normal(0, sd_c, n_clusters)[c] + rng.normal(0, sd_e, len(c)), c


def test_planted_effect_recovered():
    rng = np.random.default_rng(1)
    v, c = sim(0.5, 20, 10, 0.2, 0.3, rng)
    r = cluster_bootstrap(v, c, n=2000)
    assert r["interval_ok"] and r["lo"] > 0 and abs(r["mean"] - 0.5) < 0.2


def test_null_nominal_coverage():
    rng = np.random.default_rng(2)
    hits, R = 0, 300
    for _ in range(R):
        v, c = sim(0.0, 20, 6, 0.3, 0.3, rng)
        r = cluster_bootstrap(v, c, n=400, seed=int(rng.integers(1e9)))
        hits += r["lo"] <= 0 <= r["hi"]
    assert 0.90 <= hits / R <= 0.99   # nominal 95% (bootstrap percentile mildly liberal at 20 clusters)


def test_no_interval_under_five_clusters():
    r = cluster_bootstrap([1, 2, 3, 4], [0, 0, 1, 1])
    assert r["interval_ok"] is False and r["lo"] is None and r["n_clusters"] == 2


def test_paired_seed_summary():
    s = paired_seed_summary([1.0, 1.2, 0.9, 1.1, 1.3], [0.5, 0.6, 0.4, 0.7, 0.6])
    assert s["n_pos"] == 5 and s["lo"] > 0
