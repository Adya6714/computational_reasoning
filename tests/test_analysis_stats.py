"""Family bootstrap coverage on simulated data, leave-one-family-out, TOST, paired seed intervals and Holm."""
from __future__ import annotations

import numpy as np
import pytest

from rc.analysis.stats import family_bootstrap, holm, lofo_range, paired_seed_ci, tost

TRUE_MEAN = 0.7


def simulate(rng, n_families, sd_family=0.3, sd_item=0.5):
    sizes = rng.integers(4, 13, n_families)
    fam = np.repeat(np.arange(n_families), sizes)
    v = TRUE_MEAN + rng.normal(0, sd_family, n_families)[fam] + rng.normal(0, sd_item, len(fam))
    return v, fam


@pytest.mark.parametrize("n_families", [10, 40])
@pytest.mark.parametrize("weighting", ["item", "family"])
def test_family_bootstrap_coverage_1000_sims(weighting, n_families):
    rng = np.random.default_rng(20261207)
    hits = 0
    for s in range(1000):
        v, fam = simulate(rng, n_families=n_families)
        r = family_bootstrap(v, fam, n_boot=1000, seed=s, weighting=weighting)
        hits += r["lo"] <= TRUE_MEAN <= r["hi"]
    coverage = hits / 1000
    print(f"family_bootstrap families={n_families} weighting={weighting} coverage={coverage:.3f}")
    assert 0.93 <= coverage <= 0.97


def test_expanded_interval_is_wider_than_percentile():
    rng = np.random.default_rng(6)
    v, fam = simulate(rng, n_families=8)
    e = family_bootstrap(v, fam, method="expanded")
    p = family_bootstrap(v, fam, method="percentile")
    assert e["lo"] < p["lo"] and e["hi"] > p["hi"]
    with pytest.raises(ValueError):
        family_bootstrap(v, fam, method="bca")


def test_family_bootstrap_no_interval_under_min_families():
    r = family_bootstrap([1.0, 2.0, 3.0, 4.0], ["a", "a", "b", "c"])
    assert r["interval_ok"] is False and r["lo"] is None and r["hi"] is None
    assert r["n_families"] == 3 and r["estimate"] == 2.5


def test_family_bootstrap_weightings_differ_on_unequal_families():
    v = [1.0, 1.0, 1.0, 0.0]
    f = ["a", "a", "a", "b"]
    assert family_bootstrap(v, f)["estimate"] == 0.75
    assert family_bootstrap(v, f, weighting="family")["estimate"] == 0.5


def test_family_bootstrap_rejects_bad_input():
    with pytest.raises(ValueError):
        family_bootstrap([1.0, np.nan], [0, 1])
    with pytest.raises(ValueError):
        family_bootstrap([1.0, 2.0], [0])


def test_lofo_range():
    v = [1.0, 1.0, 2.0, 2.0, 6.0]
    f = ["a", "a", "b", "b", "c"]
    r = lofo_range(v, f)
    assert r["estimate"] == pytest.approx(12 / 5)
    assert r["by_family"] == pytest.approx({"a": 10 / 3, "b": 8 / 3, "c": 1.5})
    assert (r["lo"], r["hi"]) == (pytest.approx(1.5), pytest.approx(10 / 3))
    with pytest.raises(ValueError):
        lofo_range([1.0], ["a"])


def test_tost_equivalent_and_not():
    rng = np.random.default_rng(3)
    close = rng.normal(0.0, 0.05, 50)
    r = tost(close, -0.1, 0.1)
    assert r["equivalent"] and r["p"] < 0.05 and -0.1 < r["lo"] < r["hi"] < 0.1
    far = rng.normal(0.2, 0.05, 50)
    assert not tost(far, -0.1, 0.1)["equivalent"]
    with pytest.raises(ValueError):
        tost(close, 0.1, -0.1)


def test_tost_type_one_error_at_margin():
    rng = np.random.default_rng(4)
    rejections = sum(tost(rng.normal(0.1, 0.2, 30), -0.1, 0.1)["equivalent"] for _ in range(2000))
    print(f"tost rejection rate at the margin={rejections / 2000:.3f}")
    assert rejections / 2000 <= 0.06


def test_tost_on_family_means():
    v = [0.0, 0.02, -0.01, 0.01, 0.0, 0.03, -0.02, 0.01]
    f = ["a", "a", "b", "b", "c", "c", "d", "d"]
    r = tost(v, -0.1, 0.1, families=f)
    assert r["n"] == 4 and r["equivalent"]


def test_paired_seed_ci_coverage():
    rng = np.random.default_rng(5)
    hits = 0
    for _ in range(1000):
        a = rng.normal(1.0, 0.3, 5)
        b = rng.normal(0.6, 0.3, 5)
        r = paired_seed_ci(a, b)
        hits += r["lo"] <= 0.4 <= r["hi"]
    print(f"paired_seed_ci coverage={hits / 1000:.3f}")
    assert 0.93 <= hits / 1000 <= 0.97


def test_paired_seed_ci_fields():
    r = paired_seed_ci([1.0, 1.2, 0.9], [0.5, 0.6, 1.0])
    assert r["n"] == 3 and r["n_pos"] == 2 and r["n_neg"] == 1
    assert r["diffs"] == pytest.approx([0.5, 0.6, -0.1])
    one = paired_seed_ci([1.0], [0.0])
    assert one["lo"] is None and one["sd"] is None
    with pytest.raises(ValueError):
        paired_seed_ci([1.0, 2.0], [1.0])


def test_holm_known_values():
    r = holm([0.01, 0.04, 0.03, 0.005])
    assert r["adjusted"] == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert r["reject"] == [True, False, False, True]


def test_holm_dict_and_cap():
    r = holm({"g1": 0.5, "g2": 0.9, "g3": 0.001}, alpha=0.01)
    assert r["adjusted"] == pytest.approx({"g1": 1.0, "g2": 1.0, "g3": 0.003})
    assert r["reject"] == {"g1": False, "g2": False, "g3": True}
    with pytest.raises(ValueError):
        holm([1.5])
