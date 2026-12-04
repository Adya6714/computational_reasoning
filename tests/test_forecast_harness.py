"""SWARM-GENERATED | role=analysis | item=5.5 | date=2026-12-04
Planted-latent validation of the E3A harness: predictor must win when the latent is exposed and must not when hidden."""
import numpy as np
from rc.tasks.e3a_e6 import forecast_compare, simulate_events


def run(exposed, seed):
    rng = np.random.default_rng(seed)
    ytr, rtr, btr = simulate_events(600, exposed, rng)
    yte, rte, bte = simulate_events(600, exposed, rng)
    g = np.repeat(np.arange(10), 60)
    return forecast_compare(btr, ytr, bte, yte, g, rtr, rte)


def test_exposed_latent_predictor_wins():
    r = run(True, 1)
    assert all(v["mean"] > 0.05 and v["lo"] > 0 for v in r["gain_vs"].values())


def test_hidden_latent_predictor_does_not_win():
    r = run(False, 2)
    assert all(v["lo"] <= 0.02 for v in r["gain_vs"].values())
    assert all(abs(v["mean"]) < 0.05 for v in r["gain_vs"].values())
