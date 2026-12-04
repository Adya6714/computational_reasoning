"""SWARM-GENERATED | role=interp | item=5.5/5.10 | date=2026-12-04
Toy E3A forecasting harness and toy E6 repair, on the models' own wrong choices on synthetic REL items.
Event = on a REL item (R1 says 'follow') the model's top-scoring class is not 'follow'. Forecast target: event.
Frozen predictor: E1 binding probe (residual at last token, layer fixed on discovery), turned into P(event) by a 1-D
logistic calibration on discovery events only; evaluated on toy-confirmation skins. Baselines (same prefix): bag of tokens,
model's own early action log-probs, generic hidden probe of equal capacity (trained to predict the event directly), task features.
Primary: paired held-out log-loss gain (baseline - frozen readout). Skins are clusters (4 confirm skins: no interval)."""
from __future__ import annotations

import numpy as np


def logloss(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit_pred(Xtr, ytr, Xte, C=0.1):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    if len(set(ytr)) < 2:
        return np.full(len(Xte), float(np.mean(ytr)))
    sc = StandardScaler().fit(Xtr)
    return LogisticRegression(C=C, max_iter=500).fit(sc.transform(Xtr), ytr).predict_proba(sc.transform(Xte))[:, 1]


def forecast_compare(feats_tr, ytr, feats_te, yte, groups_te, readout_tr, readout_te):
    """feats_*: dict name -> array of baseline features. readout_*: 1-D frozen-readout score (e.g. logit P(not bound))."""
    from rc.analysis.stats import cluster_bootstrap, per_cluster_means
    preds = {"frozen_readout": fit_pred(readout_tr[:, None], ytr, readout_te[:, None])}   # calibration only
    for k in feats_tr:
        preds[k] = fit_pred(feats_tr[k], ytr, feats_te[k])
    ll = {k: logloss(v, yte) for k, v in preds.items()}
    out = {"logloss": {k: float(v.mean()) for k, v in ll.items()}, "gain_vs": {}}
    for k in feats_tr:
        d = ll[k] - ll["frozen_readout"]
        out["gain_vs"][k] = dict(cluster_bootstrap(d, groups_te), per_skin=per_cluster_means(d, groups_te))
    out["prevalence_te"] = float(np.mean(yte)); out["n_te"] = int(len(yte))
    return out


def simulate_events(n, exposed: bool, rng, noise=1.0):
    """Planted latent z drives persistence. 'exposed': the frozen readout sees z (+noise); 'hidden': readout is pure noise.
    Baseline features never see z."""
    z = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-2.5 * z))).astype(int)
    readout = (z if exposed else 0 * z) + rng.normal(scale=noise, size=n)
    base = {"text": rng.normal(size=(n, 4)), "action_probs": rng.normal(size=(n, 3)), "task": rng.normal(size=(n, 2)),
            "generic_probe": rng.normal(size=(n, 4))}
    return y, readout, base
