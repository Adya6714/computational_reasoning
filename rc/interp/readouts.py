"""SWARM-GENERATED | role=interp | item=5.1 | date=2026-12-04
Linear readouts with leave-skins-out validation, shuffled-label control task and token baselines.
Works on arrays only; never imports rc.grading. GPU notes: features arrive as float32 regardless of model dtype."""
from __future__ import annotations

import numpy as np

C_DEFAULT = 0.05


def _lr(C=C_DEFAULT):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, max_iter=300)


def fit_predict(Xtr, ytr, Xte, C=C_DEFAULT):
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    clf = _lr(C).fit(sc.transform(Xtr), ytr)
    return clf.predict(sc.transform(Xte))


def group_folds(groups, n_folds=4):
    from sklearn.model_selection import GroupKFold
    g = np.asarray(groups)
    return list(GroupKFold(n_splits=min(n_folds, len(set(g)))).split(np.zeros(len(g)), groups=g))


def cv_by_group(X, y, groups, folds=None, C=C_DEFAULT):
    """Held-out-skin accuracy per group (each skin predicted by a probe that never saw its fold)."""
    g = np.asarray(groups); y = np.asarray(y)
    folds = folds or group_folds(g)
    per = {}
    for tr, te in folds:
        pred = fit_predict(X[tr], y[tr], X[te], C)
        for u in np.unique(g[te]):
            m = g[te] == u
            per[str(u)] = float((pred[m] == y[te][m]).mean())
    return per


def shuffled_within_group(y, groups, seed):
    rng = np.random.default_rng(seed)
    y = np.asarray(y).copy(); g = np.asarray(groups)
    for u in np.unique(g):
        idx = np.where(g == u)[0]
        y[idx] = y[rng.permutation(idx)]
    return y


def train_test(X, y, Xte, yte, C=C_DEFAULT):
    pred = fit_predict(X, y, Xte, C)
    return float((pred == np.asarray(yte)).mean())
