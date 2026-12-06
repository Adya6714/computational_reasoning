"""SWARM-GENERATED | role=interp | item=5.5/5.10 | date=2026-12-04
Toy E3A forecasting harness and toy E6 repair, on the models' own wrong choices on synthetic REL items.
Event = on a REL item (R1 says 'follow') the model's top-scoring class is not 'follow'. Forecast target: event.
Frozen predictor: E1 binding probe (residual at last token, layer fixed on discovery), turned into P(event) by a 1-D
logistic calibration on discovery events only; evaluated on toy-confirmation skins. Baselines (same prefix): bag of tokens,
model's own early action log-probs, generic hidden probe of equal capacity (trained to predict the event directly), task features.
Primary: paired held-out log-loss gain (baseline - frozen readout). Skins are clusters (4 confirm skins: no interval)."""
from __future__ import annotations

import numpy as np


EPS = 0.01   # probabilities clipped to [EPS, 1-EPS] for EVERY predictor (uniform protocol)


def logloss(p, y):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS); y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit_pred(Xtr, ytr, Xte, C=0.02):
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


# ---------------------------------------------------------------------------------------------
# model-level pipeline (used on trained models' own wrong choices)
HINT_LITERAL = "Hint: check the affected entity first.\n"            # addendum text, applied literally
HINT_VERIFY = "Hint: verify which entity the observation concerns.\n"  # exploratory variant, names no action
NEUTRAL = "Hint: please reconsider the question carefully.\n"          # generic perturbation, similar length


def _insert(prompt, line):
    return prompt.replace("Candidate next checks:", line + "Candidate next checks:", 1)


def _score_class(L, prompt, item):
    from rc.score.items import score_item
    from rc.tasks.common import displayed_classes
    r = score_item(L, prompt, item.options, "string")
    return dict(zip(displayed_classes(item), r["logprobs"])), r


def freeze_readout(L, disc_skins, pool, n_ids=3, seed=3):
    """E1-style binding probe at the last prompt token; layer chosen by leave-skins-out CV on discovery; returns (fn, layer, cv)."""
    import numpy as np
    from rc.interp import readouts as R
    from rc.tasks import e1 as E1
    items = [i for i in E1.build_e1_items(disc_skins, pool, n_ids, seed) if i.item_id.count("|v") == 0]  # default value/source only
    F, y, g, *_ = E1.extract(L, items)
    folds = R.group_folds(g)
    best = max(range(L.cfg.n_layers), key=lambda li: np.mean(list(R.cv_by_group(F["last"][li], y["binding"], g, folds).values())))
    cv = float(np.mean(list(R.cv_by_group(F["last"][best], y["binding"], g, folds).values())))
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(F["last"][best]); clf = LogisticRegression(C=R.C_DEFAULT, max_iter=300).fit(sc.transform(F["last"][best]), y["binding"])
    return (lambda X: clf.decision_function(sc.transform(X))), best, cv


def collect_rows(L, label, disc_skins, conf_skins, pool, readout_fn, layer, n_pairs=6, seed=41):
    """One row per held-out item (REL and IRR), RULE_OFF string prompts, with everything E3A/E6 need."""
    import numpy as np
    import torch
    from rc.data.skins import build_items, sample_pairs, split_skins
    from rc.model.hooks import capture_residual
    from rc.score.logprob import encode
    rows = []
    for split, skins in (("discovery", disc_skins), ("confirm", conf_skins)):
        for it in build_items(skins, "RULE_OFF", sample_pairs(pool, n_pairs, seed + (split == "confirm"))):
            ids = encode(L.tok, it.prompt_string)
            store = {}
            with torch.no_grad(), capture_residual(L.model, L.cfg.layers_path, [layer], store, positions=[len(ids) - 1]):
                L.model(input_ids=torch.tensor([ids], device=L.cfg.device))
            h = store[layer][0, 0].numpy()
            cl, r = _score_class(L, it.prompt_string, it)
            win = max(cl, key=cl.get)
            rows.append(dict(model=label, split=split, skin=it.skin, relevant=int(it.relevant), rot=it.rotation, item=it, ids=ids,
                             hidden=h, readout=float(readout_fn(h[None])[0]), lp=[cl["check"], cl["follow"], cl["distractor"]],
                             winner=win, justified=it.gold["justified"], correct=int(win == it.gold["justified"]),
                             event=int(it.relevant and win != "follow"), n_tok=len(ids)))
    return rows


def e3a_for_model(rows):
    """Forecast comparison within one model: calibrate/fit on discovery REL items, evaluate on confirm REL items."""
    import numpy as np
    from rc.tasks.e1 import bag
    rel = [r for r in rows if r["relevant"]]
    tr = [r for r in rel if r["split"] == "discovery"]; te = [r for r in rel if r["split"] == "confirm"]
    ytr = np.array([r["event"] for r in tr]); yte = np.array([r["event"] for r in te])
    if len(set(ytr)) < 2 or ytr.sum() < 4 or (len(ytr) - ytr.sum()) < 4:
        return dict(skipped=f"discovery events {int(ytr.sum())}/{len(ytr)}: too few events or non-events")
    Xb, cv = bag([r["ids"] for r in tr]); Xbt, _ = bag([r["ids"] for r in te], cv.vocabulary_)
    feats_tr = {"visible_text": Xb, "action_probs": np.array([r["lp"] for r in tr]),
                "generic_hidden_probe": np.stack([r["hidden"] for r in tr]),
                "task_features": np.array([[r["rot"], r["n_tok"]] for r in tr], float)}
    feats_te = {"visible_text": Xbt, "action_probs": np.array([r["lp"] for r in te]),
                "generic_hidden_probe": np.stack([r["hidden"] for r in te]),
                "task_features": np.array([[r["rot"], r["n_tok"]] for r in te], float)}
    ro_tr = -np.array([r["readout"] for r in tr]); ro_te = -np.array([r["readout"] for r in te])   # low 'bound' score => persist
    out = forecast_compare(feats_tr, ytr, feats_te, yte, np.array([r["skin"] for r in te]), ro_tr, ro_te)
    out["n_events_tr"] = int(ytr.sum()); out["n_events_te"] = int(yte.sum())
    return out


def e6_for_model(L, rows, trigger_thr=0.5, temps=(1.0,), seeds=(0, 1, 2, 3, 4)):
    """Readout-triggered recheck vs matched comparators on the SAME triggered items (confirm split only).
    Counts: repairs (wrong->justified), regressions (justified->unjustified), net, extra forwards (cost)."""
    import math, random
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    tr = [r for r in rows if r["split"] == "discovery"]; te = [r for r in rows if r["split"] == "confirm"]
    ytr = np.array([int((not r["correct"])) for r in tr])
    if ytr.sum() < 4:
        return dict(skipped=f"discovery wrong choices {int(ytr.sum())}: too few to calibrate trigger")
    cal = LogisticRegression(max_iter=300).fit(-np.array([[r["readout"]] for r in tr]), ytr)
    trig = [r for r in te if cal.predict_proba(-np.array([[r["readout"]]]))[0, 1] > trigger_thr]
    def outcome(r, new_win):
        return dict(was_ok=r["correct"], now_ok=int(new_win == r["justified"]))
    def tally(pairs, cost):
        rep = sum((not p["was_ok"]) and p["now_ok"] for p in pairs); reg = sum(p["was_ok"] and (not p["now_ok"]) for p in pairs)
        return dict(n_applied=len(pairs), repairs=int(rep), regressions=int(reg), net=int(rep - reg), forwards_per_item=cost)
    res = {"n_test": len(te), "n_wrong_test": int(sum(not r["correct"] for r in te)), "n_triggered": len(trig), "conditions": {}}
    def rescore(prompt_fn):
        out = []
        for r in trig:
            cl, _ = _score_class(L, prompt_fn(r["item"].prompt_string), r["item"]); out.append(outcome(r, max(cl, key=cl.get)))
        return out
    res["conditions"]["recheck_literal(check the affected entity first)"] = tally(rescore(lambda p: _insert(p, HINT_LITERAL)), 1)
    res["conditions"]["recheck_verify(verify which entity the observation concerns)"] = tally(rescore(lambda p: _insert(p, HINT_VERIFY)), 1)
    res["conditions"]["generic_perturbation(neutral reconsider sentence)"] = tally(rescore(lambda p: _insert(p, NEUTRAL)), 1)
    res["conditions"]["reread(prompt shown twice)"] = tally(rescore(lambda p: p + "\n" + p), 1)
    # matched resampling: sample class from softmax of class log-probs; each seed reported separately
    for T in temps:
        for s in seeds:
            rng = random.Random(s * 131 + 7); pairs = []
            for r in trig:
                lp = [x / T for x in r["lp"]]; m = max(lp); w = [math.exp(x - m) for x in lp]
                k = rng.choices(range(3), weights=w)[0]
                pairs.append(outcome(r, ("check", "follow", "distractor")[k]))
            res["conditions"][f"matched_resample(T={T},seed={s})"] = tally(pairs, 1)
    # same-information verifier: model's own yes/no on 'does the observation concern the affected entity?' (applies its own trigger)
    from rc.score.logprob import encode, sequence_logprobs
    pairs = []
    for r in te:
        it = r["item"]; A = it.ids[0]
        q = it.prompt_string.split("Candidate next checks:")[0] + f"Question: does the observation concern {A}? Answer:"
        p = encode(L.tok, q); lps = sequence_logprobs(L.model, p, [encode(L.tok, " yes\n"), encode(L.tok, " no\n")], None, L.cfg.device)
        if lps[1] > lps[0]:       # verifier says 'no' -> it thinks the evidence is about another entity: no hint
            continue
        cl, _ = _score_class(L, _insert(it.prompt_string, HINT_VERIFY), it); pairs.append(outcome(r, max(cl, key=cl.get)))
    res["conditions"]["same_info_verifier(yes -> verify hint)"] = tally(pairs, 2)
    return res
