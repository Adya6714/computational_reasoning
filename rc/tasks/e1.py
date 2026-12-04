"""SWARM-GENERATED | role=interp | item=5.1 | date=2026-12-04
Toy E1: linear readouts of entity BINDING (observation concerns the affected entity), value POLARITY (old vs new world
value) and SOURCE phrase from residual streams at fixed sites, on synthetic skins.
Validation: held-out-skin CV on discovery skins (sites/layers chosen here), then ONE evaluation on toy-confirmation skins.
Baselines: bag-of-tokens (whole prompt), token-id at the site position, shuffled-label control task, random-init model.
Lexical rival (binding): the label equals string equality of two ID tokens in the text; a probe above chance cannot
separate 'binding' from 'internally computed string match'. Reported, not resolved.
"""
from __future__ import annotations

import numpy as np

from rc.data.skins import id_pool, make_item, sample_pairs, split_skins
from rc.interp import readouts as R
from rc.interp.patching import positions_by_name
from rc.model.hooks import capture_residual
from rc.score.logprob import encode

SITES = ("entity", "value", "obs_end", "last")
TARGETS = ("binding", "value", "source")


def build_e1_items(skins, pool, n_ids, seed):
    out = []
    for si, sid in enumerate(skins):
        # different entity pairs per skin: a shared pair set would let probes memorise ID roles across skins (CV leak)
        ids = sample_pairs(pool, n_ids, seed * 1000 + sum(map(ord, sid)))
        for pr in ids:
            for rot in range(3):
                for rel in (True, False):
                    for v in (0, 1):
                        for s in (0, 1, 2):
                            out.append(make_item(sid, rel, rot, "RULE_OFF", pr, v, s))
    return out


def extract(L, items):
    """Return dict(site -> [n_layers][n_items, H]), labels dict, groups, token matrices."""
    import torch
    n_layers = L.cfg.n_layers
    feats = {s: [[] for _ in range(n_layers)] for s in SITES}
    toks = {s: [] for s in SITES}
    allids = []
    labels = {t: [] for t in TARGETS}
    groups = []
    for it in items:
        ids = encode(L.tok, it.prompt_string)
        ent = it.ids[0] if it.relevant else it.ids[1]
        value = [v for v in (None,)][0]
        from rc.data.skins import _BY_ID
        s = _BY_ID[it.skin]
        vtxt = s["worlds"][int(it.item_id.split("|v")[1][0])] if "|v" in it.item_id else s["worlds"][1]
        pos = positions_by_name(L.tok, it.prompt_string, ent, vtxt)
        pl = [pos["entity"][-1], pos["value"][-1], pos["obs_end"][0], pos["last"][0]]
        store = {}
        with torch.no_grad(), capture_residual(L.model, L.cfg.layers_path, list(range(n_layers)), store, positions=pl):
            L.model(input_ids=torch.tensor([ids], device=L.cfg.device))
        for li in range(n_layers):
            for k, s_ in enumerate(SITES):
                feats[s_][li].append(store[li][0, k].numpy())
        for k, s_ in enumerate(SITES):
            toks[s_].append(ids[pl[k]])
        allids.append(ids)
        tag = it.item_id.split("|v")
        v_idx, s_idx = (int(tag[1][0]), int(tag[1][2])) if len(tag) > 1 else (1, 0)
        labels["binding"].append(int(it.relevant)); labels["value"].append(v_idx); labels["source"].append(s_idx)
        groups.append(it.skin)
    F = {s_: [np.stack(feats[s_][li]) for li in range(n_layers)] for s_ in SITES}
    return F, {k: np.array(v) for k, v in labels.items()}, np.array(groups), np.array(toks["last"]), allids, toks


def bag(allids, vocab=None):
    from sklearn.feature_extraction.text import CountVectorizer
    docs = [" ".join(map(str, i)) for i in allids]
    cv = CountVectorizer(token_pattern=r"\S+", vocabulary=vocab) if vocab else CountVectorizer(token_pattern=r"\S+")
    X = cv.fit_transform(docs) if not vocab else cv.transform(docs)
    return X.toarray().astype(np.float32), cv


def onehot_tokens(tok_arr, vocab=None):
    vocab = vocab or {t: i for i, t in enumerate(sorted(set(tok_arr.tolist())))}
    X = np.zeros((len(tok_arr), len(vocab)), np.float32)
    for r, t in enumerate(tok_arr):
        if t in vocab:
            X[r, vocab[t]] = 1
    return X, vocab


def run_e1(L, disc_skins, conf_skins, pool, n_ids=3, layers=None, seed=3, log=print):
    layers = layers if layers is not None else list(range(L.cfg.n_layers))
    items_d = build_e1_items(disc_skins, pool, n_ids, seed)
    items_c = build_e1_items(conf_skins, pool, n_ids, seed + 1)
    Fd, yd, gd, _, ids_d, tk_d = extract(L, items_d)
    Fc, yc, gc, _, ids_c, tk_c = extract(L, items_c)
    folds = R.group_folds(gd)
    rows, base_rows = [], []
    # baselines (target-specific, no layers)
    Xb, cv = bag(ids_d); Xbc, _ = bag(ids_c, cv.vocabulary_)
    for t in TARGETS:
        per = R.cv_by_group(Xb, yd[t], gd, folds)
        base_rows.append(dict(target=t, baseline="bag_of_tokens", site="all", cv=float(np.mean(list(per.values()))),
                              confirm=R.train_test(Xb, yd[t], Xbc, yc[t])))
        for s in SITES:
            Xt, voc = onehot_tokens(np.array(tk_d[s])); Xtc, _ = onehot_tokens(np.array(tk_c[s]), voc)
            per = R.cv_by_group(Xt, yd[t], gd, folds)
            base_rows.append(dict(target=t, baseline="token_at_site", site=s, cv=float(np.mean(list(per.values()))),
                                  confirm=R.train_test(Xt, yd[t], Xtc, yc[t])))
        maj = np.bincount(yd[t]).max() / len(yd[t])
        base_rows.append(dict(target=t, baseline="majority", site="all", cv=float(maj), confirm=float(np.bincount(yc[t]).max() / len(yc[t]))))
    for t in TARGETS:
        ctrl_y = R.shuffled_within_group(yd[t], gd, seed)
        for s in SITES:
            for li in layers:
                per = R.cv_by_group(Fd[s][li], yd[t], gd, folds)
                pc = R.cv_by_group(Fd[s][li], ctrl_y, gd, folds)
                rows.append(dict(target=t, site=s, layer=li, cv_acc=float(np.mean(list(per.values()))),
                                 control_acc=float(np.mean(list(pc.values()))),
                                 selectivity=float(np.mean(list(per.values())) - np.mean(list(pc.values()))),
                                 n_skins=len(per), per_skin_min=float(min(per.values())), per_skin_max=float(max(per.values()))))
        log(f"e1 target {t} swept")
    # freeze best per target on discovery, evaluate once on confirm skins
    frozen = []
    for t in TARGETS:
        best = max((r for r in rows if r["target"] == t), key=lambda r: r["selectivity"])
        acc = R.train_test(Fd[best["site"]][best["layer"]], yd[t], Fc[best["site"]][best["layer"]], yc[t])
        ctrl = R.train_test(Fd[best["site"]][best["layer"]], R.shuffled_within_group(yd[t], gd, seed + 5),
                            Fc[best["site"]][best["layer"]], yc[t])
        frozen.append(dict(target=t, site=best["site"], layer=best["layer"], disc_cv=best["cv_acc"],
                           disc_selectivity=best["selectivity"], confirm_acc=acc, confirm_control_acc=ctrl,
                           confirm_selectivity=acc - ctrl, n_confirm=len(yc[t]), n_confirm_skins=len(set(gc.tolist()))))
    return rows, base_rows, frozen
