"""Experiment E1 (runbook S7.1): offline linear probes on cached residual-stream activations.

Input is one output directory of ``rc.run.cache.log_pass``:

    <item_id>.npz.zst   arrays from ``rc.run.cache`` (ids, positions, resid [L,P,d], ...)
    index.parquet      one row per item (item_id, file, positions, n_layers, d_model, ...)

Probe labels (family_id, value, candidates, source_line, target_idx, pair_id) come from
``items.parquet`` in the same directory when present, or from a sibling ``results.jsonl`` written by
E0 (``rc run score``). Position names are taken from each result row's ``positions`` map when available,
else ``pos_0`` .. ``pos_{P-1}``.

The packed form ``acts.npy`` + ``items.parquet`` + ``meta.json`` is still accepted (tests).

A second log_pass directory from a random-init model, with the same items, supplies the random-init control.

Probes, fitted at every (layer, position):

    value         multinomial logistic over the union of all candidate values
    digits        ridge regression on the decimal digits of the value
    source_line   multinomial logistic over the line that set the current value
    target        multinomial logistic over the index of the target among the item's candidates

Conditions, each scored by k-fold cross-validation grouped by family_id:

    task           the probe on the real activations
    shuffled       labels permuted across items before training and scoring
    control_task   Hewitt and Liang (2019) control: each token type at the position gets one random label
    random_init    the probe on random-init activations
    bow            bag of the visible tokens up to the position (layer independent, layer = -1)
    position_only  one-hot of the absolute token index of the position (layer independent, layer = -1)

Metrics: held-out log-loss in nats (summed over digits for the digit probe), accuracy (every digit right for the
digit probe), minimal-pair accuracy (the probe scores the item's own label above its partner's), MDL online codelength in bits
(Voita and Titov 2020, task and control_task only) and selectivity on task rows. ``selectivity_hl`` is task accuracy
minus control-task accuracy; ``selectivity`` subtracts each accuracy's own chance level first, so a control task
that is constant at a position does not make the site look unselective.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Annotated, Any, Literal, overload

import numpy as np
import pandas as pd
import typer
import yaml
from scipy import sparse

from rc.common.manifest import finish_manifest, write_manifest

PROBES = ("value", "digits", "source_line", "target")
CONDITIONS = ("task", "shuffled", "control_task", "random_init", "bow", "position_only")
ITEM_COLUMNS = ("item_id", "family_id", "value", "candidates", "source_line", "target_idx", "tokens", "token_index")
SCORE_COLUMNS = (
    "probe", "layer", "position", "condition", "n_items", "logloss", "chance_logloss", "acc", "chance_acc",
    "mp_acc", "n_pairs", "mdl_bits", "uniform_bits", "mdl_compression", "selectivity", "selectivity_hl",
)
SITE_FIELDS = ("selectivity", "selectivity_hl", "acc", "chance_acc", "mp_acc", "logloss", "mdl_compression")
MDL_FRACTIONS = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.0625, 0.125, 0.25, 0.5, 1.0)
PROB_FLOOR = 1e-3
VAR_FLOOR = 1e-2
MIN_RIDGE_ROWS = 3
LAYER_FREE = -1


@dataclass(frozen=True)
class ProbeConfig:
    """Settings for ``run_probes``. ``c`` is the inverse L2 strength of the logistic probes, ``alpha`` the ridge
    strength of the digit probe.

    Speed knobs (defaults preserve prior metrics): ``n_jobs`` parallelizes independent site fits via joblib;
    ``layers`` restricts which residual layers are scored (``None`` = every layer in the cache);
    ``control_repeats`` caps how many Hewitt–Liang control-label redraws are averaged (1 = one draw, same as before).
    """

    probes: tuple[str, ...] = PROBES
    n_folds: int = 5
    seed: int = 0
    c: float = 1.0
    alpha: float = 1.0
    max_iter: int = 1000
    top_k: int = 10
    n_jobs: int = -1
    layers: tuple[int, ...] | None = None
    control_repeats: int = 1
    warm_start: bool = True
    progress: bool = True
    resume_dir: str | None = None

    def __post_init__(self) -> None:
        unknown = set(self.probes) - set(PROBES)
        if unknown:
            raise ValueError(f"unknown probes {sorted(unknown)}; choose from {PROBES}")
        if self.control_repeats < 1:
            raise ValueError(f"control_repeats must be >= 1; got {self.control_repeats}")

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> ProbeConfig:
        """Build from a config mapping, ignoring keys that are not probe settings."""
        kwargs = {f.name: cfg[f.name] for f in fields(cls) if f.name in cfg}
        if "probes" in kwargs:
            kwargs["probes"] = tuple(kwargs["probes"])
        if "layers" in kwargs and kwargs["layers"] is not None:
            kwargs["layers"] = tuple(int(x) for x in kwargs["layers"])
        return cls(**kwargs)


@dataclass
class ProbeData:
    """Activations and item metadata from one log_pass, plus optional random-init activations for the same items."""

    acts: np.ndarray
    items: pd.DataFrame
    layers: list[int]
    positions: list[str]
    acts_random: np.ndarray | None = None

    def __post_init__(self) -> None:
        missing = [c for c in ITEM_COLUMNS if c not in self.items.columns]
        if missing:
            raise ValueError(f"items is missing columns {missing}")
        expected = (len(self.items), len(self.layers), len(self.positions))
        if self.acts.ndim != 4 or self.acts.shape[:3] != expected:
            raise ValueError(f"acts has shape {self.acts.shape}; expected {expected} + (d_model,)")
        if self.acts_random is not None and self.acts_random.shape[:3] != expected:
            raise ValueError(f"acts_random has shape {self.acts_random.shape}; expected {expected} + (d_model,)")
        if any(len(t) != len(self.positions) for t in self.items["token_index"]):
            raise ValueError("every token_index list must have one entry per position")


def _source_line_label(row: dict[str, Any]) -> int:
    """Line that set the current value.

    An explicit ``source_line`` is kept. Otherwise ``target_is_queried`` marks whether the
    update line wrote the queried record (1) or an earlier write still supplies the value (0).
    The previous fallback, the update token index, produced near-unique classes that
    family-grouped folds held out, so the probe scored about 0 against chance 0.0.
    """
    if row.get("source_line") is not None:
        return int(row["source_line"])
    if row.get("target_is_queried") is not None:
        return int(bool(row["target_is_queried"]))
    return int((row.get("positions") or {}).get("pos_update", 0) or 0)


def _items_from_results(results_path: Path, index: pd.DataFrame) -> pd.DataFrame:
    """Build the E1 items table from an E0 ``results.jsonl``, aligned to ``index`` order."""
    rows_by_id = {}
    with results_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows_by_id[row["item_id"]] = row
    out = []
    for item_id in index["item_id"].tolist():
        if item_id not in rows_by_id:
            raise ValueError(f"{results_path} has no row for cached item {item_id}")
        r = rows_by_id[item_id]
        rivals = r.get("rivals") or r.get("rivals_scored") or {}
        candidates = sorted({int(v) for v in rivals.values()})
        value = int(r["answer"])
        if value not in candidates:
            candidates = sorted(set(candidates) | {value})
        target_idx = candidates.index(value)
        pos_map = r.get("positions") or {}
        token_index = [int(pos_map[k]) for k in sorted(pos_map, key=lambda k: pos_map[k])] if pos_map else list(
            index.loc[index["item_id"] == item_id, "positions"].iloc[0]
        )
        out.append({
            "item_id": item_id,
            "family_id": r["family_id"],
            "value": value,
            "candidates": candidates,
            "source_line": _source_line_label(r),
            "target_is_queried": r.get("target_is_queried"),
            "target_idx": target_idx,
            "pair_id": r.get("pair_id"),
            "tokens": [],  # filled from the npz below when packing
            "token_index": token_index,
            "_pos_names": list(pos_map) if pos_map else None,
        })
    return pd.DataFrame(out)


def _pack_npz_cache(root: Path) -> tuple[np.ndarray, pd.DataFrame, list[int], list[str]]:
    """Stack ``resid`` from each ``*.npz.zst`` into (N, L, P, d) and join probe labels.

    Items can log different numbers of positions (notes vary). We keep the intersection of named
    positions across items when names are known, else the final two positions of every item.
    """
    from rc.run import cache as run_cache

    index = run_cache.read_index(root)
    if len(index) == 0:
        raise ValueError(f"{root} has no index.parquet")
    index = index.reset_index(drop=True)
    items_path = root / "items.parquet"
    results_path = root.parent / "results.jsonl"
    if items_path.exists():
        items = pd.read_parquet(items_path)
        by_id = {r["item_id"]: i for i, r in items.iterrows()}
        order = [by_id[i] for i in index["item_id"].tolist()]
        items = items.iloc[order].reset_index(drop=True)
    elif results_path.exists():
        items = _items_from_results(results_path, index)
    else:
        raise ValueError(f"{root}: need items.parquet or sibling results.jsonl for probe labels")

    loaded = []
    ids_list = index["item_id"].tolist()
    for i, item_id in enumerate(ids_list, start=1):
        loaded.append(run_cache.load_item(root, item_id))
        if i == 1 or i % 200 == 0 or i == len(ids_list):
            print(f"e1 probes: loaded cache {i}/{len(ids_list)}", flush=True)
    named_lists: list[list[str] | None] = []
    for i, arrays in enumerate(loaded):
        named = items.iloc[i]["_pos_names"] if "_pos_names" in items.columns else None
        if named is not None and len(named) == len(arrays["positions"]):
            named_lists.append(list(named))
        else:
            named_lists.append(None)
    if all(n is not None for n in named_lists):
        common = list(named_lists[0])  # type: ignore[arg-type]
        for n in named_lists[1:]:
            common = [p for p in common if p in n]  # type: ignore[operator]
        if not common:
            raise ValueError(f"{root}: no shared named positions across items")
        pos_names = common
        index_maps = [{name: k for k, name in enumerate(n)} for n in named_lists]  # type: ignore[arg-type]
        picks = [[im[name] for name in pos_names] for im in index_maps]
    else:
        pos_names = ["pos_read", "pos_pre_answer"]
        picks = [[max(0, len(a["positions"]) - 2), len(a["positions"]) - 1] for a in loaded]

    acts_list = []
    tokens = []
    token_index = []
    for arrays, pick in zip(loaded, picks, strict=True):
        resid = np.asarray(arrays["resid"], dtype=np.float32)  # (L, P, d)
        acts_list.append(resid[:, pick, :])
        tokens.append(np.asarray(arrays["ids"], dtype=np.int32).tolist())
        token_index.append([int(arrays["positions"][j]) for j in pick])
    items = items.drop(columns=[c for c in ("_pos_names",) if c in items.columns], errors="ignore")
    items["tokens"] = tokens
    items["token_index"] = token_index
    acts = np.stack(acts_list, axis=0)
    layers = list(range(acts.shape[1]))
    return acts, items, layers, pos_names


def load_cache(cache_dir: str | Path, random_cache_dir: str | Path | None = None) -> ProbeData:
    """Load a log_pass output directory (and optionally a random-init one with the same items) as ``ProbeData``."""
    root = Path(cache_dir)
    if (root / "acts.npy").exists() and (root / "items.parquet").exists() and (root / "meta.json").exists():
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        items = pd.read_parquet(root / "items.parquet")
        acts: np.ndarray = np.load(root / "acts.npy", mmap_mode="r")
        layers = [int(x) for x in meta["layers"]]
        positions = [str(x) for x in meta["positions"]]
    else:
        acts, items, layers, positions = _pack_npz_cache(root)

    acts_random = None
    if random_cache_dir is not None:
        rand = Path(random_cache_dir)
        if (rand / "acts.npy").exists():
            rand_ids = pd.read_parquet(rand / "items.parquet", columns=["item_id"])["item_id"].tolist()
            if rand_ids != items["item_id"].tolist():
                raise ValueError(f"{rand} does not hold the same items in the same order as {root}")
            acts_random = np.load(rand / "acts.npy", mmap_mode="r")
        else:
            acts_random, rand_items, _, _ = _pack_npz_cache(rand)
            if rand_items["item_id"].tolist() != items["item_id"].tolist():
                raise ValueError(f"{rand} does not hold the same items in the same order as {root}")
    return ProbeData(acts=acts, items=items, layers=layers, positions=positions, acts_random=acts_random)


def digits(values: Any, n_digits: int | None = None) -> np.ndarray:
    """Decimal digits of ``|value|``, least significant first, shape (n, n_digits)."""
    v = np.abs(np.asarray(values, dtype=np.int64))
    if n_digits is None:
        n_digits = max(1, len(str(int(v.max())))) if v.size else 1
    return np.stack([(v // 10**k) % 10 for k in range(n_digits)], axis=1)


def group_folds(family_ids: Any, n_folds: int, labels: Any | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train, test) index pairs for k-fold cross-validation that never splits a family across folds.

    When ``labels`` are given, families are stratified by their majority label so a held-out
    fold does not take every member of a class (the source_line failure mode).
    """
    from sklearn.model_selection import GroupKFold

    groups = np.asarray(family_ids)
    n_groups = len(np.unique(groups))
    if n_groups < n_folds:
        raise ValueError(f"{n_groups} families cannot fill {n_folds} folds")
    if labels is None:
        return list(GroupKFold(n_splits=n_folds).split(np.zeros(len(groups)), groups=groups))

    labels = np.asarray(labels)
    families = list(dict.fromkeys(groups.tolist()))
    majority: dict[Any, Any] = {}
    sizes: dict[Any, int] = {}
    for fam in families:
        mask = groups == fam
        sizes[fam] = int(mask.sum())
        vals, counts = np.unique(labels[mask], return_counts=True)
        majority[fam] = vals[int(np.argmax(counts))]
    fold_of: dict[Any, int] = {}
    fold_size = [0] * n_folds
    fold_label: list[dict[Any, int]] = [{} for _ in range(n_folds)]
    for fam in sorted(families, key=lambda f: (-sizes[f], str(f))):
        lab = majority[fam]
        best = min(
            range(n_folds),
            key=lambda i: (fold_label[i].get(lab, 0), fold_size[i], i),
        )
        fold_of[fam] = best
        fold_size[best] += sizes[fam]
        fold_label[best][lab] = fold_label[best].get(lab, 0) + sizes[fam]
    folds = []
    assigned = np.array([fold_of[g] for g in groups])
    for i in range(n_folds):
        te = np.flatnonzero(assigned == i)
        tr = np.flatnonzero(assigned != i)
        if len(te) == 0 or len(tr) == 0:
            return list(GroupKFold(n_splits=n_folds).split(np.zeros(len(groups)), groups=groups))
        folds.append((tr, te))
    return folds


def minimal_pairs(items: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Ordered index pairs (i, j), i != j, of items that share a non-null pair_id."""
    groups: dict[Any, list[int]] = {}
    if "pair_id" in items.columns:
        for i, pid in enumerate(items["pair_id"]):
            if pd.notna(pid):
                groups.setdefault(pid, []).append(i)
    pairs = np.array([(i, j) for g in groups.values() for i in g for j in g if i != j], dtype=np.int64)
    pairs = pairs.reshape(-1, 2)
    return pairs[:, 0], pairs[:, 1]


def _standardize(x_tr: Any, x_te: Any) -> tuple[Any, Any]:
    if sparse.issparse(x_tr):
        return x_tr, x_te
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return (x_tr - mu) / sd, (x_te - mu) / sd


def _smooth(p: np.ndarray) -> np.ndarray:
    return (1 - PROB_FLOOR) * p + PROB_FLOOR / p.shape[-1]


class _Classifier:
    """Multinomial logistic probe over class indices 0..n_classes-1. Predictions are (n, n_classes) probabilities,
    mixed with a small uniform floor so classes absent from a training fold keep a finite log-loss.

    ``return_warm`` / ``warm`` mirror the digit head's signature so MDL can optionally warm-start across nested
    blocks when the class set is unchanged (L-BFGS continues from the prior coefficients).
    """

    def __init__(self, n_classes: int, c: float, max_iter: int) -> None:
        self.n_classes, self.c, self.max_iter = n_classes, c, max_iter

    @overload
    def fit_predict(
        self, x_tr: Any, y_tr: np.ndarray, x_te: Any, *, warm: Any | None = None, return_warm: Literal[False] = False,
    ) -> np.ndarray: ...

    @overload
    def fit_predict(
        self, x_tr: Any, y_tr: np.ndarray, x_te: Any, *, warm: Any | None = None, return_warm: Literal[True],
    ) -> tuple[np.ndarray, Any]: ...

    def fit_predict(
        self,
        x_tr: Any,
        y_tr: np.ndarray,
        x_te: Any,
        *,
        warm: Any | None = None,
        return_warm: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, Any]:
        from sklearn.linear_model import LogisticRegression

        proba = np.zeros((x_te.shape[0], self.n_classes))
        present = np.unique(y_tr)
        new_warm: Any = None
        if len(present) == 1:
            proba[:, present[0]] = 1.0
        else:
            x_tr, x_te = _standardize(x_tr, x_te)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="The number of unique classes", category=UserWarning)
                warnings.filterwarnings("ignore", category=UserWarning)  # lbfgs iteration cap
                model = LogisticRegression(C=self.c, max_iter=self.max_iter, warm_start=False)
                if (
                    warm is not None
                    and getattr(warm, "classes_", None) is not None
                    and np.array_equal(warm.classes_, present)
                ):
                    model.warm_start = True
                    model.classes_ = warm.classes_
                    model.coef_ = np.array(warm.coef_, copy=True)
                    model.intercept_ = np.array(warm.intercept_, copy=True)
                model.fit(x_tr, y_tr)
            proba[:, model.classes_] = model.predict_proba(x_te)
            new_warm = model
        out = _smooth(proba)
        return (out, new_warm) if return_warm else out

    def chance(self, y_tr: np.ndarray, n_te: int) -> np.ndarray:
        freq = np.bincount(y_tr, minlength=self.n_classes) / len(y_tr)
        return np.tile(_smooth(freq), (n_te, 1))

    def nll(self, pred: np.ndarray, y: np.ndarray) -> np.ndarray:
        return -np.log(pred[np.arange(len(y)), y])

    def correct(self, pred: np.ndarray, y: np.ndarray) -> np.ndarray:
        return pred.argmax(axis=1) == y

    def margin(self, pred: np.ndarray, y_own: np.ndarray, y_other: np.ndarray) -> np.ndarray:
        rows = np.arange(len(y_own))
        return np.log(pred[rows, y_own]) - np.log(pred[rows, y_other])

    def uniform_nats(self, n: int) -> float:
        return n * math.log(self.n_classes)


def _ridge_closed_form(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Ridge with intercept via the normal equations; LOO residual MSE per target column.

    Matches ``RidgeCV(alphas=[alpha], store_cv_results=True)`` predictions and LOO MSE (augmented design,
    no penalty on the intercept).
    """
    y = np.asarray(y_tr, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    x = np.asarray(x_tr, dtype=np.float64)
    x_te = np.asarray(x_te, dtype=np.float64)
    n, d = x.shape
    xa = np.c_[np.ones(n), x]
    g = xa.T @ xa
    pen = np.concatenate([[0.0], np.full(d, float(alpha))])
    g.flat[:: d + 2] += pen
    coef = np.linalg.solve(g, xa.T @ y)  # (d+1, k)
    pred_tr = xa @ coef
    # Hat diagonal via triangular solve to avoid forming inv(G) explicitly when possible.
    # For moderate d (≤ a few thousand) inv is fine and matches RidgeCV LOO bit-for-bit.
    inv = np.linalg.inv(g)
    hat = np.sum((xa @ inv) * xa, axis=1)
    # Guard against perfect leverage when n is tiny.
    denom = np.maximum(1.0 - hat, 1e-12)
    loo_mse = (((y - pred_tr) / denom[:, None]) ** 2).mean(axis=0)
    pred_te = np.c_[np.ones(x_te.shape[0]), x_te] @ coef
    return pred_te, loo_mse


class _DigitRegressor:
    """Ridge probe on the digit matrix. Each predicted digit is turned into a distribution over 0..9 by a Gaussian
    centred on the prediction, with the leave-one-out residual variance of the training fold, so log-loss and MDL
    are scored on the same discrete footing as the classifiers. Predictions are (n, n_digits, 10) probabilities.

    Fits use a closed-form ridge solve (same solution as ``Ridge(alpha=alpha)`` / single-alpha ``RidgeCV``).
    """

    def __init__(self, n_digits: int, alpha: float) -> None:
        self.n_digits, self.alpha = n_digits, alpha

    @overload
    def fit_predict(
        self, x_tr: Any, y_tr: np.ndarray, x_te: Any, *, warm: Any | None = None, return_warm: Literal[False] = False,
    ) -> np.ndarray: ...

    @overload
    def fit_predict(
        self, x_tr: Any, y_tr: np.ndarray, x_te: Any, *, warm: Any | None = None, return_warm: Literal[True],
    ) -> tuple[np.ndarray, Any]: ...

    def fit_predict(
        self,
        x_tr: Any,
        y_tr: np.ndarray,
        x_te: Any,
        *,
        warm: Any | None = None,
        return_warm: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, Any]:
        del warm  # ridge has a closed form; no iterative warm-start
        if x_tr.shape[0] < MIN_RIDGE_ROWS:
            out = np.full((x_te.shape[0], self.n_digits, 10), 0.1)
            return (out, None) if return_warm else out
        x_tr, x_te = _standardize(x_tr, x_te)
        y64 = y_tr.astype(np.float64)
        if sparse.issparse(x_tr):
            # Bag-of-tokens baselines stay sparse; closed-form expects dense.
            from sklearn.linear_model import RidgeCV

            model = RidgeCV(alphas=[self.alpha], store_cv_results=True).fit(x_tr, y64)
            loo_mse = model.cv_results_.reshape(len(y_tr), self.n_digits).mean(axis=0)
            mean = model.predict(x_te).reshape(x_te.shape[0], self.n_digits)
        else:
            mean, loo_mse = _ridge_closed_form(x_tr, y64, x_te, self.alpha)
            mean = mean.reshape(x_te.shape[0], self.n_digits)
        out = self._discretise(mean, np.maximum(loo_mse, VAR_FLOOR))
        return (out, None) if return_warm else out

    def chance(self, y_tr: np.ndarray, n_te: int) -> np.ndarray:
        freq = np.stack([np.bincount(y_tr[:, k], minlength=10) for k in range(self.n_digits)]) / len(y_tr)
        return np.broadcast_to(_smooth(freq), (n_te, self.n_digits, 10))

    @staticmethod
    def _discretise(mean: np.ndarray, var: np.ndarray) -> np.ndarray:
        logits = -((np.arange(10) - mean[..., None]) ** 2) / (2 * var[None, :, None])
        p = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return _smooth(p / p.sum(axis=-1, keepdims=True))

    def _logp(self, pred: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.log(np.take_along_axis(pred, y[..., None], axis=-1)[..., 0]).sum(axis=1)

    def nll(self, pred: np.ndarray, y: np.ndarray) -> np.ndarray:
        return -self._logp(pred, y)

    def correct(self, pred: np.ndarray, y: np.ndarray) -> np.ndarray:
        # Mean per-digit accuracy: requiring every digit right hides partial digit recovery.
        return (pred.argmax(axis=-1) == y).mean(axis=1)

    def margin(self, pred: np.ndarray, y_own: np.ndarray, y_other: np.ndarray) -> np.ndarray:
        return self._logp(pred, y_own) - self._logp(pred, y_other)

    def uniform_nats(self, n: int) -> float:
        return n * self.n_digits * math.log(10)


_Head = _Classifier | _DigitRegressor


def _task(probe: str, items: pd.DataFrame, cfg: ProbeConfig) -> tuple[_Head, np.ndarray]:
    """The probe head and its labels (class indices, or the digit matrix for the digit probe)."""
    if probe == "digits":
        y = digits(items["value"])
        return _DigitRegressor(y.shape[1], cfg.alpha), y
    if probe == "value":
        values = items["value"].to_numpy(dtype=np.int64)
        pool = [values] + [np.asarray(c, dtype=np.int64) for c in items["candidates"]]
        classes = np.unique(np.concatenate(pool))
        return _Classifier(len(classes), cfg.c, cfg.max_iter), np.searchsorted(classes, values)
    column = {"source_line": "source_line", "target": "target_idx"}[probe]
    classes, y = np.unique(items[column].to_numpy(), return_inverse=True)
    return _Classifier(len(classes), cfg.c, cfg.max_iter), y


def _control_labels(y: np.ndarray, types: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Hewitt and Liang control task with item-level labels.

    Each item gets one label drawn from the empirical label distribution. Item-level labels
    stay near chance when a position's token type is constant, which otherwise makes the
    control score 1.0 and leaves selectivity uninterpretable.
    """
    del types
    return y[rng.integers(0, len(y), size=len(y))]


def _family_order(family_ids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Item order for MDL: families in random order, each family's items contiguous."""
    return np.concatenate([np.flatnonzero(family_ids == f) for f in rng.permutation(np.unique(family_ids))])


def _bag_of_tokens(tokens: list[np.ndarray], cutoffs: np.ndarray) -> sparse.csr_matrix:
    visible = [t[: c + 1] for t, c in zip(tokens, cutoffs)]
    vocab, cols = np.unique(np.concatenate(visible), return_inverse=True)
    rows = np.repeat(np.arange(len(visible)), [len(v) for v in visible])
    counts = sparse.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(visible), len(vocab)))
    counts.sum_duplicates()
    return counts


def _one_hot(index: np.ndarray) -> np.ndarray:
    _, inverse = np.unique(index, return_inverse=True)
    return np.eye(int(inverse.max()) + 1)[inverse]


def _out_of_fold(head: _Head, x: Any, y: np.ndarray, folds: list) -> tuple[np.ndarray, np.ndarray]:
    """Held-out probe predictions and held-out chance predictions, filled fold by fold."""
    pred: np.ndarray | None = None
    chance: np.ndarray | None = None
    for tr, te in folds:
        p, c = head.fit_predict(x[tr], y[tr], x[te]), head.chance(y[tr], len(te))
        if pred is None or chance is None:
            pred, chance = np.empty((len(y),) + p.shape[1:]), np.empty((len(y),) + c.shape[1:])
        pred[te], chance[te] = p, c
    assert pred is not None and chance is not None
    return pred, chance


def _online_codelength(head: _Head, x: Any, y: np.ndarray, order: np.ndarray, *, warm_start: bool = True) -> float:
    """Online codelength in bits: the first block is sent with the uniform code, every later block with a probe
    trained on all earlier blocks. When ``warm_start`` is true, logistic probes continue L-BFGS from the previous
    block's coefficients (nested training sets); ridge is closed-form and ignores warm state."""
    n = len(order)
    cuts = sorted({min(n, max(1, round(f * n))) for f in MDL_FRACTIONS})
    nats = head.uniform_nats(cuts[0])
    warm: Any = None
    for start, stop in zip(cuts[:-1], cuts[1:]):
        seen, block = order[:start], order[start:stop]
        if warm_start:
            pred, warm = head.fit_predict(x[seen], y[seen], x[block], warm=warm, return_warm=True)
        else:
            pred = head.fit_predict(x[seen], y[seen], x[block])
        nats += float(head.nll(pred, y[block]).sum())
    return nats / math.log(2)


def _metrics(
    head: _Head, x: Any, y: np.ndarray, folds: list, pairs: tuple[np.ndarray, np.ndarray],
    order: np.ndarray | None = None, *, warm_start: bool = True,
) -> dict[str, float]:
    pred, chance = _out_of_fold(head, x, y, folds)
    own, other = pairs
    if len(own):
        differs = (y[own] != y[other]).reshape(len(own), -1).any(axis=1)
        own, other = own[differs], other[differs]
        margin = head.margin(pred[own], y[own], y[other]) if len(own) else np.asarray([])
        mp_acc = float(np.mean((margin > 0) + 0.5 * (margin == 0))) if len(own) else float("nan")
    else:
        mp_acc = float("nan")
    row = {
        "n_items": len(y),
        "logloss": float(head.nll(pred, y).mean()),
        "chance_logloss": float(head.nll(chance, y).mean()),
        "acc": float(head.correct(pred, y).mean()),
        "chance_acc": float(head.correct(chance, y).mean()),
        "mp_acc": mp_acc,
        "n_pairs": int(len(own)),
    }
    if order is not None:
        bits = _online_codelength(head, x, y, order, warm_start=warm_start)
        uniform = head.uniform_nats(len(y)) / math.log(2)
        row.update(mdl_bits=bits, uniform_bits=uniform, mdl_compression=uniform / bits)
    return row


def _average_metric_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    """Mean of numeric metric fields across Hewitt–Liang control repeats."""
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float)) and k != "n_items"]
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out["n_items"] = rows[0]["n_items"]
    if "n_pairs" in rows[0]:
        out["n_pairs"] = int(rows[0]["n_pairs"])
    return out


def _score_position_bundle(
    probe: str,
    position: str,
    p: int,
    head: _Head,
    y: np.ndarray,
    y_shuffled: np.ndarray,
    tokens: list[np.ndarray],
    cut: np.ndarray,
    types: np.ndarray,
    folds: list,
    pairs: tuple[np.ndarray, np.ndarray],
    order: np.ndarray,
    layer_acts: list[tuple[int, np.ndarray, np.ndarray | None]],
    cfg: ProbeConfig,
    probe_k: int,
) -> list[dict[str, Any]]:
    """Score bow / position_only and every configured layer at one (probe, position)."""
    rows: list[dict[str, Any]] = []
    free = {"probe": probe, "layer": LAYER_FREE, "position": position}
    rows.append({**free, "condition": "bow", **_metrics(head, _bag_of_tokens(tokens, cut), y, folds, pairs)})
    rows.append({**free, "condition": "position_only", **_metrics(head, _one_hot(cut), y, folds, pairs)})
    for layer, x, x_rand in layer_acts:
        rows.extend(_score_one_layer(
            probe, position, p, head, y, y_shuffled, types, folds, pairs, order, layer, x, x_rand, cfg, probe_k,
        ))
    return rows


def _score_one_layer(
    probe: str,
    position: str,
    p: int,
    head: _Head,
    y: np.ndarray,
    y_shuffled: np.ndarray,
    types: np.ndarray,
    folds: list,
    pairs: tuple[np.ndarray, np.ndarray],
    order: np.ndarray,
    layer: int,
    x: np.ndarray,
    x_rand: np.ndarray | None,
    cfg: ProbeConfig,
    probe_k: int,
) -> list[dict[str, Any]]:
    """Score task / shuffled / control (/ random_init) at one (probe, layer, position)."""
    ws = cfg.warm_start
    rows: list[dict[str, Any]] = []
    site = {"probe": probe, "layer": layer, "position": position}
    task = _metrics(head, x, y, folds, pairs, order, warm_start=ws)
    control_rows = []
    for rep in range(cfg.control_repeats):
        rng = (
            np.random.default_rng((cfg.seed, probe_k, p))
            if cfg.control_repeats == 1
            else np.random.default_rng((cfg.seed, probe_k, p, rep))
        )
        y_control = _control_labels(y, types, rng)
        control_rows.append(_metrics(head, x, y_control, folds, pairs, order, warm_start=ws))
    control = control_rows[0] if len(control_rows) == 1 else _average_metric_rows(control_rows)
    task["selectivity_hl"] = task["acc"] - control["acc"]
    task["selectivity"] = (task["acc"] - task["chance_acc"]) - (control["acc"] - control["chance_acc"])
    rows.append({**site, "condition": "task", **task})
    rows.append({**site, "condition": "shuffled", **_metrics(head, x, y_shuffled, folds, pairs)})
    rows.append({**site, "condition": "control_task", **control})
    if x_rand is not None:
        rows.append({**site, "condition": "random_init", **_metrics(head, x_rand, y, folds, pairs)})
    return rows


def _score_baselines(
    probe: str, position: str, head: _Head, y: np.ndarray, tokens: list, cut: np.ndarray,
    folds: list, pairs: tuple[np.ndarray, np.ndarray],
) -> list[dict[str, Any]]:
    free = {"probe": probe, "layer": LAYER_FREE, "position": position}
    return [
        {**free, "condition": "bow", **_metrics(head, _bag_of_tokens(tokens, cut), y, folds, pairs)},
        {**free, "condition": "position_only", **_metrics(head, _one_hot(cut), y, folds, pairs)},
    ]


def resolve_n_jobs(n_jobs: int | None) -> int:
    """Worker count. ``1`` is serial; any other value uses that many workers, and ``<= 0`` uses every core."""
    cpus = os.cpu_count() or 1
    if n_jobs == 1:
        return 1
    if n_jobs is None or int(n_jobs) <= 0:
        return max(1, cpus)
    return max(1, int(n_jobs))


def estimate_wall_seconds(
    n_items: int,
    n_layers: int,
    n_positions: int,
    n_probes: int,
    n_workers: int,
    *,
    has_random: bool = False,
) -> dict[str, float]:
    """Rough wall-time estimate from measured fit costs at E1 scale (N≈3000, d≈2560)."""
    # Per-fit seconds with one BLAS thread, scaled mildly with item count.
    scale = max(n_items, 1) / 3000.0
    per_fit = {
        "value": 0.90 * scale,
        "digits": 1.10 * scale,
        "source_line": 0.28 * scale,
        "target": 0.22 * scale,
    }
    fits_per_layer = 5 + 10 + 5 + 5 + 10 + (15 if has_random else 0)  # task+MDL, shuffled, control+MDL
    fits_per_bundle = 10 + n_layers * fits_per_layer
    serial = 0.0
    names = list(PROBES) if n_probes == len(PROBES) else list(PROBES)[:n_probes]
    for name in names:
        serial += n_positions * fits_per_bundle * per_fit.get(name, 0.5 * scale)
    load = n_items * 0.03
    workers = max(1, n_workers)
    wall = load + serial / workers * 1.25
    return {"serial_seconds": serial, "load_seconds": load, "wall_seconds": wall, "n_workers": float(workers)}


_E1_SHARE: dict[str, Any] = {}


def _e1_worker_init(share_dir: str) -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    _E1_SHARE["acts"] = np.load(Path(share_dir) / "acts.npy", mmap_mode="r")
    rand_path = Path(share_dir) / "acts_random.npy"
    _E1_SHARE["acts_random"] = np.load(rand_path, mmap_mode="r") if rand_path.is_file() else None
    _E1_SHARE["layer_to_idx"] = json.loads((Path(share_dir) / "layer_to_idx.json").read_text(encoding="utf-8"))


def _e1_worker_bundle(spec: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    head = spec["head"]
    if spec["kind"] == "base":
        rows = _score_baselines(
            spec["probe"], spec["position"], head, spec["y"], spec["tokens"], spec["cut"], spec["folds"], spec["pairs"],
        )
        return spec["key"], rows
    acts = _E1_SHARE["acts"]
    acts_random = _E1_SHARE.get("acts_random")
    layer_to_idx = {int(k): int(v) for k, v in _E1_SHARE["layer_to_idx"].items()}
    p = int(spec["p"])
    layer = int(spec["layer"])
    li = layer_to_idx[layer]
    x = np.asarray(acts[:, li, p, :], dtype=np.float64)
    x_rand = np.asarray(acts_random[:, li, p, :], dtype=np.float64) if acts_random is not None else None
    rows = _score_one_layer(
        spec["probe"], spec["position"], p, head, spec["y"], spec["y_shuffled"], spec["types"],
        spec["folds"], spec["pairs"], spec["order"], layer, x, x_rand, spec["cfg"], spec["k"],
    )
    return spec["key"], rows


def _bundle_key(probe: str, position: str) -> str:
    safe_pos = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(position))
    return f"{probe}__{safe_pos}"


def _write_partial(resume_dir: Path, key: str, rows: list[dict[str, Any]]) -> None:
    resume_dir.mkdir(parents=True, exist_ok=True)
    path = resume_dir / f"{key}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rows, default=str), encoding="utf-8")
    tmp.replace(path)


def _read_partial(resume_dir: Path, key: str) -> list[dict[str, Any]] | None:
    path = resume_dir / f"{key}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def run_probes(data: ProbeData, cfg: ProbeConfig | None = None) -> pd.DataFrame:
    """Score every probe under every condition at every (layer, position). One row per (probe, layer, position,
    condition); layer-independent baselines have layer = -1.

    Independent (probe, position) bundles run in a process pool when ``cfg.n_jobs != 1``.
    Negative ``n_jobs`` uses every CPU core. Completed bundles are written under ``cfg.resume_dir``
    and skipped on a later call.
    """
    cfg = cfg or ProbeConfig()
    workers = resolve_n_jobs(cfg.n_jobs)
    if workers != 1:
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(var, "1")
    items = data.items.reset_index(drop=True)
    family_ids = items["family_id"].to_numpy()
    pairs = minimal_pairs(items)
    order = _family_order(family_ids, np.random.default_rng(cfg.seed))
    tokens = [np.asarray(t, dtype=np.int64) for t in items["tokens"]]
    token_index = np.array([np.asarray(t, dtype=np.int64) for t in items["token_index"]]).reshape(len(items), -1)

    layer_ids = list(data.layers) if cfg.layers is None else [int(L) for L in cfg.layers]
    unknown = sorted(set(layer_ids) - set(data.layers))
    if unknown:
        raise ValueError(f"cfg.layers {unknown} not in cache layers {data.layers}")
    layer_to_idx = {int(L): i for i, L in enumerate(data.layers)}

    jobs: list[dict[str, Any]] = []
    order_keys: list[str] = []
    for probe in cfg.probes:
        k = PROBES.index(probe)
        head, y = _task(probe, items, cfg)
        y_shuffled = y[np.random.default_rng((cfg.seed, k)).permutation(len(y))]
        fold_labels = y if y.ndim == 1 else y[:, 0]
        folds = group_folds(family_ids, cfg.n_folds, labels=fold_labels)
        for p, position in enumerate(data.positions):
            cut = token_index[:, p]
            types = np.array([t[c] for t, c in zip(tokens, cut)])
            base_key = _bundle_key(probe, position) + "__base"
            jobs.append({
                "key": base_key, "kind": "base", "probe": probe, "position": position, "p": p,
                "head": head, "y": y, "tokens": tokens, "cut": cut, "folds": folds, "pairs": pairs,
            })
            order_keys.append(base_key)
            for layer in layer_ids:
                key = _bundle_key(probe, position) + f"__L{int(layer)}"
                jobs.append({
                    "key": key, "kind": "layer", "probe": probe, "position": position, "p": p,
                    "head": head, "y": y, "y_shuffled": y_shuffled, "types": types, "folds": folds,
                    "pairs": pairs, "order": order, "layer": int(layer), "cfg": cfg, "k": k,
                })
                order_keys.append(key)

    resume_dir = Path(cfg.resume_dir) if cfg.resume_dir else None
    done_rows: dict[str, list[dict[str, Any]]] = {}
    pending_idx: list[int] = []
    for i, job in enumerate(jobs):
        cached = _read_partial(resume_dir, job["key"]) if resume_dir is not None else None
        if cached is not None:
            done_rows[job["key"]] = cached
        else:
            pending_idx.append(i)

    est = estimate_wall_seconds(
        len(items), len(layer_ids), len(data.positions), len(cfg.probes), workers,
        has_random=data.acts_random is not None,
    )
    n_bundles = len(cfg.probes) * len(data.positions)
    if cfg.progress:
        print(
            f"e1 probes: {len(items)} items, {len(layer_ids)} layers, {len(data.positions)} positions, "
            f"{n_bundles} bundles / {len(jobs)} units, workers={workers}, resume_done={len(done_rows)}, "
            f"expected wall ~{est['wall_seconds'] / 60:.1f} min",
            flush=True,
        )

    t0 = time.perf_counter()
    finished = len(done_rows)
    already = len(done_rows)

    def _report(key: str) -> None:
        nonlocal finished
        finished += 1
        if not cfg.progress:
            return
        elapsed = time.perf_counter() - t0
        rate = max(finished - already, 1) / max(elapsed, 1e-6)
        left = len(jobs) - finished
        eta = left / rate if rate else 0.0
        print(
            f"e1 probes: {finished}/{len(jobs)} bundles done ({key}) "
            f"elapsed {elapsed:.1f}s eta {eta:.1f}s",
            flush=True,
        )

    def _run_serial(i: int) -> list[dict[str, Any]]:
        job = jobs[i]
        if job["kind"] == "base":
            return _score_baselines(
                job["probe"], job["position"], job["head"], job["y"], job["tokens"], job["cut"],
                job["folds"], job["pairs"],
            )
        layer = int(job["layer"])
        li = layer_to_idx[layer]
        p = int(job["p"])
        x = np.asarray(data.acts[:, li, p, :], dtype=np.float64)
        x_rand = (
            np.asarray(data.acts_random[:, li, p, :], dtype=np.float64)
            if data.acts_random is not None else None
        )
        return _score_one_layer(
            job["probe"], job["position"], p, job["head"], job["y"], job["y_shuffled"], job["types"],
            job["folds"], job["pairs"], job["order"], layer, x, x_rand, job["cfg"], job["k"],
        )

    if workers == 1 or len(pending_idx) <= 1:
        for i in pending_idx:
            key = jobs[i]["key"]
            rows_i = _run_serial(i)
            done_rows[key] = rows_i
            if resume_dir is not None:
                _write_partial(resume_dir, key, rows_i)
            _report(key)
    elif pending_idx:
        workers = min(workers, len(pending_idx))
        with tempfile.TemporaryDirectory(prefix="e1_share_") as share:
            share_dir = Path(share)
            np.save(share_dir / "acts.npy", np.asarray(data.acts, dtype=np.float32))
            if data.acts_random is not None:
                np.save(share_dir / "acts_random.npy", np.asarray(data.acts_random, dtype=np.float32))
            (share_dir / "layer_to_idx.json").write_text(
                json.dumps({str(lk): int(v) for lk, v in layer_to_idx.items()}), encoding="utf-8",
            )
            with ProcessPoolExecutor(
                max_workers=workers, initializer=_e1_worker_init, initargs=(str(share_dir),),
            ) as pool:
                futs = {pool.submit(_e1_worker_bundle, jobs[i]): jobs[i]["key"] for i in pending_idx}
                for fut in as_completed(futs):
                    key, rows_i = fut.result()
                    done_rows[key] = rows_i
                    if resume_dir is not None:
                        _write_partial(resume_dir, key, rows_i)
                    _report(key)

    rows = [row for key in order_keys for row in done_rows[key]]
    frame = pd.DataFrame(rows).reindex(columns=list(SCORE_COLUMNS))
    return _attach_bow_gain(frame)


def _attach_bow_gain(scores: pd.DataFrame) -> pd.DataFrame:
    """Task accuracy minus the bag-of-tokens accuracy at the same probe and position."""
    if scores.empty:
        scores["gain_bow"] = []
        return scores
    bow = scores[scores["condition"] == "bow"][["probe", "position", "acc"]].rename(columns={"acc": "bow_acc"})
    merged = scores.merge(bow, on=["probe", "position"], how="left")
    gain = merged["acc"] - merged["bow_acc"]
    merged["gain_bow"] = np.where(merged["condition"] == "task", gain, np.nan)
    return merged.drop(columns=["bow_acc"])


def random_init_surrogate(acts: np.ndarray, seed: int = 0) -> np.ndarray:
    """Seeded noise with the same shape and per-layer scale, used when no random-init cache exists."""
    rng = np.random.default_rng(seed)
    scale = np.std(acts, axis=(0, 2, 3), keepdims=True)
    scale = np.where(scale < 1e-6, 1.0, scale)
    return rng.normal(size=acts.shape).astype(np.float32) * scale.astype(np.float32)


def find_random_cache(cache_dir: str | Path, configured: str | Path | None = None) -> Path | None:
    """Random-init cache from the config, else a sibling directory used by default."""
    if configured:
        path = Path(configured)
        if path.exists():
            return path
    root = Path(cache_dir)
    for cand in (root.parent / "cache_random", root.parent / "random", Path(str(root) + "_random"), root / "random"):
        if cand.exists():
            return cand
    return None


def candidate_sites(scores: pd.DataFrame, top_k: int = 10) -> dict[str, Any]:
    """The top_k (layer, position) sites per probe, ranked by selectivity on task rows (ties keep layer order)."""
    task = scores[scores["condition"] == "task"]
    sites: dict[str, list[dict[str, Any]]] = {}
    for probe, df in task.groupby("probe", sort=False):
        top = df.sort_values("selectivity", ascending=False, kind="stable").head(top_k)
        sites[str(probe)] = [
            {"layer": int(r["layer"]), "position": str(r["position"]), **{f: float(r[f]) for f in SITE_FIELDS}}
            for _, r in top.iterrows()
        ]
    return {"rank_by": "selectivity", "top_k": top_k, "sites": sites}


def write_outputs(scores: pd.DataFrame, out_dir: str | Path, top_k: int = 10) -> tuple[Path, Path]:
    """Write ``scores.parquet`` (every score) and ``candidate_sites.yaml`` (top_k per probe) under out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    parquet, sites = out / "scores.parquet", out / "candidate_sites.yaml"
    scores.to_parquet(parquet, index=False)
    sites.write_text(yaml.safe_dump(candidate_sites(scores, top_k), sort_keys=False), encoding="utf-8")
    return parquet, sites


app = typer.Typer(no_args_is_help=True, help="Experiment E1: offline probes on cached activations.")


@app.command("probes")
def probes_command(
    config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False, help="YAML config file.")],
    out: Annotated[Path, typer.Option("--out", file_okay=False, help="Output directory (manifest.json goes here).")],
) -> None:
    """Fit every probe and control on a log_pass cache; write scores.parquet and candidate_sites.yaml.

    Config keys: cache_dir (required), random_cache_dir, seed, n_folds, c, alpha, max_iter, probes, top_k,
    n_jobs (-1 or any value <= 0 = all CPUs), layers (optional subset), control_repeats (Hewitt–Liang redraws, default 1),
    warm_start (MDL logistic warm-start, default true). Partial bundle scores under ``<out>/partial`` resume.
    """
    from rc.common.config import config_hash
    from rc.common.seeds import set_all

    cfg = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    if "cache_dir" not in cfg:
        raise typer.BadParameter(f"{config} must set cache_dir")
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("config_sha256") != config_hash(cfg):
            raise typer.BadParameter(f"{manifest_path} config hash differs; refuse to resume")
        if (out / "scores.parquet").is_file() and existing.get("end_utc"):
            typer.echo(f"e1 probes: resume skip; scores.parquet already present in {out}")
            return
        manifest = manifest_path
        typer.echo(f"e1 probes: resume {manifest}")
    else:
        manifest = write_manifest(out, cfg)
        typer.echo(f"manifest: {manifest}")
    probe_cfg = ProbeConfig.from_dict({**cfg, "resume_dir": str(out / "partial"), "progress": True})
    set_all(probe_cfg.seed)
    typer.echo(
        f"e1 probes: loading {cfg['cache_dir']} workers={resolve_n_jobs(probe_cfg.n_jobs)} "
        f"(n_jobs={probe_cfg.n_jobs})"
    )
    random_dir = find_random_cache(cfg["cache_dir"], cfg.get("random_cache_dir"))
    data = load_cache(cfg["cache_dir"], random_dir)
    random_status = "cache" if data.acts_random is not None else "surrogate"
    if data.acts_random is None:
        data.acts_random = random_init_surrogate(np.asarray(data.acts), seed=probe_cfg.seed)
    manifest_doc = json.loads(Path(manifest).read_text(encoding="utf-8"))
    manifest_doc["random_init"] = {
        "status": random_status,
        "source": str(random_dir) if random_dir is not None else "seeded_gaussian",
    }
    Path(manifest).write_text(json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    scores = run_probes(data, probe_cfg)
    for path in write_outputs(scores, out, probe_cfg.top_k):
        typer.echo(f"wrote {path}")
    finish_manifest(manifest)
