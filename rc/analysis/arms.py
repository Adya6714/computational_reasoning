"""Method 1 of E5 attribution: restricted-arm recovery as a share of the FULL arm's gain.

Design (docs/design_v1.1.md, "Three converging methods", method 1): the share of the full BIND
gain recovered by each module-restricted BIND arm, minus its NEUTRAL twin. Groups are QK, OV, MLP
and other, the same four groups ``rc.exp.e5_attrib`` uses for method 2.

For restricted group g at paired seed s:

    gain(g, s) = recovery(BIND, g, s) - recovery(NEUTRAL, g, s)
    gain(FULL, s) = recovery(BIND, FULL, s) - recovery(NEUTRAL, FULL, s)

``recovery`` is cue-free accuracy on stale-note trials. Scores come from program execution (the
scorer's ``correct`` flag, or a ``recovery`` field already computed that way). This module does not
load a model and does not call an LLM.

The reported share is the ratio of mean gains on the seeds where both the restricted arm and FULL
have a BIND/NEUTRAL pair. ``paired_seed_ci`` supplies the t interval for the gain (BIND minus
NEUTRAL) and for the per-seed shares. Trainable-parameter counts are compared with FULL; the
runbook match tolerance is 5%.

Agreement compares method 1's top group with method 2's top group on the final BIND-FULL
checkpoints in an ``rc e5 attrib`` summary (largest mean Shapley share). The verdict is ``agree``
or ``disagree``. A tie, or a missing side, is ``incomplete`` when neither side names a group and
``disagree`` when only one side does. This report does not credit a component: the design credits
one only when at least two of the three methods name it and toy track T has passed, and method 3
is outside this module.
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from rc.analysis.sealed import SEALED_DIR
from rc.analysis.stats import paired_seed_ci
from rc.common.manifest import finish_manifest, write_manifest

GROUPS = ("QK", "OV", "MLP", "other")
RESTRICTED = GROUPS
FULL = "FULL"
PAIR = ("BIND", "NEUTRAL")
MODULE_ALIASES = {
    "QK": "QK", "QK-ONLY": "QK", "QK_ONLY": "QK",
    "OV": "OV", "OV-ONLY": "OV", "OV_ONLY": "OV",
    "MLP": "MLP", "MLP-ONLY": "MLP", "MLP_ONLY": "MLP",
    "OTHER": "other",
    "FULL": "FULL",
}
FORBIDDEN_SPLITS = ("dev", "test", SEALED_DIR.name)
SCHEDULES = ("cosine", "linear_warmup_cosine")


def module_name(name: str) -> str:
    """Canonical module arm. Accepts the design's QK-only / OV-only / MLP-only labels."""
    token = str(name).strip().upper().replace(" ", "")
    if token not in MODULE_ALIASES:
        raise ValueError(f"unknown module arm {name!r}; expected FULL or one of {GROUPS}")
    return MODULE_ALIASES[token]


def recovery_on(outputs: Sequence[Mapping[str, Any]], item_ids: Iterable[str]) -> float:
    """Cue-free recovery: the fraction of ``item_ids`` the scorer marked ``correct``.

    ``correct`` is the program's comparison of the parsed generation with the oracle answer.
    """
    wanted = set(item_ids)
    if not wanted:
        raise ValueError("recovery needs at least one stale-note item id")
    chosen = [o for o in outputs if o.get("id") in wanted]
    found = {o.get("id") for o in chosen}
    if found != wanted or len(chosen) != len(wanted):
        raise ValueError(f"recovery items missing from the scorer output: {sorted(wanted - found)}")
    if any("correct" not in o for o in chosen):
        raise ValueError("scorer outputs need a correct flag from program execution")
    return sum(bool(o["correct"]) for o in chosen) / len(chosen)


def _finite(value: object, label: str) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def _recovery_value(run: Mapping[str, Any]) -> float:
    if run.get("recovery") is not None:
        return _finite(run["recovery"], f"run {run.get('name', run.get('module_arm'))} recovery")
    ev_raw = run.get("eval")
    ev: Mapping[str, Any] = ev_raw if isinstance(ev_raw, Mapping) else {}
    if ev.get("recovery") is not None:
        return _finite(ev["recovery"], f"run {run.get('name', run.get('module_arm'))} recovery")
    name = run.get("name", f"{run.get('data_arm')}-{run.get('module_arm')}-s{run.get('seed')}")
    raise ValueError(
        f"run {name} has no recovery score. Pass cue-free stale-note accuracy from the scorer. "
        "Clean accuracy is the per-arm gate metric, a different number."
    )


def runs_from_e4(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Normalise an ``rc e4 train`` summary (or a ``runs`` list of the same shape)."""
    runs = summary.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("E4 summary needs a non-empty runs list")
    plans_raw = summary.get("plans")
    plans: Mapping[str, Any] = plans_raw if isinstance(plans_raw, Mapping) else {}
    out = []
    for run in runs:
        if not isinstance(run, Mapping):
            raise ValueError("each run must be a mapping")
        module = module_name(str(run["module_arm"]))
        data = str(run["data_arm"]).strip().upper()
        if data not in ("BIND", "SHUF", "NEUTRAL"):
            raise ValueError(f"unknown data arm {run['data_arm']!r}")
        plan_raw = plans.get(str(run["module_arm"]), plans.get(module))
        plan: Mapping[str, Any] = plan_raw if isinstance(plan_raw, Mapping) else {}
        trainable = run.get("trainable_params", run.get("trainable", plan.get("trainable")))
        rank = run.get("rank", plan.get("rank"))
        alpha = run.get("alpha", plan.get("alpha"))
        out.append({
            "data_arm": data,
            "module_arm": module,
            "seed": int(run["seed"]),
            "recovery": _recovery_value(run),
            "trainable": None if trainable is None else int(trainable),
            "rank": None if rank is None else int(rank),
            "alpha": None if alpha is None else float(alpha),
        })
    return out


def _index(runs: Sequence[Mapping[str, Any]], data_arm: str, module_arm: str) -> dict[int, Mapping[str, Any]]:
    out: dict[int, Mapping[str, Any]] = {}
    for run in runs:
        if run["data_arm"] == data_arm and run["module_arm"] == module_arm:
            seed = int(run["seed"])
            if seed in out:
                raise ValueError(f"duplicate {data_arm} {module_arm} seed {seed}")
            out[seed] = run
    return out


def _same(runs: Sequence[Mapping[str, Any]], module_arm: str, key: str) -> Any:
    vals = [r[key] for r in runs if r["module_arm"] == module_arm and r[key] is not None]
    if not vals:
        return None
    if any(v != vals[0] for v in vals):
        raise ValueError(f"{module_arm} {key} differs across runs: {sorted(set(vals))}")
    return vals[0]


def _ci(a: Sequence[float], b: Sequence[float], alpha: float) -> dict[str, Any]:
    ci = paired_seed_ci(a, b, alpha=alpha)
    return ci


def _top(shares: Mapping[str, float | None]) -> tuple[str | None, list[str]]:
    ranked = [(g, s) for g, s in shares.items() if s is not None and math.isfinite(s)]
    if not ranked:
        return None, []
    best = max(s for _, s in ranked)
    tied = [g for g, s in ranked if math.isclose(s, best, rel_tol=0.0, abs_tol=1e-12)]
    if len(tied) == 1:
        return tied[0], []
    return None, tied


def _verdict(top1: str | None, tie1: Sequence[str], top2: str | None, tie2: Sequence[str], available: bool) -> str:
    if not available:
        return "incomplete"
    if top1 is not None and top2 is not None:
        return "agree" if top1 == top2 else "disagree"
    if top1 is None and top2 is None and not tie1 and not tie2:
        return "incomplete"
    return "disagree"


def _pair_seeds(runs: Sequence[Mapping[str, Any]], module_arm: str) -> tuple[dict[int, float], dict[int, float], list[int]]:
    bind = _index(runs, "BIND", module_arm)
    neut = _index(runs, "NEUTRAL", module_arm)
    if not bind and not neut:
        return {}, {}, []
    if not bind or not neut:
        present = "BIND" if bind else "NEUTRAL"
        raise ValueError(f"{module_arm}: {present} runs have no {('NEUTRAL' if bind else 'BIND')} twin")
    only_bind = sorted(set(bind) - set(neut))
    only_neut = sorted(set(neut) - set(bind))
    if only_bind or only_neut:
        raise ValueError(f"{module_arm}: unpaired seeds BIND-only {only_bind}, NEUTRAL-only {only_neut}")
    seeds = sorted(bind)
    return ({s: float(bind[s]["recovery"]) for s in seeds}, {s: float(neut[s]["recovery"]) for s in seeds}, seeds)


def _arm_row(
    runs: Sequence[Mapping[str, Any]], module_arm: str, full_gain: Mapping[int, float], full_trainable: int | None,
    tolerance: float, alpha: float,
) -> dict[str, Any]:
    bind, neut, seeds = _pair_seeds(runs, module_arm)
    trainable = _same(runs, module_arm, "trainable")
    rank = _same(runs, module_arm, "rank")
    arm_alpha = _same(runs, module_arm, "alpha")
    row: dict[str, Any] = {
        "trained": bool(seeds),
        "trainable": trainable,
        "full_trainable": full_trainable,
        "ratio_to_full": None,
        "matched": None,
        "tolerance": tolerance,
        "rank": rank,
        "alpha": arm_alpha,
        "alpha_per_rank": (float(arm_alpha) / float(rank)) if rank and arm_alpha is not None else None,
        "seeds": seeds,
        "gain": None,
        "share": None,
        "share_seeds": [],
        "share_ci": None,
    }
    if trainable is not None and full_trainable:
        ratio = trainable / full_trainable
        row["ratio_to_full"] = ratio
        row["matched"] = abs(ratio - 1.0) <= tolerance + 1e-12
    if not seeds:
        return row
    row["gain"] = _ci([bind[s] for s in seeds], [neut[s] for s in seeds], alpha)
    share_seeds = [s for s in seeds if s in full_gain]
    row["share_seeds"] = share_seeds
    if not share_seeds:
        return row
    arm_gain = {s: bind[s] - neut[s] for s in share_seeds}
    full_mean = sum(full_gain[s] for s in share_seeds) / len(share_seeds)
    arm_mean = sum(arm_gain[s] for s in share_seeds) / len(share_seeds)
    row["share"] = None if full_mean == 0.0 else arm_mean / full_mean
    per = [arm_gain[s] / full_gain[s] for s in share_seeds if full_gain[s] != 0.0]
    if per:
        row["share_ci"] = _ci(per, [0.0] * len(per), alpha)
    return row


def method1(runs: Sequence[Mapping[str, Any]], tolerance: float = 0.05, alpha: float = 0.05) -> dict[str, Any]:
    """Restricted-arm shares, matched parameter counts and paired-seed intervals."""
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    full_bind, full_neut, full_seeds = _pair_seeds(runs, FULL)
    if not full_seeds:
        raise ValueError("FULL needs paired BIND and NEUTRAL seeds; that gain is the denominator")
    full_gain = {s: full_bind[s] - full_neut[s] for s in full_seeds}
    full_trainable = _same(runs, FULL, "trainable")
    full_rank = _same(runs, FULL, "rank")
    full_alpha = _same(runs, FULL, "alpha")
    arms = {
        g: _arm_row(runs, g, full_gain, full_trainable, tolerance, alpha) for g in GROUPS
    }
    shares = {g: arms[g]["share"] for g in GROUPS}
    top, tied = _top(shares)
    shuf_bind = _index(runs, "SHUF", FULL)
    info = None
    info_seeds = sorted(set(full_seeds) & set(shuf_bind))
    if info_seeds and set(info_seeds) == set(shuf_bind):
        # BIND minus SHUF on the full module: the design's informativeness contrast.
        info = _ci([full_bind[s] for s in info_seeds], [float(shuf_bind[s]["recovery"]) for s in info_seeds], alpha)
    elif shuf_bind:
        missing = sorted(set(shuf_bind) - set(full_seeds))
        if missing:
            raise ValueError(f"SHUF-FULL seeds {missing} have no BIND-FULL pair")
    return {
        "method": 1,
        "recovery": "cue-free stale-note accuracy",
        "full": {
            "seeds": full_seeds,
            "gain": _ci([full_bind[s] for s in full_seeds], [full_neut[s] for s in full_seeds], alpha),
            "trainable": full_trainable,
            "rank": full_rank,
            "alpha": full_alpha,
            "alpha_per_rank": (float(full_alpha) / float(full_rank)) if full_rank and full_alpha is not None else None,
            "bind_minus_shuf": info,
        },
        "arms": arms,
        "method1_top": top,
        "method1_tied": tied,
    }


def _load_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if p.is_dir():
        p = p / "summary.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{p} must contain a JSON object")
    return data


def _e5_rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    if "checkpoints" in payload and isinstance(payload["checkpoints"], list):
        rows = payload["checkpoints"]
    elif "attribution" in payload or any(str(k).endswith("_share_QK") for k in payload):
        rows = [payload]
    else:
        raise ValueError("E5 output needs a checkpoints list or one checkpoint's attribution")
    flat = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("each E5 checkpoint must be a mapping")
        item = dict(row)
        nested = item.get("checkpoint")
        if isinstance(nested, Mapping):
            item.update(nested)
        flat.append(item)
    return flat


def _e5_shares(row: Mapping[str, Any], metric: str) -> dict[str, float]:
    attribution = row.get("attribution")
    if isinstance(attribution, Mapping) and metric in attribution:
        groups = attribution[metric]["groups"]
        return {g: _finite(groups[g]["share"], f"{metric} share {g}") for g in GROUPS}
    out = {}
    missing = []
    for g in GROUPS:
        key = f"{metric}_share_{g}"
        if key not in row:
            missing.append(key)
        else:
            out[g] = _finite(row[key], key)
    if missing:
        raise ValueError(f"E5 row has no {metric} shares ({', '.join(missing)})")
    return out


def _final_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    labelled = [r for r in rows if r.get("data_arm") is not None or r.get("module_arm") is not None]
    if labelled:
        chosen = [r for r in labelled if r.get("data_arm") == "BIND" and module_name(str(r.get("module_arm"))) == FULL]
        if not chosen:
            seen = sorted({f"{r.get('data_arm')}-{r.get('module_arm')}" for r in labelled})
            raise ValueError(f"method 2 uses final BIND-FULL checkpoints; found {seen}")
    else:
        chosen = list(rows)
    best: dict[Any, dict[str, Any]] = {}
    for i, row in enumerate(chosen):
        key = row.get("seed")
        if key is None:
            key = ("run", row.get("run"), i)
        step = int(row.get("step") or 0)
        prev = best.get(key)
        if prev is None or step >= int(prev.get("step") or 0):
            best[key] = dict(row)
    return list(best.values())


def method2(payload: Mapping[str, Any] | None, metric: str = "tf_margin") -> dict[str, Any]:
    """Top group by mean Shapley share on the final BIND-FULL checkpoints."""
    if payload is None:
        return {"available": False, "metric": metric, "n": 0, "shares": None, "top": None, "tied": []}
    finals = _final_rows(_e5_rows(payload))
    if not finals:
        raise ValueError("E5 output has no checkpoints to score")
    per = [_e5_shares(r, metric) for r in finals]
    shares: dict[str, float | None] = {}
    for g in GROUPS:
        vals = [p[g] for p in per if math.isfinite(p[g])]
        shares[g] = sum(vals) / len(vals) if vals else None
    top, tied = _top(shares)
    return {"available": True, "metric": metric, "n": len(finals), "shares": shares, "top": top, "tied": tied}


def analyse(
    e4: Mapping[str, Any] | str | Path, e5: Mapping[str, Any] | str | Path | None = None,
    metric: str = "tf_margin", tolerance: float = 0.05, alpha: float = 0.05,
) -> dict[str, Any]:
    """Method 1 report plus the agree / disagree check against method 2 when ``e5`` is given."""
    summary = dict(e4) if isinstance(e4, Mapping) else _load_json(e4)
    m1 = method1(runs_from_e4(summary), tolerance=tolerance, alpha=alpha)
    payload = None if e5 is None else (dict(e5) if isinstance(e5, Mapping) else _load_json(e5))
    m2 = method2(payload, metric=metric)
    verdict = _verdict(m1["method1_top"], m1["method1_tied"], m2["top"], m2["tied"], m2["available"])
    named = 2 if verdict == "agree" else 0
    return {
        **m1,
        "method2_metric": m2["metric"],
        "method2_n": m2["n"],
        "method2_shares": m2["shares"],
        "method2_top": m2["top"],
        "method2_tied": m2["tied"],
        "verdict": verdict,
        "n_methods_agreeing": named if m2["available"] else None,
        "component_claim": None,
        "claim_rule": (
            "A component is credited only when at least two of the three methods name it and toy "
            "track T has passed. This verdict is method 1 against method 2; method 3 is not here, "
            "so the report does not credit a component."
        ),
    }


def format_report(report: Mapping[str, Any]) -> str:
    """Text table of shares, parameter match and the method-2 verdict."""
    full = report["full"]
    lines = [
        "method 1: restricted-arm recovery gain as a share of FULL (BIND minus NEUTRAL)",
        f"FULL gain {_fmt_ci(full['gain'])}  trainable {_fmt_count(full['trainable'])}",
    ]
    if full.get("bind_minus_shuf") is not None:
        lines.append(f"FULL BIND minus SHUF {_fmt_ci(full['bind_minus_shuf'])}")
    lines.append(f"{'arm':<8}{'share':>10}{'share CI':>28}{'gain CI':>28}{'trainable':>12}{'vs FULL':>9}  match")
    for g in GROUPS:
        row = report["arms"][g]
        share = "-" if row["share"] is None else f"{row['share']:.3f}"
        ratio = "-" if row["ratio_to_full"] is None else f"{row['ratio_to_full']:.4f}"
        match = "-" if row["matched"] is None else ("yes" if row["matched"] else "NO")
        if not row["trained"]:
            match = "not trained"
        lines.append(
            f"{g:<8}{share:>10}{_fmt_ci(row['share_ci']):>28}{_fmt_ci(row['gain']):>28}"
            f"{_fmt_count(row['trainable']):>12}{ratio:>9}  {match}"
        )
    top1 = report["method1_top"] or ("tie " + ",".join(report["method1_tied"]) if report["method1_tied"] else "none")
    top2 = report["method2_top"] or ("tie " + ",".join(report["method2_tied"]) if report["method2_tied"] else "none")
    lines.append(f"method 1 top: {top1}")
    lines.append(f"method 2 top ({report['method2_metric']}, n={report['method2_n']}): {top2}")
    lines.append(f"verdict: {report['verdict']}")
    lines.append(report["claim_rule"])
    return "\n".join(lines)


def _fmt_ci(ci: Mapping[str, Any] | None) -> str:
    if not ci:
        return "-"
    if ci.get("lo") is None:
        return f"{ci['mean']:.3f} (n={ci['n']})"
    return f"{ci['mean']:.3f} [{ci['lo']:.3f}, {ci['hi']:.3f}] n={ci['n']}"


def _fmt_count(value: int | None) -> str:
    return "-" if value is None else f"{value:,}"


# ---------------------------------------------------------------- campaign cost


def resolved_items_path(cfg: Mapping[str, Any], base_dir: Path) -> Path:
    """Train-split items path. ``rc e4 train`` resolves a relative path from the campaign directory."""
    spec = cfg.get("items")
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("training items must be a path from `rc gen items --split train`, not an inline list")
    path = Path(spec)
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def validate_items_source(cfg: Mapping[str, Any], base_dir: Path) -> Path:
    """Refuse a training-item path that is not the train split."""
    if cfg.get("item_split") != "train":
        raise ValueError("item_split must be 'train' (training items never come from dev or test)")
    path = resolved_items_path(cfg, base_dir)
    parts = set(path.parts)
    if not any(p == "train" or str(p).startswith("train_") for p in parts):
        raise ValueError(f"training items path {path} is not inside a train directory")
    banned = [name for name in FORBIDDEN_SPLITS if name in parts]
    if banned:
        raise ValueError(f"training items must not come from {banned}")
    gen = str(cfg.get("items_gen") or "")
    if gen:
        if "--split train" not in gen and "--split=train" not in gen:
            raise ValueError("items_gen must pass --split train")
        for split in ("dev", "test"):
            if f"--split {split}" in gen or f"--split={split}" in gen:
                raise ValueError(f"items_gen requests the {split} split")
    eval_spec = cfg.get("eval_items")
    if isinstance(eval_spec, str) and eval_spec.strip():
        ev = Path(eval_spec)
        if not ev.is_absolute():
            ev = (base_dir / ev).resolve()
        hit = [name for name in ("test", SEALED_DIR.name) if name in ev.parts]
        if hit:
            raise ValueError(f"eval items must not be the sealed test split ({hit})")
        if ev == path:
            raise ValueError("eval_items must not be the training items file")
        if "e4_items.jsonl" == ev.name and any(p == "train" or str(p).startswith("train") for p in ev.parts):
            raise ValueError("eval_items must not be the training items file")
    return path


def validate_pi_schedule(cfg: Mapping[str, Any]) -> None:
    """The campaign records the PI's E4 optimiser decisions."""
    train = cfg.get("train") or {}
    lora = cfg.get("lora") or {}
    if train.get("optimizer") != "AdamW":
        raise ValueError("PI decision: optimizer is AdamW")
    if float(train.get("warmup_fraction", -1)) != 0.03:
        raise ValueError("PI decision: warmup_fraction is 0.03")
    if train.get("lr_schedule") not in SCHEDULES:
        raise ValueError("PI decision: cosine decay after warmup (lr_schedule cosine or linear_warmup_cosine)")
    if float(train.get("grad_clip", -1)) != 1.0:
        raise ValueError("PI decision: grad_clip is 1.0")
    if float(train.get("weight_decay", -1)) != 0.01:
        raise ValueError("PI decision: weight_decay is 0.01")
    rank = int(lora["rank"])
    alpha = float(lora["alpha"])
    if alpha != 2 * rank:
        raise ValueError(f"PI decision: alpha = 2 x rank, got alpha {alpha} and rank {rank}")
    if lora.get("alpha_rule") != "ratio":
        raise ValueError("PI decision: alpha_rule ratio, so each restricted arm keeps alpha = 2 x its own rank")
    shuf = cfg.get("shuf") or {}
    if shuf.get("scheme") != "uniform" or int(shuf.get("n_keys", 0)) != 3:
        raise ValueError("SHUF draws the cue key uniformly from the item's 3 candidate keys")


def _block_runs(name: str, block: Mapping[str, Any]) -> list[dict[str, Any]]:
    runs = []
    for data in block["data_arms"]:
        for module in block["module_arms"]:
            for seed in block["seeds"]:
                runs.append({"block": str(name), "data_arm": str(data), "module_arm": str(module), "seed": int(seed)})
    return runs


def _full_block_runs(block: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Full-module order: seeds 0-2 BIND then NEUTRAL, then SHUF 0-2, then seeds 3-4."""
    modules = [str(m) for m in block["module_arms"]]
    data_arms = [str(d) for d in block["data_arms"]]
    seeds = [int(s) for s in block["seeds"]]
    early = [s for s in seeds if s <= 2]
    late = [s for s in seeds if s >= 3]
    runs: list[dict[str, Any]] = []

    def add(data: str, seed: int) -> None:
        if data not in data_arms:
            return
        for module in modules:
            runs.append({"block": "full", "data_arm": data, "module_arm": module, "seed": int(seed)})

    for seed in early:
        add("BIND", seed)
        add("NEUTRAL", seed)
    for seed in early:
        add("SHUF", seed)
    for seed in late:
        add("BIND", seed)
        add("NEUTRAL", seed)
        add("SHUF", seed)
    seen = {(r["data_arm"], r["module_arm"], r["seed"]) for r in runs}
    for extra in _block_runs("full", block):
        key = (extra["data_arm"], extra["module_arm"], extra["seed"])
        if key not in seen:
            runs.append(extra)
            seen.add(key)
    return runs


def grid_runs(cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Intended runs. SHUF stays on the full module unless the grid says otherwise.

    Order: full-block seeds 0-2 with BIND then NEUTRAL, then SHUF 0-2, then seeds 3-4
    (BIND, NEUTRAL, SHUF), then the restricted block. Same runs, order only.
    """
    grid = cfg.get("grid")
    if not isinstance(grid, Mapping) or not grid:
        raise ValueError("campaign needs a grid with full and restricted blocks")
    runs: list[dict[str, Any]] = []
    full = grid.get("full")
    if full is not None:
        if not isinstance(full, Mapping):
            raise ValueError("grid.full must be a mapping")
        runs.extend(_full_block_runs(full))
    for name, block in grid.items():
        if name in ("full", "restricted"):
            continue
        if not isinstance(block, Mapping):
            raise ValueError(f"grid.{name} must be a mapping")
        runs.extend(_block_runs(str(name), block))
    restricted = grid.get("restricted")
    if restricted is not None:
        if not isinstance(restricted, Mapping):
            raise ValueError("grid.restricted must be a mapping")
        runs.extend(_block_runs("restricted", restricted))
    if not runs:
        raise ValueError("grid is empty")
    return runs


def cartesian_count(cfg: Mapping[str, Any]) -> int:
    """What ``rc e4 train`` launches today: every data arm × module arm × seed."""
    return len(cfg["data_arms"]) * len(cfg["module_arms"]) * len(cfg["seeds"])


def _steps(cfg: Mapping[str, Any], n_items: int, batch: int, epochs: int) -> int:
    train = cfg.get("train") or {}
    max_steps = train.get("max_steps")
    if max_steps:
        return int(max_steps)
    return math.ceil(n_items / batch) * epochs


def _load_jsonl_items(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def measure_tokens_per_item(cfg: Mapping[str, Any], items_path: Path) -> float | None:
    """Mean P1b BIND prompt+answer tokens on real E4 items with the Qwen3-4B tokenizer.

    Returns None when the items file is absent or the tokenizer is not cached, so the
    configured ``tokens_per_item`` stays the estimate.
    """
    measured = measure_token_lengths(cfg, items_path, cue=True)
    return None if measured is None else measured["mean_seq"]


def measure_token_lengths(
    cfg: Mapping[str, Any], items_path: Path, *, cue: bool = True
) -> dict[str, float] | None:
    """Mean P1b prompt / answer / sequence lengths for real tier1_short_v2 E4 items."""
    if not items_path.is_file():
        return None
    try:
        from rc.exp import e4_train as e4
        from rc.gen.align import load_tokenizer

        tok = load_tokenizer(local_only=True)
    except Exception:
        return None
    prompt_id = str(cfg.get("prompt_id") or "P1")
    prompt_lens: list[int] = []
    answer_lens: list[int] = []
    seq_lens: list[int] = []
    for item in _load_jsonl_items(items_path):
        if cue:
            bind = e4.CUE_TEMPLATE.format(entity=item["entity"])
            if e4.uses_chat_prompt(prompt_id):
                text = e4.render_via_prompts(tok, item["context"], cue=bind, prompt_id=prompt_id)
            else:
                text = e4.render_prompt(item["context"], item["question"], bind)
        else:
            text = e4.render_clean(item, tok=tok, prompt_id=prompt_id)
        p = len(e4._encode(tok, text))
        a = len(e4._encode(tok, str(item.get("answer", ""))))
        prompt_lens.append(p)
        answer_lens.append(a)
        seq_lens.append(p + a)
    if not seq_lens:
        return None
    n = float(len(seq_lens))
    return {
        "n": n,
        "mean_prompt": sum(prompt_lens) / n,
        "mean_answer": sum(answer_lens) / n,
        "mean_seq": sum(seq_lens) / n,
        "max_prompt": float(max(prompt_lens)),
        "max_seq": float(max(seq_lens)),
    }


def _eval_hours_per_item(prompt_tokens: float, max_new_tokens: int, cost: Mapping[str, Any]) -> float:
    """A100 hours to greedy-generate one cue-free item (forward-only, factor 2)."""
    g = int(max_new_tokens)
    t = float(prompt_tokens)
    tokens = g * t + g * (g - 1) / 2.0
    flops = tokens * 2.0 * float(cost["n_params"])
    throughput = float(cost["peak_tflops"]) * 1e12 * float(cost["mfu"])
    return flops / throughput / 3600.0


def resolved_eval_items_path(cfg: Mapping[str, Any], base_dir: Path) -> Path | None:
    spec = cfg.get("eval_items")
    if not isinstance(spec, str) or not spec.strip():
        return None
    path = Path(spec)
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def estimate(cfg: Mapping[str, Any], base_dir: Path | None = None) -> dict[str, Any]:
    """GPU hours and rupees for the intended grid. Loads no model and reads no items.

    Training FLOPs per token are ``flops_per_token_factor * n_params`` (6 counts a forward and a
    backward through the frozen base, which LoRA training still does). Hours divide by
    ``peak_tflops * mfu``. ``design_hours_per_run`` (the stage table's 0.25 h) is reported beside
    that figure. Both are estimates until a measured step replaces them.
    """
    base = base_dir or Path.cwd()
    items_path = validate_items_source(cfg, base)
    validate_pi_schedule(cfg)
    cost = cfg.get("cost") or {}
    required = (
        "rupees_per_gpu_hour", "gst", "n_params", "peak_tflops", "mfu", "tokens_per_item", "flops_per_token_factor",
    )
    missing = [k for k in required if cost.get(k) is None]
    if missing:
        raise ValueError(f"cost section needs {missing}")
    dry_raw = cfg.get("dry_run")
    dry: Mapping[str, Any] = dry_raw if isinstance(dry_raw, Mapping) else {}
    train_raw = cfg.get("train")
    train: Mapping[str, Any] = train_raw if isinstance(train_raw, Mapping) else {}
    n_items = int(dry["n_items"] if "n_items" in dry else cfg["items_n"])
    batch = int(dry["batch_size"] if "batch_size" in dry else train["batch_size"])
    epochs = int(dry["epochs"] if "epochs" in dry else train["epochs"])
    steps = _steps(cfg, n_items, batch, epochs)
    tokens_per_item = float(cost["tokens_per_item"])
    measured = measure_tokens_per_item(cfg, items_path)
    train_lengths = measure_token_lengths(cfg, items_path, cue=True)
    if measured is not None:
        tokens_per_item = measured
    tokens = steps * batch * tokens_per_item
    flops = tokens * float(cost["flops_per_token_factor"]) * float(cost["n_params"])
    throughput = float(cost["peak_tflops"]) * 1e12 * float(cost["mfu"])
    hours_one = flops / throughput / 3600.0
    runs = grid_runs(cfg)
    n_full = sum(r["block"] == "full" for r in runs)
    n_restricted = sum(r["block"] == "restricted" for r in runs)
    n_runs = len(runs)
    setup = float(cost.get("setup_hours") or 0.0)
    train_hours = hours_one * n_runs

    eval_path = resolved_eval_items_path(cfg, base)
    eval_lengths = measure_token_lengths(cfg, eval_path, cue=False) if eval_path is not None else None
    gate_cfg = cfg.get("gate") or {}
    max_new = int(gate_cfg.get("max_new_tokens") or 8)
    if eval_lengths is not None:
        eval_prompt = float(eval_lengths["mean_prompt"])
    elif train_lengths is not None:
        clean_lengths = measure_token_lengths(cfg, items_path, cue=False)
        eval_prompt = float(clean_lengths["mean_prompt"]) if clean_lengths is not None else float(tokens_per_item)
    else:
        eval_prompt = float(tokens_per_item)
    hours_eval_item = _eval_hours_per_item(eval_prompt, max_new, cost)
    gate_n = 500
    if eval_path is not None and eval_path.is_file():
        gate_n = sum(1 for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()) or 500
    n_gate_evals = n_runs + 1  # base plus one gate per arm
    gate_item_forwards = gate_n * n_gate_evals
    gate_eval_hours = gate_item_forwards * hours_eval_item
    gate_eval_hours_per_run = gate_n * hours_eval_item

    dense = cfg.get("checkpoint_dense") or {}
    dense_every = float(dense.get("every", 0.02)) if isinstance(dense, Mapping) else 0.02
    dense_eval_n = int(dense.get("eval_n", 200)) if isinstance(dense, Mapping) else 200
    from rc.exp.e4_train import dense_fractions

    dense_n = len(dense_fractions(dense_every))
    dense_item_forwards = dense_n * dense_eval_n
    dense_eval_hours = dense_item_forwards * hours_eval_item
    hours_per_run = hours_one + gate_eval_hours_per_run
    hours_per_run_dense = hours_per_run + dense_eval_hours
    total_hours = train_hours + gate_eval_hours + dense_eval_hours + setup
    rate = float(cost["rupees_per_gpu_hour"])
    gst = float(cost["gst"])
    design_per = cost.get("design_hours_per_run")
    design_train = None if design_per is None else float(design_per) * n_runs
    design_total = None if design_train is None else design_train + setup
    budget = cost.get("budget_rupees")
    flop_rs = total_hours * rate * (1.0 + gst)
    design_rs = None if design_total is None else design_total * rate * (1.0 + gst)
    cartesian = cartesian_count(cfg) if cfg.get("data_arms") and cfg.get("module_arms") and cfg.get("seeds") else None
    out: dict[str, Any] = {
        "items_path": str(items_path),
        "item_split": "train",
        "n_items": n_items,
        "batch_size": batch,
        "epochs": epochs,
        "steps_per_run": steps,
        "hours_per_run": hours_per_run,
        "hours_per_run_train": hours_one,
        "hours_per_run_dense": hours_per_run_dense,
        "n_runs": n_runs,
        "n_full_runs": n_full,
        "n_restricted_runs": n_restricted,
        "setup_hours": setup,
        "train_hours": train_hours,
        "gate_n": gate_n,
        "n_gate_evals": n_gate_evals,
        "gate_item_forwards": gate_item_forwards,
        "gate_eval_hours": gate_eval_hours,
        "gate_eval_hours_per_run": gate_eval_hours_per_run,
        "dense_checkpoints": dense_n,
        "dense_eval_n": dense_eval_n,
        "dense_item_forwards": dense_item_forwards,
        "dense_eval_hours": dense_eval_hours,
        "eval_prompt_tokens": eval_prompt,
        "eval_hours_per_item": hours_eval_item,
        "gpu_hours": total_hours,
        "rupees_before_gst": total_hours * rate,
        "rupees_with_gst": flop_rs,
        "design_hours_per_run": None if design_per is None else float(design_per),
        "design_train_hours": design_train,
        "design_gpu_hours": design_total,
        "design_rupees_with_gst": design_rs,
        "rupees_per_gpu_hour": rate,
        "gst": gst,
        "gpu": cost.get("gpu", "A100-40GB"),
        "cartesian_runs": cartesian,
        "reference": cfg.get("reference"),
        "assumptions": {
            "tokens_per_item": tokens_per_item,
            "tokens_per_item_config": float(cost["tokens_per_item"]),
            "tokens_measured": measured is not None,
            "train_mean_prompt": None if train_lengths is None else train_lengths["mean_prompt"],
            "train_mean_answer": None if train_lengths is None else train_lengths["mean_answer"],
            "eval_mean_prompt": None if eval_lengths is None else eval_lengths["mean_prompt"],
            "eval_tokens_measured": eval_lengths is not None,
            "flops_per_token_factor": float(cost["flops_per_token_factor"]),
            "n_params": float(cost["n_params"]),
            "peak_tflops": float(cost["peak_tflops"]),
            "mfu": float(cost["mfu"]),
        },
    }
    if budget is not None:
        limit = 0.8 * float(budget)
        out["budget_rupees"] = float(budget)
        out["within_80pct_of_budget"] = flop_rs <= limit
        out["design_within_80pct_of_budget"] = None if design_rs is None else design_rs <= limit
    return out


def format_estimate(est: Mapping[str, Any]) -> str:
    """Hours and rupees for the intended grid, plus the stage-table cross-check."""
    measured = "measured P1b" if est["assumptions"].get("tokens_measured") else "config"
    lines = [
        "E4 dry run (intended grid; no model is loaded)",
        f"  items            {est['items_path']} (split {est['item_split']}, n={est['n_items']})",
        f"  runs             {est['n_runs']} (full {est['n_full_runs']}, restricted {est['n_restricted_runs']})",
        f"  steps per run    {est['steps_per_run']} "
        f"(batch {est['batch_size']}, {est['epochs']} epochs, {est['assumptions']['tokens_per_item']:.1f} tokens/item, {measured})",
        f"  hours per run    train {est.get('hours_per_run_train', est['hours_per_run']):.3f} + "
        f"gate eval {est.get('gate_eval_hours_per_run', 0):.3f} = {est['hours_per_run']:.3f}",
        f"  dense run        {est.get('hours_per_run_dense', est['hours_per_run']):.3f} h "
        f"(D12 every 0.02, {est.get('dense_checkpoints', 0)} ckpts x eval_n {est.get('dense_eval_n', 0)})",
        f"  gate eval        {est.get('gate_n', 0)} items x {est.get('n_gate_evals', 0)} evaluations "
        f"= {est.get('gate_item_forwards', 0)} forwards, {est.get('gate_eval_hours', 0):.3f} h",
        f"  D12 eval         {est.get('dense_eval_n', 0)} items x {est.get('dense_checkpoints', 0)} checkpoints "
        f"= {est.get('dense_item_forwards', 0)} forwards, {est.get('dense_eval_hours', 0):.3f} h",
        f"  GPU hours        train {est['train_hours']:.2f} + gate {est.get('gate_eval_hours', 0):.2f} + "
        f"D12 {est.get('dense_eval_hours', 0):.2f} + setup {est['setup_hours']:.2f} = {est['gpu_hours']:.2f} "
        f"(at {est['assumptions']['peak_tflops']:g} TFLOP/s x MFU "
        f"{est['assumptions']['mfu']}, {est['assumptions']['flops_per_token_factor']:g} x params)",
        "  dry-run table",
        f"    {'component':<22} {'hours':>10}",
        f"    {'train per run':<22} {est.get('hours_per_run_train', 0):10.3f}",
        f"    {'gate eval per run':<22} {est.get('gate_eval_hours_per_run', 0):10.3f}",
        f"    {'hours per run':<22} {est['hours_per_run']:10.3f}",
        f"    {'dense run':<22} {est.get('hours_per_run_dense', 0):10.3f}",
        f"    {'train total':<22} {est['train_hours']:10.3f}",
        f"    {'gate eval total':<22} {est.get('gate_eval_hours', 0):10.3f}",
        f"    {'D12 eval total':<22} {est.get('dense_eval_hours', 0):10.3f}",
        f"    {'setup':<22} {est['setup_hours']:10.3f}",
        f"    {'total':<22} {est['gpu_hours']:10.3f}",
    ]
    if est.get("design_gpu_hours") is not None:
        lines.append(
            f"                   design-table {est['design_train_hours']:.2f} "
            f"({est['design_hours_per_run']:g} h/run) + setup {est['setup_hours']:.2f} = {est['design_gpu_hours']:.2f}"
        )
    lines.append(
        f"  cost             Rs {est['rupees_before_gst']:,.0f} before GST, Rs {est['rupees_with_gst']:,.0f} with "
        f"{est['gst']:.0%} GST at Rs {est['rupees_per_gpu_hour']:g}/hour ({est['gpu']})"
    )
    if est.get("design_rupees_with_gst") is not None:
        lines.append(f"                   design-table Rs {est['design_rupees_with_gst']:,.0f} with GST")
    if "within_80pct_of_budget" in est:
        flop = "within" if est["within_80pct_of_budget"] else "ABOVE"
        lines.append(f"  budget           Rs {est['budget_rupees']:,.0f}: FLOP estimate is {flop} the 80% spend rule")
        if est.get("design_within_80pct_of_budget") is not None:
            design = "within" if est["design_within_80pct_of_budget"] else "ABOVE"
            lines.append(f"                   design-table estimate is {design} the 80% spend rule")
    if est.get("cartesian_runs") is not None:
        lines.append(
            f"  trainer          rc e4 train crosses {est['cartesian_runs']} runs "
            "(data arm x module arm x seed). Launch that only when it matches this grid."
        )
    ref = est.get("reference") or {}
    if isinstance(ref, Mapping) and ref.get("s9_12_runs"):
        lines.append(f"  S9.12            {ref['s9_12_note']} ({ref['s9_12_runs']} runs)")
    return "\n".join(lines)


def run_cli(
    config: Path | None, out: Path | None, e4_out: Path | None, e5_out: Path | None, dry_run: bool,
    metric: str, echo: Any = print,
) -> dict[str, Any]:
    """Dry-run cost, or the arms report. ``--out`` writes estimate.json or report.json and a manifest."""
    if dry_run:
        if config is None:
            raise ValueError("--dry-run needs --config")
        cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8")) or {}
        if not isinstance(cfg, dict):
            raise ValueError(f"{config} must contain a YAML mapping")
        est = estimate(cfg, base_dir=Path(config).parent)
        echo(format_estimate(est))
        if out is not None:
            # The campaign names a GPU, but a dry run loads nothing. Record the process as CPU so a
            # dirty tree can still be priced.
            manifest = write_manifest(out, {"command": "analyse arms --dry-run", "device": "cpu", "config": str(config)})
            (out / "estimate.json").write_text(json.dumps(est, indent=2) + "\n", encoding="utf-8")
            finish_manifest(manifest)
        return est
    if e4_out is None:
        raise ValueError("--e4-out is required unless --dry-run")
    report = analyse(e4_out, e5_out, metric=metric)
    echo(format_report(report))
    if out is not None:
        manifest = write_manifest(out, {
            "command": "analyse arms", "device": "cpu", "e4_out": str(e4_out),
            "e5_out": None if e5_out is None else str(e5_out), "metric": metric,
        })
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        finish_manifest(manifest)
    return report
