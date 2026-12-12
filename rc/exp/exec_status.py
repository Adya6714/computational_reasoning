"""Mechanism tools for exec_status pairs on a Qwen-style decoder.

* Patch residual or attention output from LIVE into DEAD, and the other way, at the condition
  tokens and at the assignment line, one layer at a time.
* Linear probe "did this assignment line execute?" on the residual at the last assignment token.
* Head knockout of attention from the assignment-line queries to the condition-token keys.

Scoring is graded: the log-odds of the continuation ``v`` against the baseline, and the binary
probability of ``v`` given those two continuations. No weights are loaded on ``--dry-run``.
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import typer
import yaml

from rc.analysis.stats import family_bootstrap
from rc.common.manifest import finish_manifest, write_manifest
from rc.exp.e2_conflict import apply_head_knockout_mask
from rc.exp.e2_flow import causal_additive_mask

SITES = ("resid", "attn")
LOCI = ("condition", "assign")
DIRECTIONS = ("live_into_dead", "dead_into_live")
RUPEES_PER_HOUR = 84.0
GST = 0.18

app = typer.Typer(no_args_is_help=True, help="exec_status patch, probe, and head knockout.")


def graded_from_logp(
    logp: Mapping[str, float],
    *,
    v: int,
    baseline: int,
    gen_value: int | None = None,
) -> dict[str, float]:
    """Graded readout of continuation ``v`` against the baseline continuation."""
    del baseline  # the logp key ``baseline`` names that continuation
    lp_v = float(logp["assigned"]) if "assigned" in logp else float("nan")
    lp_b = float(logp["baseline"]) if "baseline" in logp else float("nan")
    if math.isfinite(lp_v) and math.isfinite(lp_b):
        peak = max(lp_v, lp_b)
        ev, eb = math.exp(lp_v - peak), math.exp(lp_b - peak)
        p_v = ev / (ev + eb)
        odds = lp_v - lp_b
        prefer = float(odds > 0.0)
    else:
        p_v = float("nan")
        odds = float("nan")
        prefer = float("nan")
    exact = float("nan") if gen_value is None else float(int(gen_value) == int(v))
    return {
        "p_v": float(p_v),
        "log_odds_v_vs_baseline": float(odds),
        "prefer_v": float(prefer),
        "exact_v": exact,
    }


def mechanism_forwards(
    n_pairs: int,
    n_layers: int,
    n_heads: int,
    *,
    n_sites: int = 2,
    n_directions: int = 2,
    n_loci: int = 2,
    head_cells: bool = False,
) -> dict[str, int]:
    """Forward passes for the combined run.

    One capture per program records every selected layer and site. Each patch is then one scored
    forward. With ``head_cells`` false, head knockout is one forward per head at every selected
    layer, per program. With ``head_cells`` true, ``n_heads`` is a count of ``(layer, head)`` cells
    and each cell is one forward per program. ``n_heads`` 0 skips knockout. The probe reuses the
    capture.
    """
    if n_pairs < 0 or n_layers < 1 or n_heads < 0:
        raise ValueError("n_pairs and n_heads must be non-negative, and n_layers at least 1")
    if n_sites < 1 or n_directions < 1 or n_loci < 1:
        raise ValueError("n_sites, n_directions and n_loci must be positive")
    capture = 2 * n_pairs
    patches = n_pairs * n_layers * n_sites * n_directions * n_loci
    per_program = n_heads if head_cells or n_heads == 0 else n_layers * n_heads
    heads = n_pairs * 2 * per_program
    return {
        "capture": capture,
        "patch": patches,
        "heads": heads,
        "probe": 0,
        "total": capture + patches + heads,
    }


def mechanism_cost(
    *,
    n_pairs: int,
    n_layers: int,
    n_heads: int,
    n_params: float,
    prompt_tokens: float,
    n_sites: int = 2,
    n_directions: int = 2,
    n_loci: int = 2,
    head_cells: bool = False,
    peak_tflops: float = 312.0,
    mfu: float = 0.35,
    seconds_per_pass_overhead: float = 0.03,
    setup_hours: float = 0.5,
    rupees_per_hour: float = RUPEES_PER_HOUR,
    gst: float = GST,
) -> dict[str, Any]:
    """A100 hours and rupees. Loads nothing. Overhead is the house 0.03 s/pass upper bound."""
    counts = mechanism_forwards(
        n_pairs, n_layers, n_heads, n_sites=n_sites, n_directions=n_directions, n_loci=n_loci,
        head_cells=head_cells,
    )
    forwards = int(counts["total"])
    tokens = forwards * float(prompt_tokens)
    flops = 2.0 * float(n_params) * tokens
    throughput = float(peak_tflops) * 1e12 * float(mfu)
    hours_compute = flops / throughput / 3600.0 if throughput else float("nan")
    hours_overhead = forwards * float(seconds_per_pass_overhead) / 3600.0
    hours = hours_compute + hours_overhead + float(setup_hours)
    rupees = hours * float(rupees_per_hour)
    return {
        **counts,
        "n_pairs": n_pairs,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "head_cells": bool(head_cells),
        "n_params": float(n_params),
        "prompt_tokens": float(prompt_tokens),
        "hours_compute": hours_compute,
        "hours_overhead": hours_overhead,
        "hours_setup": float(setup_hours),
        "hours": hours,
        "rupees_before_gst": rupees,
        "rupees_with_gst": rupees * (1.0 + float(gst)),
        "rupees_per_hour": float(rupees_per_hour),
        "gst": float(gst),
        "gpu": "A100-40GB",
    }


def format_cost(cost: Mapping[str, Any], title: str) -> list[str]:
    return [
        title,
        f"  pairs {cost['n_pairs']}  layers {cost['n_layers']}  "
        f"heads {cost['n_heads']}{' cells' if cost.get('head_cells') else ''}  "
        f"prompt tokens {float(cost['prompt_tokens']):.0f}",
        f"  forwards  capture {cost['capture']:,}  patch {cost['patch']:,}  "
        f"heads {cost['heads']:,}  probe {cost['probe']:,}  total {cost['total']:,}",
        f"  A100 hours  compute {cost['hours_compute']:.3f}  overhead {cost['hours_overhead']:.3f}  "
        f"setup {cost['hours_setup']:.2f}  total {cost['hours']:.3f}",
        f"  cost  Rs {cost['rupees_before_gst']:,.0f} before GST, "
        f"Rs {cost['rupees_with_gst']:,.0f} with {float(cost['gst']):.0%} GST "
        f"at Rs {float(cost['rupees_per_hour']):.0f}/h ({cost['gpu']})",
    ]


def fit_executed_probe(
    x: np.ndarray,
    y: np.ndarray,
    families: Sequence[str],
    *,
    seed: int = 0,
    n_boot: int = 400,
) -> dict[str, Any]:
    """Out-of-fold logistic accuracy for "line executed?", plus a shuffled-label control.

    ``x`` is ``[n, d]`` at one layer. Families with fewer than two groups are scored in-sample and
    the interval is withheld.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    fam = np.asarray(list(families))
    if x.ndim != 2 or len(x) != len(y) or len(y) != len(fam):
        raise ValueError("x, y and families must describe the same items")
    if len(np.unique(y)) < 2:
        return {"accuracy": None, "shuffled_accuracy": None, "n": int(len(y)), "n_families": int(len(set(fam))),
                "interval_ok": False, "note": "one class"}
    uniq = list(dict.fromkeys(str(f) for f in fam))
    n_splits = min(5, len(uniq))
    pred = np.zeros(len(y), dtype=np.int64)
    if n_splits >= 2:
        splitter = GroupKFold(n_splits=n_splits)
        for train, test in splitter.split(x, y, groups=fam):
            clf = LogisticRegression(max_iter=200, random_state=seed)
            try:
                clf.fit(x[train], y[train])
            except ValueError:
                pred[test] = int(np.bincount(y[train]).argmax()) if len(y[train]) else 0
                continue
            pred[test] = clf.predict(x[test])
        note = "group k-fold"
    else:
        clf = LogisticRegression(max_iter=200, random_state=seed)
        clf.fit(x, y)
        pred = clf.predict(x)
        note = "in-sample (fewer than two families)"
    correct = (pred == y).astype(np.float64)
    rng = np.random.default_rng(seed)
    y_shuf = y.copy()
    rng.shuffle(y_shuf)
    shuf_pred = np.zeros(len(y), dtype=np.int64)
    if n_splits >= 2:
        splitter = GroupKFold(n_splits=n_splits)
        for train, test in splitter.split(x, y_shuf, groups=fam):
            clf = LogisticRegression(max_iter=200, random_state=seed)
            try:
                clf.fit(x[train], y_shuf[train])
            except ValueError:
                shuf_pred[test] = int(np.bincount(y_shuf[train]).argmax()) if len(y_shuf[train]) else 0
                continue
            shuf_pred[test] = clf.predict(x[test])
    else:
        clf = LogisticRegression(max_iter=200, random_state=seed)
        clf.fit(x, y_shuf)
        shuf_pred = clf.predict(x)
    boot = family_bootstrap(correct, fam, n_boot=n_boot, seed=seed, min_families=5)
    return {
        "accuracy": float(correct.mean()),
        "shuffled_accuracy": float((shuf_pred == y_shuf).mean()),
        "lo": boot["lo"],
        "hi": boot["hi"],
        "n": int(len(y)),
        "n_families": int(len(uniq)),
        "interval_ok": bool(boot["interval_ok"]),
        "note": note,
    }


def probe_layers(
    acts: np.ndarray,
    y: np.ndarray,
    families: Sequence[str],
    *,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """``acts`` is ``[n, layers, d]`` at the assignment line. One probe per layer."""
    acts = np.asarray(acts, dtype=np.float64)
    if acts.ndim != 3:
        raise ValueError("acts must be [n, layers, d]")
    rows = []
    for layer in range(acts.shape[1]):
        fitted = fit_executed_probe(acts[:, layer, :], y, families, seed=seed + layer)
        fitted["layer"] = layer
        rows.append(fitted)
    return rows


def knockout_mask(mask, query_positions: Sequence[int], key_positions: Sequence[int], head: int, n_heads: int):
    """Block one head's attention from the assignment-line queries to the condition keys.

    Unlike the E2 final-position knockout, queries are not extended to every later token.
    """
    return apply_head_knockout_mask(mask, query_positions, key_positions, head, n_heads)


def _forward(loaded, ids: Sequence[int]):
    import torch

    device = next(loaded.model.parameters()).device
    with torch.no_grad():
        return loaded.model(input_ids=torch.tensor([list(ids)], device=device))


def capture_sites(loaded, ids: Sequence[int], layers: Sequence[int], sites: Sequence[str] = SITES) -> dict[tuple[str, int], Any]:
    """Full-sequence site activations, detached on CPU. One forward."""
    from contextlib import ExitStack

    from rc.run import hooks

    store: dict[tuple[str, int], Any] = {}
    with ExitStack() as stack:
        for site in sites:
            stack.enter_context(hooks.capture(loaded, site, layers, store))
        _forward(loaded, ids)
    return store


def patched_forward(loaded, source_ids, target_ids, source_pos, target_pos, layer: int, site: str, source_values):
    """Score is left to the caller. This returns the target logits under the patch."""
    from rc.run import hooks

    if len(source_pos) != len(target_pos):
        raise ValueError("source and target spans differ in length")
    values = source_values
    if hasattr(values, "dim") and values.dim() == 3:
        values = values[0]
    cm = (
        hooks.patch_resid(loaded, layer, target_pos, values)
        if site == "resid"
        else hooks.patch_component(loaded, layer, "attn", target_pos, values)
    )
    with cm:
        return _forward(loaded, target_ids)


def graded_continuations(loaded, prompt_ids: Sequence[int], v: int, baseline: int) -> dict[str, float]:
    """Teacher-forced log-odds of ``v`` versus the baseline. One batched forward inside ``score``."""
    from rc.run.score import score

    if int(v) == int(baseline):
        raise ValueError("v and baseline must differ")
    logp = score(loaded, list(prompt_ids), {"assigned": int(v), "baseline": int(baseline)})
    return graded_from_logp(logp, v=int(v), baseline=int(baseline), gen_value=None)


def model_facts(name_or_path: str | Path) -> dict[str, Any]:
    from rc.run.model import load_cfg

    path = Path(name_or_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path.suffix in {".yaml", ".yml"} else None
    if raw is None:
        cfg_path = Path(__file__).resolve().parents[2] / "configs" / "models" / f"{name_or_path}.yaml"
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    loaded = load_cfg(name_or_path)
    for key in ("n_params", "n_layers", "n_heads"):
        if key not in raw:
            raise ValueError(f"{name_or_path} is missing {key}")
    return {
        "name": loaded.name,
        "hf_id": loaded.hf_id,
        "revision": loaded.revision,
        "n_params": float(raw["n_params"]),
        "n_layers": int(raw["n_layers"]),
        "n_heads": int(raw["n_heads"]),
    }


def load_exec_records(path: str | Path) -> list[Any]:
    from rc.exp.e0_competence import load_records

    return load_records(path)


def group_pairs(records: Sequence[Any]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for rec in records:
        pid = str(rec.pair_id or "")
        role = str(rec.pair_role or "")
        if pid and role in ("live", "dead"):
            grouped.setdefault(pid, {})[role] = rec
    pairs = []
    for pid in sorted(grouped):
        pair = grouped[pid]
        if "live" in pair and "dead" in pair:
            pairs.append(pair)
    return pairs


def _layers_of(spec: str | Sequence[int] | None, n_layers: int) -> list[int]:
    if spec is None or spec == "all":
        return list(range(n_layers))
    if isinstance(spec, str):
        out: list[int] = []
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo, hi = part.split("-", 1)
                out.extend(range(int(lo), int(hi) + 1))
            else:
                out.append(int(part))
        return [i for i in out if 0 <= i < n_layers]
    return [int(i) for i in spec if 0 <= int(i) < n_layers]


def parse_names(spec: str | Sequence[str] | None, allowed: Sequence[str], label: str) -> list[str]:
    """Split a comma list, or accept ``all``, and keep only names in ``allowed``."""
    if spec is None or spec == "all":
        return list(allowed)
    if isinstance(spec, str):
        parts = [part.strip() for part in spec.split(",") if part.strip()]
    else:
        parts = [str(part).strip() for part in spec if str(part).strip()]
    if not parts or parts == ["all"]:
        return list(allowed)
    unknown = [part for part in parts if part not in allowed]
    if unknown:
        raise ValueError(f"{label}: {', '.join(unknown)} not in {', '.join(allowed)}")
    return parts


_HEAD_RANK = ("effect", "effect_margin", "effect_p_correct", "attribution")


def select_head_cells(
    path: str | Path,
    *,
    k: int,
    layers: Sequence[int],
    n_model_heads: int,
) -> list[tuple[int, int]]:
    """Top ``k`` ``(layer, head)`` cells inside ``layers``, ranked by absolute effect.

    ``k <= 0`` keeps every cell in the window. A heads file is the ``cells.parquet`` written by
    ``rc e2 conflict-heads`` (columns ``layer``, ``head``, and ``effect``).
    """
    import pandas as pd

    file = Path(path)
    if file.suffix == ".parquet":
        frame = pd.read_parquet(file)
    elif file.suffix == ".jsonl":
        frame = pd.read_json(file, lines=True)
    else:
        frame = pd.read_json(file)
    if "layer" not in frame.columns or "head" not in frame.columns:
        raise ValueError(f"{file} needs layer and head columns")
    rank = next((name for name in _HEAD_RANK if name in frame.columns), None)
    work = frame.copy()
    if rank is None:
        work["_rank"] = 0.0
    else:
        work["_rank"] = pd.to_numeric(work[rank], errors="coerce").abs().fillna(0.0)
    grouped = work.groupby(["layer", "head"], as_index=False)["_rank"].mean()
    keep = {int(layer) for layer in layers}
    grouped = grouped[
        grouped["layer"].astype(int).isin(keep)
        & grouped["head"].astype(int).ge(0)
        & grouped["head"].astype(int).lt(int(n_model_heads))
    ]
    grouped = grouped.sort_values(["_rank", "layer", "head"], ascending=[False, True, True], kind="mergesort")
    if k > 0:
        grouped = grouped.head(int(k))
    return [(int(row.layer), int(row.head)) for row in grouped.itertuples(index=False)]


def head_plan(
    spec: str | None,
    *,
    k: int,
    layers: Sequence[int],
    n_model_heads: int,
) -> dict[str, Any]:
    """Resolve ``--heads``.

    ``all`` knocks out every head at each selected layer. ``none`` skips knockout. A file path
    selects top-k ``(layer, head)`` cells. A missing file with ``k > 0`` is a count-only estimate.
    """
    text = (spec or "all").strip()
    if text in ("", "all"):
        return {
            "mode": "all", "n_heads": int(n_model_heads), "head_cells": False, "cells": None,
            "note": f"all {n_model_heads} heads at each layer",
        }
    if text in ("none", "0"):
        return {"mode": "none", "n_heads": 0, "head_cells": False, "cells": [], "note": "no head knockout"}
    path = Path(text)
    if not path.is_file():
        if k > 0:
            return {
                "mode": "count", "n_heads": int(k), "head_cells": True, "cells": None,
                "note": f"{path} not found; costing the top {k} (layer, head) cells",
            }
        raise ValueError(f"heads file not found: {path}")
    cells = select_head_cells(path, k=k, layers=layers, n_model_heads=n_model_heads)
    return {
        "mode": "cells", "n_heads": len(cells), "head_cells": True, "cells": cells,
        "note": f"{len(cells)} (layer, head) cells from {path}",
    }


def resolve_grid(
    cfg: Mapping[str, Any],
    *,
    layers: str | None,
    n_pairs: int,
    sites: str | None,
    loci: str | None,
    directions: str | None,
    heads: str | None,
    heads_k: int,
    n_model_layers: int,
    n_model_heads: int,
    measured_pairs: int | None = None,
) -> dict[str, Any]:
    """The patch and knockout grid shared by ``plan`` and ``run``."""
    layer_spec = layers if layers not in (None, "") else str(cfg.get("layers") or "all")
    layer_ids = _layers_of(layer_spec, n_model_layers)
    if not layer_ids:
        raise ValueError(f"layers {layer_spec!r} selects nothing in 0..{n_model_layers - 1}")
    site_names = parse_names(sites if sites not in (None, "") else cfg.get("sites"), SITES, "sites")
    locus_names = parse_names(loci if loci not in (None, "") else cfg.get("loci"), LOCI, "loci")
    direction_names = parse_names(
        directions if directions not in (None, "") else cfg.get("directions"), DIRECTIONS, "directions",
    )
    if n_pairs > 0:
        pairs_n = int(n_pairs)
    elif measured_pairs:
        pairs_n = int(measured_pairs)
    else:
        pairs_n = int(cfg.get("n_pairs") or 0)
    head_spec = heads if heads not in (None, "") else str(cfg.get("heads") or "all")
    chosen = head_plan(head_spec, k=heads_k, layers=layer_ids, n_model_heads=n_model_heads)
    return {
        "layers": layer_ids,
        "layer_spec": layer_spec,
        "sites": site_names,
        "loci": locus_names,
        "directions": direction_names,
        "n_pairs": pairs_n,
        "heads": chosen,
    }


def _budget_kwargs(cfg: Mapping[str, Any]) -> dict[str, float]:
    budget = cfg.get("budget") or {}
    return {
        "peak_tflops": float(budget.get("peak_tflops", 312.0)),
        "mfu": float(budget.get("mfu", 0.35)),
        "seconds_per_pass_overhead": float(budget.get("seconds_per_pass_overhead", 0.03)),
        "setup_hours": float(budget.get("setup_hours", 0.5)),
        "rupees_per_hour": float(budget.get("rupees_per_hour", RUPEES_PER_HOUR)),
        "gst": float(budget.get("gst", GST)),
    }


def plan_lines(
    model_name: str,
    *,
    n_pairs: int,
    prompt_tokens: float,
    n_layers: int | None = None,
    n_heads: int | None = None,
    n_sites: int = 2,
    n_directions: int = 2,
    n_loci: int = 2,
    head_cells: bool = False,
    budget: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    facts = model_facts(model_name)
    money = _budget_kwargs({"budget": budget or {}})
    cost = mechanism_cost(
        n_pairs=n_pairs,
        n_layers=int(facts["n_layers"] if n_layers is None else n_layers),
        n_heads=int(facts["n_heads"] if n_heads is None else n_heads),
        n_params=float(facts["n_params"]),
        prompt_tokens=prompt_tokens,
        n_sites=n_sites,
        n_directions=n_directions,
        n_loci=n_loci,
        head_cells=head_cells,
        **money,
    )
    title = f"{facts['name']}  {facts['hf_id']}@{facts['revision'][:12]}"
    return cost, format_cost(cost, title)


def _shell_arg(value: str) -> str:
    if value and all(ch.isalnum() or ch in "._,/:-" for ch in value):
        return value
    return "'" + value.replace("'", "'\"'\"'") + "'"


def _run_flags(grid: Mapping[str, Any], *, heads_spec: str, heads_k: int, n_pairs_flag: int) -> str:
    """Flags that make the printed GPU command match this grid. Defaults are omitted."""
    parts: list[str] = []
    if str(grid["layer_spec"]) not in ("", "all"):
        parts.append(f"--layers {grid['layer_spec']}")
    if list(grid["sites"]) != list(SITES):
        parts.append("--sites " + ",".join(grid["sites"]))
    if list(grid["loci"]) != list(LOCI):
        parts.append("--loci " + ",".join(grid["loci"]))
    if list(grid["directions"]) != list(DIRECTIONS):
        parts.append("--directions " + ",".join(grid["directions"]))
    if n_pairs_flag > 0:
        parts.append(f"--n-pairs {n_pairs_flag}")
    if heads_spec not in ("", "all"):
        parts.append("--heads " + _shell_arg(heads_spec))
        if heads_k > 0 and grid["heads"]["mode"] in ("cells", "count"):
            parts.append(f"--heads-k {heads_k}")
    return (" " + " ".join(parts)) if parts else ""


def gpu_commands(
    score_configs: Sequence[str], mech_config: str, model: str | None = None, run_flags: str = "",
) -> list[str]:
    """The CUDA commands. They are printed, not executed, by the CPU dry run.

    No ``--offline``: a fresh machine downloads the pinned revision.
    """
    del score_configs
    mech_out = "store/runs/" + Path(mech_config).stem
    run = f"uv run rc exec-status run --config {mech_config} --device cuda --out {mech_out}{run_flags}"
    if model:
        run += f" --model {model}"
    return [
        "bash scripts/run_exec_status_stage1.sh",
        run,
    ]


def _read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise typer.BadParameter(f"{path} must be a mapping")
    return data


def _prompt_ids(tok, program, prompt_id: str) -> list[int]:
    from rc.run.prompts import encode, render

    return encode(tok, render(tok, program.text, prompt_id=prompt_id))


def _span(tok, program, tag: str, prompt_id: str) -> list[int]:
    from rc.gen.exec_status import line_token_indices

    line = int(program.lines[tag])
    return line_token_indices(tok, program, line, prompt_id=prompt_id)


@app.command("plan")
def plan_cmd(
    config: Path = typer.Option(  # noqa: B008
        Path("configs/campaigns/exec_status_mech_qwen3_4b.yaml"),
        "--config",
        exists=True,
        dir_okay=False,
    ),
    models: str = typer.Option(
        "qwen3-4b",
        "--models",
        help="Comma-separated model names to cost. Default: qwen3-4b.",
    ),
    model: str | None = typer.Option(
        None, "--model", help="Model config for the run command. Default: the campaign model (qwen3-4b).",
    ),
    layers: str = typer.Option("", "--layers", help="Layer spec, for example 16-27. Default: config, or all."),
    heads: str = typer.Option(
        "", "--heads",
        help="all, none, or a cells.parquet from e2 conflict-heads. Default: config, or all.",
    ),
    heads_k: int = typer.Option(
        0, "--heads-k", help="Top-k (layer, head) cells from --heads, ranked by |effect|.",
    ),
    n_pairs: int = typer.Option(0, "--n-pairs", help="Cap pairs. 0 uses the items file, else the config."),
    sites: str = typer.Option("", "--sites", help="Comma-separated resid,attn. Default: config."),
    loci: str = typer.Option("", "--loci", help="Comma-separated condition,assign. Default: config."),
    directions: str = typer.Option(
        "", "--directions", help="Comma-separated live_into_dead,dead_into_live. Default: config.",
    ),
) -> None:
    """Print step-4 GPU hours and rupees. Load no weights."""
    cfg = _read_yaml(config)
    prompt_tokens = float(cfg.get("prompt_tokens") or 70)
    measured_pairs = None
    items = cfg.get("items")
    if items and Path(str(items)).exists():
        pairs = group_pairs(load_exec_records(items))
        if pairs:
            measured_pairs = len(pairs)
            totals = [float((p["live"].v3 or {}).get("token_total_live") or 0) for p in pairs]
            measured = [t for t in totals if t > 0]
            if measured:
                prompt_tokens = sum(measured) / len(measured)
    names = [part.strip() for part in models.split(",") if part.strip()]
    if not names:
        raise typer.BadParameter("--models is empty")
    try:
        first = model_facts(names[0])
        grid = resolve_grid(
            cfg, layers=layers, n_pairs=n_pairs, sites=sites, loci=loci, directions=directions,
            heads=heads, heads_k=heads_k, n_model_layers=int(first["n_layers"]),
            n_model_heads=int(first["n_heads"]), measured_pairs=measured_pairs,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo("exec_status mechanism dry run (nothing is loaded or written)")
    typer.echo(
        f"grid  sites {','.join(grid['sites'])} ({len(grid['sites'])})  "
        f"loci {','.join(grid['loci'])} ({len(grid['loci'])})  "
        f"directions {','.join(grid['directions'])} ({len(grid['directions'])})  "
        f"pairs {grid['n_pairs']}  layers {grid['layer_spec']} ({len(grid['layers'])})  "
        f"heads {grid['heads']['note']}"
    )
    budget = cfg.get("budget") or {}
    for name in names:
        facts = model_facts(name)
        try:
            model_grid = resolve_grid(
                cfg, layers=layers, n_pairs=n_pairs, sites=sites, loci=loci, directions=directions,
                heads=heads, heads_k=heads_k, n_model_layers=int(facts["n_layers"]),
                n_model_heads=int(facts["n_heads"]), measured_pairs=measured_pairs,
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        chosen = model_grid["heads"]
        _cost, lines = plan_lines(
            name, n_pairs=int(model_grid["n_pairs"]), prompt_tokens=prompt_tokens,
            n_layers=len(model_grid["layers"]), n_heads=int(chosen["n_heads"]),
            n_sites=len(model_grid["sites"]), n_directions=len(model_grid["directions"]),
            n_loci=len(model_grid["loci"]), head_cells=bool(chosen["head_cells"]), budget=budget,
        )
        for line in lines:
            typer.echo(line)
    root = Path(__file__).resolve().parents[2]
    score_configs = sorted(str(p.relative_to(root)) for p in (root / "configs" / "campaigns").glob("exec_status_*.yaml")
                           if not p.name.startswith("exec_status_mech"))
    typer.echo("GPU commands (not run here)")
    mech = str(config if config.is_absolute() else config)
    flags = _run_flags(grid, heads_spec=heads or str(cfg.get("heads") or "all"), heads_k=heads_k, n_pairs_flag=n_pairs)
    run_model = model or str(cfg.get("model") or "")
    for line in gpu_commands(score_configs, mech, run_model if model else None, flags):
        typer.echo(f"  {line}")


@app.command("run")
def run_cmd(
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),  # noqa: B008
    out: Path = typer.Option(..., "--out"),  # noqa: B008
    device: str = typer.Option("cuda", "--device"),
    offline: bool = typer.Option(False, "--offline"),
    max_pairs: int = typer.Option(0, "--max-pairs", help="0 means every pair. Overridden by --n-pairs."),
    n_pairs: int = typer.Option(0, "--n-pairs", help="Cap pairs. 0 uses --max-pairs, else every pair."),
    layers: str = typer.Option("", "--layers", help="Layer spec, for example 16-27. Default: config, or all."),
    heads: str = typer.Option(
        "", "--heads",
        help="all, none, or a cells.parquet from e2 conflict-heads. Default: config, or all.",
    ),
    heads_k: int = typer.Option(
        0, "--heads-k", help="Top-k (layer, head) cells from --heads, ranked by |effect|.",
    ),
    sites: str = typer.Option("", "--sites", help="Comma-separated resid,attn. Default: config."),
    loci: str = typer.Option("", "--loci", help="Comma-separated condition,assign. Default: config."),
    directions: str = typer.Option(
        "", "--directions", help="Comma-separated live_into_dead,dead_into_live. Default: config.",
    ),
    model: str | None = typer.Option(None, "--model", help="Model config, replacing the campaign model."),
) -> None:
    """Run patch, probe, and head knockout. Downloads the pinned revision unless --offline."""
    from rc.run.model import load, load_cfg

    cfg = _read_yaml(config)
    facts_name = model or str(cfg["model"])
    items = Path(str(cfg["items"]))
    pairs = group_pairs(load_exec_records(items))
    cap = n_pairs if n_pairs > 0 else max_pairs
    if cap > 0:
        pairs = pairs[:cap]
    if not pairs:
        raise typer.BadParameter(f"no exec_status pairs in {items}")
    facts = model_facts(facts_name)
    try:
        grid = resolve_grid(
            cfg, layers=layers, n_pairs=len(pairs), sites=sites, loci=loci, directions=directions,
            heads=heads, heads_k=heads_k, n_model_layers=int(facts["n_layers"]),
            n_model_heads=int(facts["n_heads"]),
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    chosen = grid["heads"]
    if chosen["mode"] == "count":
        raise typer.BadParameter(chosen["note"])
    mcfg = load_cfg(facts_name, device=device)
    loaded = load(mcfg, local_files_only=offline)
    manifest = write_manifest(out, {
        **cfg, "command": "exec-status run", "device": device, "n_pairs": len(pairs),
        "layers": grid["layers"], "sites": grid["sites"], "loci": grid["loci"],
        "directions": grid["directions"], "heads": chosen["note"],
    })
    summary = run_all(
        loaded, pairs, out, layers=grid["layers"], prompt_id=str(cfg.get("prompt_id") or "P1b"),
        sites=grid["sites"], loci=grid["loci"], directions=grid["directions"],
        heads=None if chosen["mode"] == "all" else list(chosen["cells"]), echo=typer.echo,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    finish_manifest(manifest)
    typer.echo(f"wrote {out} ({summary['n_pairs']} pairs)")


def run_all(
    loaded, pairs, out: Path, *, layers: Sequence[int], prompt_id: str,
    sites: Sequence[str] = SITES, loci: Sequence[str] = LOCI, directions: Sequence[str] = DIRECTIONS,
    heads: Sequence[tuple[int, int]] | None = None, echo: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Capture once per program, patch the requested grid, fit the probe, then knock out heads.

    ``heads`` None knocks out every head at each selected layer. An empty list skips knockout.
    A list of ``(layer, head)`` cells knocks out only those cells.
    """
    out.mkdir(parents=True, exist_ok=True)
    probe_x: list[np.ndarray] = []
    probe_y: list[int] = []
    probe_fam: list[str] = []
    patch_path = out / "patch.jsonl"
    head_path = out / "heads.jsonl"
    n_patch = n_head = 0
    site_names = list(sites)
    locus_names = list(loci)
    direction_names = set(directions)
    capture_sites_needed = list(dict.fromkeys([*site_names, "resid"]))
    span_loci = list(dict.fromkeys([*locus_names, "assign", "condition"]))
    head_pairs: list[tuple[int, int]]
    if heads is None:
        head_pairs = [(int(layer), head) for layer in layers for head in range(int(loaded.n_heads))]
    else:
        head_pairs = [(int(layer), int(head)) for layer, head in heads]
    patch_directions = (
        ("live_into_dead", "live", "dead"),
        ("dead_into_live", "dead", "live"),
    )
    for index, pair in enumerate(pairs):
        live, dead = pair["live"], pair["dead"]
        v = int(live.v3["v"])
        baseline = int(live.v3["baseline"])
        captured = {}
        ids = {}
        spans = {}
        for role, rec in (("live", live), ("dead", dead)):
            ids[role] = _prompt_ids(loaded.tok, rec.item.program, prompt_id)
            captured[role] = capture_sites(loaded, ids[role], layers, capture_sites_needed)
            spans[role] = {
                locus: _span(loaded.tok, rec.item.program, "assign" if locus == "assign" else "condition", prompt_id)
                for locus in span_loci
            }
            last = spans[role]["assign"][-1]
            resid_rows = []
            for layer in layers:
                h = captured[role][("resid", layer)]
                resid_rows.append(h[0, last].float().cpu().numpy())
            probe_x.append(np.stack(resid_rows, axis=0))
            probe_y.append(1 if role == "live" else 0)
            probe_fam.append(str(rec.item.family_id))
        for locus in locus_names:
            live_pos, dead_pos = spans["live"][locus], spans["dead"][locus]
            if not live_pos or len(live_pos) != len(dead_pos):
                continue
            for layer in layers:
                for site in site_names:
                    for direction, src, tgt in patch_directions:
                        if direction not in direction_names:
                            continue
                        src_pos = spans[src][locus]
                        tgt_pos = spans[tgt][locus]
                        values = captured[src][(site, layer)][0, src_pos]
                        with _patched(loaded, layer, site, tgt_pos, values):
                            graded = graded_continuations(loaded, ids[tgt], v, baseline)
                        row = {
                            "pair_id": live.pair_id, "family_id": live.item.family_id,
                            "tier": live.v3["tier"], "direction": direction, "locus": locus,
                            "layer": int(layer), "site": site, **graded,
                        }
                        with patch_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(row, sort_keys=True) + "\n")
                        n_patch += 1
        for role, rec in (("live", live), ("dead", dead)):
            queries, keys = spans[role]["assign"], spans[role]["condition"]
            if not queries or not keys:
                continue
            for layer, head in head_pairs:
                with _head_block(loaded, layer, head, queries, keys):
                    graded = graded_continuations(loaded, ids[role], v, baseline)
                row = {
                    "pair_id": rec.pair_id, "family_id": rec.item.family_id, "tier": rec.v3["tier"],
                    "role": role, "layer": int(layer), "head": int(head), **graded,
                }
                with head_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
                n_head += 1
        echo(f"pair {index + 1}/{len(pairs)}")
    acts = np.stack(probe_x, axis=0) if probe_x else np.zeros((0, len(layers), 1))
    probe_rows = probe_layers(acts, np.asarray(probe_y), probe_fam) if probe_x else []
    (out / "probe.json").write_text(json.dumps(probe_rows, indent=2) + "\n", encoding="utf-8")
    return {"n_pairs": len(pairs), "n_patch_rows": n_patch, "n_head_rows": n_head, "n_probe_layers": len(probe_rows)}


def _patched(loaded, layer: int, site: str, positions: Sequence[int], values):
    from rc.run import hooks

    if site == "resid":
        return hooks.patch_resid(loaded, layer, positions, values)
    return hooks.patch_component(loaded, layer, "attn", positions, values)


def _head_block(loaded, layer: int, head: int, query_positions: Sequence[int], key_positions: Sequence[int]):
    from contextlib import contextmanager

    @contextmanager
    def _cm():
        handles = []

        def hook(module, args, kwargs):
            hidden = kwargs.get("hidden_states")
            if hidden is None and args:
                hidden = args[0]
            mask = kwargs.get("attention_mask")
            if mask is None or getattr(mask, "dim", lambda: 0)() != 4:
                if hidden is None:
                    return None
                dtype = hidden.dtype if hidden.dtype.is_floating_point else hidden.dtype
                mask = causal_additive_mask(hidden.shape[0], hidden.shape[1], dtype, hidden.device)
            kwargs = dict(kwargs)
            kwargs["attention_mask"] = knockout_mask(
                mask, query_positions, key_positions, head, int(loaded.n_heads),
            )
            return args, kwargs

        try:
            handles.append(loaded.attn(layer).register_forward_pre_hook(hook, with_kwargs=True))
            yield
        finally:
            for handle in handles:
                handle.remove()

    return _cm()
