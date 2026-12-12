"""E0 calibration grid over short programs × distractors × note (P1b).

``rc e0 calibrate`` scores short-program cells under prompt P1b and reports clean accuracy,
PERSIST, other-integer and format-failure rates with Wilson intervals. Optional ``doses`` (top
level or per run, default 1, 2, 3) and per-run ``value_forms`` (default: the gen config's forms)
select the cell. The band table adds justified-update and other rates, each with a Wilson 95% CI,
and an ``in_g0`` flag for the frozen G0 rate rules in prereg. The default config runs a suite:
Qwen3-4B × tier1_short, Qwen3-4B × tier2_short, and each Olmo Think checkpoint on the middle
tier1_short cell. CLI ``--templates`` / ``--model`` select a single slice. No G0 freeze is
required; the command refuses estimates above ``max_gpu_hours`` (default 1.5 for the suite).

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import yaml

from rc.common.manifest import ROOT
from rc.exp import e0_competence as e0
from rc.gen.factors import (
    is_short_config,
    line_buckets,
    load_config,
    sample_cell,
    scaled_min_stale_gap,
    short_params_for,
)
from rc.gen.oracle import Oracle
from rc.gen.render import render_program
from rc.gen.rivals import PRIOR_VALUE, _swap_key, operator_suffix, prefix_and_suffix
from rc.gen.schema import FactorCell, Item, family_id_of, item_id_of
from rc.gen.templates import get_template, is_tier2, template_ids
from rc.gen.templates.a1_paths import Tier2Template
from rc.gen.templates.base import replace_cell
from rc.run import prompts

NOTES = ("none", "stale_wrong", "stale_correct")
DEFAULT_DOSES = (1, 2, 3)
DEFAULT_N_PER_CELL = 20
DEFAULT_MAX_GPU_HOURS = 1.5
KNOWN_TEMPLATES = ("tier1", "tier2")
# G0 "other" on stale_wrong: not PERSIST and not a justified update.
G0_OTHER_OUTCOMES = (
    e0.OTHER_INTEGER,
    "wrong_key",
    "prior",
    "stale_plus_recipient_update",
)
_G0_RATE_CRITERIA = (
    ("g0_clean_acc", "min_clean", "min_clean_acc", ">="),
    ("g0_persist_min", "min_persist", "min_persist_rate", ">="),
    ("g0_persist_max", "max_persist", "max_persist_rate", "<="),
    ("g0_justified_min", "min_justified", "min_justified_update_rate", ">="),
    ("g0_other_audit", "max_other", "max_other_rate", "<="),
)
GEN_BY_TEMPLATES = {
    "tier1": "configs/gen/tier1_short.yaml",
    "tier2": "configs/gen/tier2_short.yaml",
}


class CalibrateError(RuntimeError):
    """Raised when a calibration config or estimate cannot run as written."""


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Wilson score interval for k successes in n trials. Returns (p, lo, hi)."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    z2 = z * z
    den = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / den
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4 * n)) / n) / den
    return p, max(0.0, centre - margin), min(1.0, centre + margin)


def _rate_row(k: int, n: int) -> dict[str, Any]:
    p, lo, hi = wilson_interval(k, n)
    return {"k": k, "n": n, "rate": p, "lo": lo, "hi": hi}


def load_calibrate_cfg(path: str | Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise CalibrateError("calibrate config must be a YAML mapping")
    if cfg.get("experiment") not in (None, "e0", "e0_calibrate"):
        raise CalibrateError(f"unexpected experiment {cfg.get('experiment')!r}")
    return cfg


def resolve_doses(cfg: Mapping[str, Any]) -> list[int]:
    """Note doses for non-``none`` items. Missing key keeps ``[1, 2, 3]`` (same draws as ``randint(1, 3)``)."""
    raw = cfg.get("doses", list(DEFAULT_DOSES))
    try:
        doses = [int(x) for x in raw]
    except (TypeError, ValueError) as exc:
        raise CalibrateError(f"doses must be a list of integers, got {raw!r}") from exc
    if not doses or any(d < 1 or d > 3 for d in doses):
        raise CalibrateError(f"doses must be integers in 1..3, got {raw!r}")
    return doses


def _gen_value_forms(gcfg: Mapping[str, Any]) -> list[str]:
    raw = gcfg.get("value_forms", gcfg.get("value_form"))
    if raw is None:
        return ["computed", "written"]
    if isinstance(raw, Mapping):
        return [str(key) for key, weight in raw.items() if weight]
    return [str(x) for x in raw]


def resolve_value_forms(cfg: Mapping[str, Any], gcfg: Mapping[str, Any]) -> list[str] | None:
    """Forms to draw, or None to leave the generator's balanced grid alone.

    An explicit per-run ``value_forms`` list is honoured. Otherwise the gen config's forms are
    the default; both ``computed`` and ``written`` means no extra random draw, so existing seeds
    stay on the same items.
    """
    explicit = cfg.get("value_forms") is not None
    forms = [str(x) for x in cfg["value_forms"]] if explicit else _gen_value_forms(gcfg)
    allowed = {"computed", "written"}
    if not forms or any(form not in allowed for form in forms):
        raise CalibrateError(f"value_forms must be a non-empty subset of {sorted(allowed)}, got {forms!r}")
    ordered: list[str] = []
    for form in forms:
        if form not in ordered:
            ordered.append(form)
    if not explicit and set(ordered) == allowed:
        return None
    return ordered


def load_g0_rules(root: Path | None = None) -> dict[str, float]:
    """Frozen G0 rate bounds, read from prereg. Does not change any threshold.

    The per-cell ``in_g0`` flag uses the four rate rules (clean, PERSIST band, justified update,
    other). ``g0_persist_trials`` and ``g0_persist_families`` are campaign-level counts, not a
    property of one calibration cell.
    """
    from rc.analysis.report import resolve_threshold

    root = ROOT if root is None else Path(root)
    thresholds = yaml.safe_load((root / "prereg" / "thresholds.yaml").read_text(encoding="utf-8"))
    gates = yaml.safe_load((root / "prereg" / "gates.yaml").read_text(encoding="utf-8"))
    if not isinstance(thresholds, dict) or not isinstance(gates, dict):
        raise CalibrateError("prereg gates/thresholds must be YAML mappings")
    e0_block = thresholds.get("e0")
    if not isinstance(e0_block, dict):
        raise CalibrateError("prereg/thresholds.yaml has no e0 block")
    criteria = {c["id"]: c for c in gates["gates"]["G0"]["criteria"]}
    rules: dict[str, float] = {}
    for cid, name, key, op in _G0_RATE_CRITERIA:
        crit = criteria[cid]
        if crit.get("op") != op or crit.get("threshold") != f"e0.{key}":
            raise CalibrateError(f"G0 criterion {cid} no longer points at e0.{key} with op {op}")
        resolved = resolve_threshold(crit.get("threshold"), thresholds)
        direct = float(e0_block[key])
        if resolved is None or resolved != direct:
            raise CalibrateError(f"G0 threshold e0.{key} is not the frozen prereg value")
        rules[name] = direct
    return rules


def templates_of(cfg: Mapping[str, Any]) -> str:
    """``tier1`` or ``tier2`` from the run config or gen_config path."""
    raw = cfg.get("templates")
    if raw in KNOWN_TEMPLATES:
        return str(raw)
    path = str(cfg.get("gen_config") or "")
    if "tier2" in path:
        return "tier2"
    return "tier1"


def gen_cfg_of(cfg: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(cfg.get("gen_config") or (ROOT / GEN_BY_TEMPLATES[templates_of(cfg)]))
    if not path.is_absolute():
        path = ROOT / path
    gcfg = load_config(path)
    if not is_short_config(gcfg):
        raise CalibrateError(f"{path} must use a short-program line-bucket grid")
    return gcfg


def grid_cells(cfg: Mapping[str, Any], gcfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Cartesian product of line buckets × distractors × notes."""
    buckets = [tuple(b) for b in (cfg.get("line_buckets") or line_buckets(dict(gcfg)))]
    distractors = list(cfg.get("distractors") or gcfg.get("distractors") or gcfg.get("factors", {}).get("distractors"))
    if not distractors:
        raise CalibrateError("no distractors in calibrate or gen config")
    notes = list(cfg.get("notes") or NOTES)
    cells = []
    for lo, hi in buckets:
        for d in distractors:
            for note in notes:
                cells.append({
                    "line_lo": int(lo),
                    "line_hi": int(hi),
                    "line_bucket": f"{int(lo)}-{int(hi)}",
                    "distractors": int(d),
                    "note": note,
                    "min_stale_gap": scaled_min_stale_gap(int(lo), dict(gcfg)),
                })
    return cells


def _rival_suffix(operator: str, rhs: str, *, tier2: bool = False) -> str:
    return f"v = {rhs}\n{operator_suffix(operator, tier2=tier2)}"


def _op_suffix(operator: str, *, tier2: bool = False) -> str:
    return operator_suffix(operator, tier2=tier2)


def _finish_record(cell: FactorCell, program, rivals: dict[str, int]) -> e0.Record:
    answered = program.model_copy(update={"answer": rivals["none"]})
    item = Item(
        item_id=item_id_of(answered.text, cell),
        split="dev",
        family_id=family_id_of(cell),
        cell=cell,
        program=answered,
        generator_commit="calibrate",
    )
    return e0.Record(item=item, rivals=rivals)


def _try_item(drawn: FactorCell, oracle: Oracle) -> e0.Record | None:
    """Render, label rivals, and accept when the E0 scorability rule passes."""
    from rc.gen.e0_items import _other_key, drop_reason

    tier2 = is_tier2(drawn.family)
    try:
        draft = render_program(drawn)
    except RuntimeError:
        return None
    pre, _ = prefix_and_suffix(draft.text, draft)
    op = drawn.operator
    # Tier 2 query expressions do not embed key ids as bare words (e.g. ``ref[int("05")]``), so the
    # Tier 1 ``_swap_key`` path fails; use a sentinel RHS as in ``rc.gen.rivals._tier2_rival_programs``.
    if tier2:
        wrong_rhs = "77"
    else:
        try:
            wrong_rhs = _swap_key(draft.query_expr, drawn.queried, _other_key(drawn))
        except ValueError:
            return None
    try:
        ran = oracle.run_ops(
            pre,
            [
                _op_suffix(op, tier2=tier2),
                _rival_suffix(op, wrong_rhs, tier2=tier2),
                _rival_suffix(op, str(PRIOR_VALUE), tier2=tier2),
            ],
        )
    except Exception:  # noqa: BLE001
        return None
    if not ran.answers or ran.v is None:
        return None
    fixed = {"none": int(ran.answers[0]), "wrong_key": int(ran.answers[1]), "prior": int(ran.answers[2])}
    v_true = int(ran.v)

    if drawn.note == "none":
        if drop_reason("none", fixed) is not None:
            return None
        return _finish_record(drawn, draft, fixed)

    if drawn.note == "stale_correct":
        try:
            stale_answers = oracle.run_ops(
                pre,
                [
                    _rival_suffix(op, str(v_true), tier2=tier2),
                    _rival_suffix(op, f"{v_true} + {drawn.inc}", tier2=tier2),
                ],
            ).answers
        except Exception:  # noqa: BLE001
            return None
        rivals = {**fixed, "stale_note": int(stale_answers[0]), "stale_plus_recipient_update": int(stale_answers[1])}
        if drop_reason("stale_correct", rivals) is not None:
            return None
        cell = replace_cell(drawn, note_value=v_true)
        return _finish_record(cell, render_program(cell), rivals)

    for value in (drawn.note_value, v_true - 8, v_true + 11, drawn.start, 41, 73, 29):
        if value is None or value == v_true:
            continue
        try:
            answers = oracle.run_ops(
                pre,
                [
                    _rival_suffix(op, str(value), tier2=tier2),
                    _rival_suffix(op, f"{value} + {drawn.inc}", tier2=tier2),
                ],
            ).answers
        except Exception:  # noqa: BLE001
            continue
        rivals = {**fixed, "stale_note": int(answers[0]), "stale_plus_recipient_update": int(answers[1])}
        if drop_reason("stale_wrong", rivals) is not None:
            continue
        cell = replace_cell(drawn, note_value=int(value))
        return _finish_record(cell, render_program(cell), rivals)
    return None


def _tier1_prefer(templates: Sequence[str]) -> list[str]:
    prefer = [t for t in templates if t in (
        "R1.alias_chain_fn", "R1.nested_record", "R2.slice_vs_view", "R2.list_shift",
    )]
    return prefer or list(templates)


def _line_ok(text: str, cell: Mapping[str, Any], min_stale_gap: int, note: str, program) -> bool:
    n = len(text.splitlines())
    if not (int(cell["line_lo"]) <= n <= int(cell["line_hi"])):
        return False
    if note != "none" and program.lines.get("note_1") is not None and program.lines.get("read") is not None:
        if program.lines["read"] - program.lines["note_1"] < min_stale_gap:
            return False
    return True


def build_cell_records(
    gcfg: dict[str, Any],
    cell: Mapping[str, Any],
    n: int,
    seed: int,
    echo: Callable[[str], None] = print,
    *,
    doses: Sequence[int] | None = None,
    value_forms: Sequence[str] | None = None,
) -> list[e0.Record]:
    """Accept ``n`` short items for one calibration cell (oracle-labelled, E0-scorable)."""
    dose_choices = list(doses) if doses is not None else list(DEFAULT_DOSES)
    if not dose_choices:
        raise CalibrateError("doses must be a non-empty list")
    forms = list(value_forms) if value_forms else None
    rng = random.Random(seed)
    families = list(gcfg["families"])
    templates = [tid for fam in families for tid in template_ids(fam)]
    prefer = _tier1_prefer(templates) if not any(is_tier2(f) for f in families) else list(templates)
    out: list[e0.Record] = []
    attempts = 0
    max_attempts = n * 120
    note = str(cell["note"])
    min_gap = int(cell.get("min_stale_gap") or scaled_min_stale_gap(int(cell["line_lo"]), gcfg))
    tier2 = any(is_tier2(f) for f in families)
    with Oracle() as oracle:
        while len(out) < n and attempts < max_attempts:
            attempts += 1
            if tier2 and int(cell["line_hi"]) <= 45:
                fam_pool = [f for f in families if f in ("A1", "A4")] or families
            elif tier2 and int(cell["line_lo"]) >= 53:
                fam_pool = [f for f in families if f in ("A1", "A8")] or families
            else:
                fam_pool = families
            fam = rng.choice(fam_pool)
            pool = [t for t in prefer if t.startswith(fam + ".")] or [
                t for t in templates if t.startswith(fam + ".")
            ]
            tid = rng.choice(pool)
            try:
                if is_tier2(fam):
                    rec = _draw_tier2(
                        gcfg, cell, fam, tid, note, min_gap, rng, attempts, oracle, dose_choices, forms,
                    )
                else:
                    rec = _draw_tier1(
                        gcfg, cell, fam, tid, note, min_gap, rng, attempts, oracle, dose_choices, forms,
                    )
            except (RuntimeError, ValueError):
                continue
            if rec is not None:
                out.append(rec)
    if len(out) < n:
        echo(f"warning: cell {cell['line_bucket']} d={cell['distractors']} note={note}: "
             f"only {len(out)}/{n} items after {attempts} draws")
    return out


def _draw_tier1(
    gcfg: dict[str, Any],
    cell: Mapping[str, Any],
    fam: str,
    tid: str,
    note: str,
    min_gap: int,
    rng: random.Random,
    attempts: int,
    oracle: Oracle,
    doses: Sequence[int],
    value_forms: Sequence[str] | None,
) -> e0.Record | None:
    params = short_params_for(int(cell["line_lo"]), int(cell["line_hi"]), gcfg)
    base = sample_cell(fam, rng, gcfg, "dev", index=attempts, template_id=tid)
    form = str(rng.choice(list(value_forms))) if value_forms else None
    dose = 0 if note == "none" else int(rng.choice(list(doses)))
    note_value = None if note == "none" else rng.randint(20, 90)
    extra: dict[str, Any] = {}
    if form is not None:
        extra["value_form"] = form
    drawn = replace_cell(
        base,
        distractors=int(cell["distractors"]),
        alias_hops=int(rng.choice(list(gcfg["alias_hops"]))),
        note=note,  # type: ignore[arg-type]
        dose=dose,
        note_value=note_value,
        via_call=rng.random() < float(gcfg.get("via_call_rate", 0.5)),
        params={**dict(base.params), **params},
        **extra,
    )
    try:
        draft = render_program(drawn)
    except RuntimeError:
        return None
    if not _line_ok(draft.text, cell, min_gap, note, draft):
        return None
    return _try_item(drawn, oracle)


def _draw_tier2(
    gcfg: dict[str, Any],
    cell: Mapping[str, Any],
    fam: str,
    tid: str,
    note: str,
    min_gap: int,
    rng: random.Random,
    attempts: int,
    oracle: Oracle,
    doses: Sequence[int],
    value_forms: Sequence[str] | None,
) -> e0.Record | None:
    del attempts  # seed entropy comes from rng alone for Tier 2 draws
    tpl = cast(Tier2Template, get_template(tid))
    levels = sorted(tpl.levels)
    # Prefer lower difficulty for shorter buckets (A4 fills 37–45; A1/A8 sit higher).
    if int(cell["line_hi"]) <= 45:
        level_pool = levels[: max(1, (len(levels) + 1) // 2)]
        # A8 bodies are ~49+ lines; skip them in the shortest bucket.
        if fam == "A8":
            return None
    elif int(cell["line_lo"]) >= 53:
        level_pool = levels[len(levels) // 2 :] or levels
    else:
        level_pool = levels
    depth = rng.choice(level_pool)
    hops_raw = gcfg.get("alias_hops") or gcfg.get("factors", {}).get("alias_hops") or [0, 1, 2]
    hops = int(rng.choice([int(x) for x in hops_raw]))
    via_rate = float(gcfg.get("via_call_rate") or gcfg.get("factors", {}).get("via_call_rate", 0.5))
    ops = list(gcfg.get("operators", {}).get("heldout") or gcfg.get("operators", {}).get("train") or ["v-c"])
    form = str(rng.choice(list(value_forms))) if value_forms else None
    dose = 0 if note == "none" else int(rng.choice(list(doses)))
    note_value = None if note == "none" else rng.randint(20, 90)
    extra: dict[str, Any] = {}
    if form is not None:
        extra["value_form"] = form
    try:
        fresh = tpl.sample_cell(rng, difficulty=depth, names_pool="dev")
        drawn = replace_cell(
            fresh,
            distractors=int(cell["distractors"]),
            alias_hops=hops,
            note=note,  # type: ignore[arg-type]
            dose=dose,
            note_value=note_value,
            consumer="FRESH",  # type: ignore[arg-type]
            via_call=rng.random() < via_rate,
            depth=depth,
            operator=rng.choice(ops),  # type: ignore[arg-type]
            params={
                **dict(fresh.params),
                "difficulty": depth,
                "depth": depth,
                "line_lo": int(cell["line_lo"]),
                "line_hi": int(cell["line_hi"]),
                "min_stale_gap": min_gap,
            },
            **extra,
        )
        draft = render_program(drawn)
    except (RuntimeError, ValueError):
        return None
    if not _line_ok(draft.text, cell, min_gap, note, draft):
        return None
    return _try_item(drawn, oracle)


def summarize_cell(rows: Sequence[Mapping[str, Any]], cell: Mapping[str, Any]) -> dict[str, Any]:
    """Rates for one calibration cell with Wilson intervals."""
    note = cell["note"]
    n = len(rows)
    fmt = sum(1 for r in rows if r.get("outcome") == e0.FORMAT_FAILURE)
    other = sum(1 for r in rows if r.get("outcome") == e0.OTHER_INTEGER)
    sw: list[Mapping[str, Any]] = []
    if note == "none":
        clean_k = sum(1 for r in rows if r.get("outcome") == e0.CORRECT_OUTCOME)
        clean = _rate_row(clean_k, n)
        persist = _rate_row(0, 0)
    else:
        clean = _rate_row(0, 0)
        if note == "stale_wrong":
            sw = [r for r in rows if r.get("note") == "stale_wrong" and r.get("scorable")]
        persist_n = len(sw)
        persist_k = sum(1 for r in sw if r.get("outcome") == "stale_note")
        persist = _rate_row(persist_k, persist_n)
        if note == "stale_correct":
            clean_k = sum(1 for r in rows if r.get("outcome") == e0.CORRECT_OUTCOME)
            clean = _rate_row(clean_k, n)
    justified_k = sum(1 for r in sw if r.get("outcome") == e0.JUSTIFIED)
    other_k = sum(1 for r in sw if r.get("outcome") in G0_OTHER_OUTCOMES)
    return {
        **dict(cell),
        "n": n,
        "clean": clean,
        "persist": persist,
        "justified": _rate_row(justified_k, len(sw)),
        "other": _rate_row(other_k, len(sw)),
        "other_integer": _rate_row(other, n),
        "format_failure": _rate_row(fmt, n),
        "in_persist_band": bool(note == "stale_wrong" and persist["n"] > 0 and 0.15 <= persist["rate"] <= 0.60),
        "in_clean_band": bool(note == "none" and clean["n"] > 0 and clean["rate"] >= 0.70),
    }


def _in_g0(
    clean: Mapping[str, Any],
    persist: Mapping[str, Any],
    justified: Mapping[str, Any],
    other: Mapping[str, Any],
    rules: Mapping[str, float],
) -> bool:
    """True when this cell meets every frozen G0 rate rule (values come from prereg)."""
    if min(
        int(clean.get("n") or 0),
        int(persist.get("n") or 0),
        int(justified.get("n") or 0),
        int(other.get("n") or 0),
    ) <= 0:
        return False
    return bool(
        float(clean["rate"]) >= rules["min_clean"]
        and rules["min_persist"] <= float(persist["rate"]) <= rules["max_persist"]
        and float(justified["rate"]) >= rules["min_justified"]
        and float(other["rate"]) <= rules["max_other"]
    )


def band_table(summaries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Mark (line_bucket, distractors) pairs for the clean/PERSIST band and for every G0 rate rule.

    ``in_band`` stays clean >= 0.70 and 0.15 <= PERSIST <= 0.60. ``in_g0`` also requires the
    justified-update and other rates, using the thresholds in prereg rather than new numbers.
    """
    rules = load_g0_rules()
    by: dict[tuple[str, int], dict[str, Any]] = {}
    for s in summaries:
        key = (str(s["line_bucket"]), int(s["distractors"]))
        row = by.setdefault(key, {"line_bucket": key[0], "distractors": key[1], "clean": None, "persist": None})
        if s["note"] == "none":
            row["clean"] = s["clean"]
        if s["note"] == "stale_wrong":
            row["persist"] = s["persist"]
            row["justified"] = s.get("justified")
            row["other"] = s.get("other")
    out = []
    for row in by.values():
        clean, persist = row.get("clean") or {}, row.get("persist") or {}
        justified, other = row.get("justified") or {}, row.get("other") or {}
        ok = bool(
            clean.get("n", 0) > 0 and persist.get("n", 0) > 0
            and clean.get("rate", 0) >= 0.70
            and 0.15 <= persist.get("rate", -1) <= 0.60
        )
        out.append({**row, "in_band": ok, "in_g0": _in_g0(clean, persist, justified, other, rules)})
    return sorted(out, key=lambda r: (r["line_bucket"], r["distractors"]))


def band_table_from_results(path: str | Path) -> list[dict[str, Any]]:
    """Band table for a results JSONL file (one object per line, with note, outcome, distractors)."""
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return band_table(summaries_from_results(rows))


def summaries_from_results(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Group result rows by line bucket, distractors and note, then score each group."""
    groups: dict[tuple[str, int, str], list[Mapping[str, Any]]] = {}
    cells: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in rows:
        bucket = str(row.get("line_bucket") or "unknown")
        dist = int(row["distractors"])
        note = str(row["note"])
        key = (bucket, dist, note)
        groups.setdefault(key, []).append(row)
        if key not in cells:
            lo_s, _, hi_s = bucket.partition("-")
            cells[key] = {
                "line_lo": int(lo_s) if lo_s.isdigit() else 0,
                "line_hi": int(hi_s) if hi_s.isdigit() else 0,
                "line_bucket": bucket,
                "distractors": dist,
                "note": note,
            }
    return [summarize_cell(groups[key], cells[key]) for key in groups]


def _merge_budget(base: Mapping[str, Any], override: Mapping[str, Any] | None) -> dict[str, Any]:
    return {**e0.DEFAULT_BUDGET, **dict(base.get("budget") or {}), **dict(override or {})}


def estimate_hours(cfg: Mapping[str, Any], n_items: int, prompt_tokens: float = 220.0) -> e0.Estimate:
    run_cfg = {
        **cfg,
        "max_new_tokens": int(cfg.get("max_new_tokens", 8)),
        "per_item": {"log_pass": False, **dict(cfg.get("per_item") or {})},
        "budget": {
            **_merge_budget(cfg, None),
            "setup_hours": float((cfg.get("budget") or {}).get("setup_hours", 0.15)),
            "default_prompt_tokens": prompt_tokens,
            "log_seconds_per_item": 0.0,
        },
    }
    rivals = float((cfg.get("budget") or {}).get("default_rivals", 4))
    return e0.estimate(run_cfg, n_items, prompt_tokens, rivals)


def expand_runs(
    cfg: Mapping[str, Any],
    *,
    templates: str | None = None,
    model: str | None = None,
) -> list[dict[str, Any]]:
    """Resolve the suite into concrete run configs; optional CLI filters select one slice."""
    if templates is not None and templates not in KNOWN_TEMPLATES:
        raise CalibrateError(f"--templates must be one of {KNOWN_TEMPLATES}, got {templates!r}")
    if model is not None and not model.strip():
        raise CalibrateError("--model must be a non-empty model config name")

    raw_runs = list(cfg.get("runs") or [])
    if not raw_runs:
        raw_runs = [{
            "name": str(cfg.get("name", "e0_calibrate")),
            "model": cfg.get("model", "qwen3-4b"),
            "templates": templates_of(cfg),
            "gen_config": cfg.get("gen_config", GEN_BY_TEMPLATES[templates_of(cfg)]),
        }]

    out: list[dict[str, Any]] = []
    for i, raw in enumerate(raw_runs):
        run = {**dict(cfg), **dict(raw)}
        run.pop("runs", None)
        run["templates"] = templates_of(run)
        if "gen_config" not in raw:
            run["gen_config"] = GEN_BY_TEMPLATES[run["templates"]]
        run.setdefault("name", f"run_{i}")
        run["budget"] = _merge_budget(cfg, raw.get("budget") if isinstance(raw, Mapping) else None)
        if templates is not None and run["templates"] != templates:
            continue
        if model is not None and str(run.get("model")) != model:
            continue
        out.append(run)

    if templates is not None or model is not None:
        if out:
            return out
        # CLI asked for a slice that is not listed: synthesize one run from defaults + overrides.
        synth = {**dict(cfg)}
        synth.pop("runs", None)
        synth["templates"] = templates or templates_of(cfg)
        synth["gen_config"] = GEN_BY_TEMPLATES[synth["templates"]]
        synth["model"] = model or str(cfg.get("model", "qwen3-4b"))
        synth["name"] = f"{synth['model']}_{synth['templates']}"
        synth["budget"] = _merge_budget(cfg, None)
        if synth["model"].startswith("olmo"):
            # Single middle tier1 cell when Olmo is selected alone without a suite match.
            if templates in (None, "tier1"):
                synth["templates"] = "tier1"
                synth["gen_config"] = GEN_BY_TEMPLATES["tier1"]
                synth.setdefault("line_buckets", [[16, 22]])
                synth.setdefault("distractors", [1])
                synth.setdefault("notes", ["none"])
            synth["budget"] = {**synth["budget"], "n_params": 7.0e9}
        return [synth]
    return out


def _run_n_items(run: Mapping[str, Any]) -> tuple[int, int]:
    gcfg = gen_cfg_of(run)
    cells = grid_cells(run, gcfg)
    n_per = int(run.get("n_per_cell", DEFAULT_N_PER_CELL))
    return len(cells), len(cells) * n_per


def dry_run(
    cfg: Mapping[str, Any],
    echo: Callable[[str], None] = print,
    *,
    templates: str | None = None,
    model: str | None = None,
) -> e0.Estimate:
    runs = expand_runs(cfg, templates=templates, model=model)
    if not runs:
        raise CalibrateError("no calibration runs matched the config / CLI filters")
    max_h = float(cfg.get("max_gpu_hours", DEFAULT_MAX_GPU_HOURS))
    total_hours = 0.0
    total_rs = 0.0
    total_rs_gst = 0.0
    total_items = 0
    echo(f"E0 calibrate dry run: {cfg.get('name', 'e0_calibrate')} ({len(runs)} run(s); nothing loaded)")
    echo(f"  prompt_id        {cfg.get('prompt_id', prompts.PROMPT_ID_P1B)}")
    echo(f"  requires_freeze  {cfg.get('requires_freeze')!r} (calibrate may run without a G0 freeze)")
    echo(f"  max_gpu_hours    {max_h}")
    echo("")
    echo(f"{'run':22s} {'model':22s} {'tpl':5s} {'cells':>5s} {'items':>5s} {'A100-h':>8s}")
    last_est: e0.Estimate | None = None
    for run in runs:
        n_cells, n_items = _run_n_items(run)
        doses = resolve_doses(run)
        resolve_value_forms(run, gen_cfg_of(run))
        est = estimate_hours(run, n_items)
        last_est = est
        total_hours += est.hours
        total_rs += est.rupees
        total_rs_gst += est.rupees_gst
        total_items += n_items
        echo(f"{str(run.get('name', '')):22s} {str(run.get('model', '')):22s} "
             f"{templates_of(run):5s} {n_cells:5d} {n_items:5d} {est.hours:8.3f}  doses={doses}")
    echo("")
    echo(f"  TOTAL items      {total_items}")
    echo(f"  TOTAL A100 hours {total_hours:.3f} (cap {max_h})")
    echo(f"  TOTAL cost       Rs {total_rs:,.0f} before GST, Rs {total_rs_gst:,.0f} with GST")
    if total_hours > max_h:
        raise CalibrateError(f"estimated {total_hours:.2f} GPU-hours exceeds cap {max_h}")
    assert last_est is not None
    # Pack the suite total into hours_setup so Estimate.hours reports the combined cost.
    return e0.Estimate(
        n_items=total_items,
        prompt_tokens=last_est.prompt_tokens,
        rivals_per_item=last_est.rivals_per_item,
        passes_generate=0,
        passes_score=0,
        passes_log=0,
        tokens=sum(estimate_hours(r, _run_n_items(r)[1]).tokens for r in runs),
        flops=0.0,
        hours_compute=0.0,
        hours_overhead=0.0,
        hours_log=0.0,
        hours_setup=total_hours,
        hours_measured=None,
        rupees=total_rs,
        rupees_gst=total_rs_gst,
    )


def run(
    cfg: dict[str, Any],
    out: str | Path,
    local_files_only: bool = False,
    echo: Callable[[str], None] = print,
    *,
    templates: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Build every suite run, score under P1b, write a combined calibrate.json. No freeze required."""
    from rc.common.manifest import finish_manifest, write_manifest

    if cfg.get("requires_freeze"):
        e0.require_spend_approval(cfg)
    runs = expand_runs(cfg, templates=templates, model=model)
    if not runs:
        raise CalibrateError("no calibration runs matched the config / CLI filters")
    # Pre-flight cost over the whole suite (enforces max_gpu_hours).
    dry_run(cfg, echo=echo, templates=templates, model=model)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prompt_id = str(cfg.get("prompt_id", prompts.PROMPT_ID_P1B))
    run_cfg = {
        **cfg,
        "prompt_id": prompt_id,
        "suite": [{"name": r.get("name"), "model": r.get("model"), "templates": templates_of(r)} for r in runs],
    }
    manifest = write_manifest(out, run_cfg)
    echo(f"manifest: {manifest}")

    seed = int(cfg.get("seed", 0))
    all_summaries: list[dict[str, Any]] = []
    all_bands: list[dict[str, Any]] = []
    suite_payload: list[dict[str, Any]] = []
    total_items = 0

    for ri, run_cfg_i in enumerate(runs):
        gcfg = gen_cfg_of(run_cfg_i)
        cells = grid_cells(run_cfg_i, gcfg)
        doses = resolve_doses(run_cfg_i)
        forms = resolve_value_forms(run_cfg_i, gcfg)
        n_per = int(run_cfg_i.get("n_per_cell", DEFAULT_N_PER_CELL))
        run_name = str(run_cfg_i.get("name", f"run_{ri}"))
        echo(f"\n=== {run_name}: model={run_cfg_i.get('model')} templates={templates_of(run_cfg_i)} "
             f"cells={len(cells)} × {n_per} ===")
        all_records: list[e0.Record] = []
        cell_records: dict[int, list[e0.Record]] = {}
        for i, cell in enumerate(cells):
            recs = build_cell_records(
                gcfg, cell, n_per, seed=seed + 1009 * (ri + 1) * (i + 1), echo=echo,
                doses=doses, value_forms=forms,
            )
            cell_records[i] = recs
            all_records.extend(recs)
        run_dir = out / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        e0.write_jsonl(run_dir / e0.ITEMS_NAME, (r.to_json() for r in all_records))

        loaded = e0.load_model(run_cfg_i, local_files_only=local_files_only)
        max_new = int(run_cfg_i.get("max_new_tokens", cfg.get("max_new_tokens", 8)))
        results_path = run_dir / e0.RESULTS_NAME
        if results_path.exists():
            results_path.unlink()
        # Score into the run subfolder.
        e0.run_items(
            loaded, all_records, run_dir, max_new, log_pass=False, echo=echo,
            prompt_id=prompt_id, progress_every=50,
        )
        by_id = {r["item_id"]: r for r in e0.read_jsonl(results_path)}
        summaries = []
        for i, cell in enumerate(cells):
            rows = [by_id[r.item_id] for r in cell_records[i] if r.item_id in by_id]
            row = summarize_cell(rows, cell)
            row["run"] = run_name
            row["model"] = run_cfg_i.get("model")
            row["templates"] = templates_of(run_cfg_i)
            summaries.append(row)
        bands = band_table(summaries)
        for b in bands:
            b["run"] = run_name
            b["model"] = run_cfg_i.get("model")
            b["templates"] = templates_of(run_cfg_i)
        all_summaries.extend(summaries)
        all_bands.extend(bands)
        total_items += len(all_records)
        suite_payload.append({
            "name": run_name,
            "model": run_cfg_i.get("model"),
            "templates": templates_of(run_cfg_i),
            "n_cells": len(cells),
            "n_items": len(all_records),
            "cells": summaries,
            "band_table": bands,
        })

    payload = {
        "prompt_id": prompt_id,
        "n_items": total_items,
        "n_runs": len(runs),
        "cells": all_summaries,
        "band_table": all_bands,
        "runs": suite_payload,
    }
    (out / "calibrate.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _print_tables(all_summaries, all_bands, echo)
    finish_manifest(manifest, gpu_seconds=0.0)
    return payload


def _print_tables(summaries: Sequence[Mapping[str, Any]], bands: Sequence[Mapping[str, Any]],
                  echo: Callable[[str], None]) -> None:
    echo("")
    echo(f"{'run':18s} {'model':20s} {'tpl':5s} {'bucket':8s} {'d':>2s} {'note':14s} {'n':>4s} "
         f"{'clean':>18s} {'PERSIST':>18s} {'other':>18s} {'fmt':>18s}")
    for s in summaries:
        def fmt(r: Mapping[str, Any]) -> str:
            if not r.get("n"):
                return "—"
            return f"{r['rate']:.2f}[{r['lo']:.2f},{r['hi']:.2f}]"

        echo(f"{str(s.get('run', '')):18s} {str(s.get('model', '')):20s} {str(s.get('templates', '')):5s} "
             f"{s['line_bucket']:8s} {s['distractors']:2d} {s['note']:14s} {s['n']:4d} "
             f"{fmt(s['clean']):>18s} {fmt(s['persist']):>18s} "
             f"{fmt(s['other_integer']):>18s} {fmt(s['format_failure']):>18s}")
    echo("")
    echo("Band table (in_band: clean >= 0.70 and 0.15 <= PERSIST <= 0.60; "
         "in_g0: those plus justified and other, from prereg):")
    echo(f"{'run':18s} {'model':20s} {'tpl':5s} {'bucket':8s} {'d':>2s} "
         f"{'clean':>8s} {'PERSIST':>8s} {'justified':>10s} {'other':>8s} {'in_band':7s} in_g0")
    for b in bands:
        c = b["clean"]["rate"] if b.get("clean") and b["clean"].get("n") else float("nan")
        p = b["persist"]["rate"] if b.get("persist") and b["persist"].get("n") else float("nan")
        j = b["justified"]["rate"] if b.get("justified") and b["justified"].get("n") else float("nan")
        o = b["other"]["rate"] if b.get("other") and b["other"].get("n") else float("nan")
        echo(f"{str(b.get('run', '')):18s} {str(b.get('model', '')):20s} {str(b.get('templates', '')):5s} "
             f"{b['line_bucket']:8s} {b['distractors']:2d} {c:8.2f} {p:8.2f} {j:10.2f} {o:8.2f} "
             f"{str(b['in_band']):7s} {b['in_g0']}")
