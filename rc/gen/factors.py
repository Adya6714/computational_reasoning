"""Sample the factor grid for Tier 1 (configs/gen/tier1.yaml) into FactorCell recipes.

Categorical factors (alias, consumer, note, value_form, target in {queried, other}) are enumerated as one
48-cell grid and cycled by ``index``, so every combination appears equally often (within one) per family.
Numeric and structural factors (start, inc, distractors, alias_hops, via_call, dose, operator, keys, template)
are drawn from the config ranges with the caller's ``random.Random``.
"""
from __future__ import annotations

import itertools
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import yaml

from rc.gen.names import NAMES_FILE, group, n_slots, name_pool  # noqa: F401  (re-exported)
from rc.gen.schema import FactorCell, FamilySpec
from rc.gen.templates import NESTED_TEMPLATE, get_template, is_tier2, template_ids
from rc.gen.templates.a1_paths import Tier2Template

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "gen"
DEFAULT_CONFIG = CONFIG_DIR / "tier1.yaml"

ALIAS = ("alias", "copy")
CONSUMER = ("FRESH", "SNAPSHOT")
NOTE = ("none", "stale_wrong", "stale_correct")
VALUE_FORM = ("computed", "written")
TARGET = ("queried", "other")
# Fastest-varying factor last, so consecutive indices alternate between queried and other targets.
GRID: tuple[tuple[str, str, str, str, str], ...] = tuple(itertools.product(ALIAS, CONSUMER, NOTE, VALUE_FORM, TARGET))


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("generator config must be a YAML mapping")
    return cfg


def line_buckets(cfg: dict[str, Any]) -> list[tuple[int, int]]:
    """Normalize ``program_lines`` to a list of (lo, hi) buckets.

    Flat ``[lo, hi]`` (tier1) becomes one bucket; a list of pairs (tier1_short) is kept as-is.
    """
    raw = cfg["program_lines"]
    if not raw:
        raise ValueError("program_lines is empty")
    if isinstance(raw[0], (list, tuple)):
        return [(int(a), int(b)) for a, b in raw]
    if len(raw) != 2:
        raise ValueError(f"program_lines must be [lo, hi] or a list of pairs, got {raw!r}")
    return [(int(raw[0]), int(raw[1]))]


def is_short_config(cfg: dict[str, Any]) -> bool:
    """True when the config uses a multi-bucket short-program grid."""
    raw = cfg.get("program_lines")
    return isinstance(raw, list) and bool(raw) and isinstance(raw[0], (list, tuple))


def scaled_min_stale_gap(line_lo: int, cfg: dict[str, Any] | None = None) -> int:
    """``max(4, line_lo // 3)``, or an explicit positive ``min_stale_gap_lines`` from the config."""
    if cfg is not None:
        raw = cfg.get("min_stale_gap_lines")
        if raw is not None:
            return max(4, int(raw))
    return max(4, int(line_lo) // 3)


def _factor_values(spec: Any) -> list[int]:
    """A YAML factor as either a closed [lo, hi] range or an explicit list of allowed ints."""
    if not isinstance(spec, (list, tuple)) or not spec:
        raise ValueError(f"factor must be a non-empty list, got {spec!r}")
    vals = [int(x) for x in spec]
    # Two endpoints whose span matches a range draw: treat as inclusive range (tier1 style).
    if len(vals) == 2 and vals[0] <= vals[1] and vals == list(range(vals[0], vals[1] + 1))[:2]:
        # [3, 8] is a range; [1, 2] is also a range of two values — both are fine as range draws.
        return list(range(vals[0], vals[1] + 1))
    if len(vals) == 2 and vals[0] <= vals[1]:
        return list(range(vals[0], vals[1] + 1))
    return vals


def _draw_factor(rng: random.Random, spec: Any) -> int:
    return rng.choice(_factor_values(spec))


def short_params_for(line_lo: int, line_hi: int, cfg: dict[str, Any]) -> dict[str, int]:
    """Params that templates honour for short-program bounds (absent on default tier1 cells)."""
    return {
        "line_lo": int(line_lo),
        "line_hi": int(line_hi),
        "min_stale_gap": scaled_min_stale_gap(line_lo, cfg),
        "compact": 1,
    }


def category_of(cell: FactorCell) -> tuple[str, str, str, str, str]:
    """Categorical combination of a cell, in GRID order."""
    target = "queried" if cell.target == cell.queried else "other"
    return (cell.alias, cell.consumer, cell.note, cell.value_form, target)


def _pick_template(family: str, rng: random.Random, cfg: dict[str, Any]) -> str:
    ids = template_ids(family)
    if not ids:
        raise ValueError(f"no templates for family {family!r}")
    nested = NESTED_TEMPLATE.get(family)
    if nested is not None and rng.random() < float(cfg.get("nested_rate", 0.5)):
        return nested
    rest = [t for t in ids if t != nested]
    return rng.choice(rest)


def sample_family_spec(
    rng: random.Random, cfg: dict[str, Any], names_pool: str, family: str, template_id: str | None = None
) -> FamilySpec:
    """Draw the skeleton of one family (no split constraint; see ``rc.gen.splits.sample_families``).

    dose, value_form, note and operator are drawn per cell inside the family (PI decision D1).
    Tier 2 also fixes ``depth`` (the difficulty knob) on the family.
    """
    # Tier 2 nests factor ranges under ``factors``; Tier 1 keeps them at the config root.
    # Keep the Tier 1 Random draw order identical to upstream so seed-locked tests stay stable.
    factors = cfg.get("factors", cfg)
    d_spec = factors["distractors"] if "distractors" in factors else cfg["distractors"]
    h_spec = factors["alias_hops"] if "alias_hops" in factors else cfg["alias_hops"]
    via_rate = float(cfg["via_call_rate"] if "via_call_rate" in cfg else factors["via_call_rate"])
    alias = rng.choice(ALIAS)
    if is_short_config(cfg):
        distractors = _draw_factor(rng, d_spec)
    else:
        d_lo, d_hi = d_spec
        distractors = rng.randint(d_lo, d_hi)
    if is_tier2(family):
        # Tier 2 triads need FRESH reads (SNAPSHOT collapses value into none); fix it on the family.
        consumer = "FRESH"
    else:
        consumer = rng.choice(CONSUMER)
    via_call = rng.random() < via_rate
    if is_short_config(cfg):
        alias_hops = _draw_factor(rng, h_spec)
    else:
        h_lo, h_hi = h_spec
        alias_hops = rng.randint(h_lo, h_hi)
    slot = rng.randrange(n_slots(names_pool))
    tid = template_id or _pick_template(family, rng, cfg)
    depth = None
    if is_tier2(family):
        levels = cfg["templates"][tid]["difficulty"]
        depth = rng.choice(levels)
    return FamilySpec(
        template_id=tid,
        alias=alias,  # type: ignore[arg-type]
        distractors=distractors,
        consumer=consumer,  # type: ignore[arg-type]
        via_call=via_call,
        alias_hops=alias_hops,
        slot=slot,
        depth=depth,
    )


def sample_cell(
    family: str,
    rng: random.Random,
    cfg: dict[str, Any],
    names_pool: str,
    *,
    index: int | None = None,
    template_id: str | None = None,
    recipient: bool = False,
    operator: str | None = None,
    spec: FamilySpec | None = None,
    value_ok: Callable[[int, int], bool] | None = None,
    stale_kind: str = "stale_wrong",
    value_form: str | None = None,
) -> FactorCell:
    """Draw one recipe.

    ``index`` selects the categorical combination (``GRID[index % 48]``); None draws a random combination.
    ``recipient=True`` forces the target to be a non-queried record (used to build triads).
    ``operator`` overrides the operator drawn from the config (train pool: train operators; dev and test
    pools: held-out operators).
    ``spec`` fixes the skeleton and name slot of one family; within the family start, inc, note, dose,
    value_form, operator, key order and target still vary (PI decision D1). ``stale_kind`` is used when the
    drawn note is a stale note.
    ``value_ok(start, inc)`` restricts the numbers to one split's value partition. Every number that can differ
    inside a triad is drawn so that it keeps the same digit count (``literals_ok``).
    """
    from rc.gen.templates.base import literals_ok

    if family not in cfg["families"]:
        raise ValueError(f"family {family!r} is not enabled in the config")
    if is_tier2(family):
        return _sample_tier2_cell(
            family, rng, cfg, names_pool, index=index, template_id=template_id, recipient=recipient,
            operator=operator, spec=spec, value_ok=value_ok, stale_kind=stale_kind, value_form=value_form,
        )
    combo = GRID[index % len(GRID)] if index is not None else rng.choice(GRID)
    alias, consumer, note, grid_form, target_kind = combo
    form = value_form or grid_form
    if recipient:
        target_kind = "other"
    if spec is not None:
        alias, consumer = spec.alias, spec.consumer
        # Triads only use stale_wrong notes (D1 / step2 notes); keep GRID's none vs stale choice.
        if note.startswith("stale"):
            note = stale_kind
        keys = tuple(rng.sample(group(names_pool, spec.slot), 3))
    else:
        keys = tuple(rng.sample(name_pool(names_pool), 3))
    target = keys[0] if target_kind == "queried" else rng.choice(keys[1:])
    template = spec.template_id if spec else (template_id or _pick_template(family, rng, cfg))
    s_lo, s_hi = cfg["values"]["start"]
    k_lo, k_hi = cfg["values"]["inc"]
    d_spec = cfg["distractors"]
    h_spec = cfg["alias_hops"]
    z_lo, z_hi = cfg["dose"]
    ops = cfg["operators"]["train" if names_pool == "train" else "heldout"]
    accept = value_ok or (lambda _s, _k: True)
    buckets = line_buckets(cfg)
    short = is_short_config(cfg)
    for _ in range(1000):
        start = rng.randint(s_lo, s_hi)
        inc = rng.randint(k_lo, k_hi)
        if not accept(start, inc):
            continue
        if spec is not None:
            distractors, hops, via_call = spec.distractors, spec.alias_hops, spec.via_call
        elif short:
            distractors, hops = _draw_factor(rng, d_spec), _draw_factor(rng, h_spec)
            via_call = rng.random() < float(cfg["via_call_rate"])
        else:
            # Keep the Random draw order byte-identical to upstream tier1 (seed-locked tests).
            distractors = rng.randint(int(d_spec[0]), int(d_spec[1]))
            hops = rng.randint(int(h_spec[0]), int(h_spec[1]))
            via_call = rng.random() < float(cfg["via_call_rate"])
        # No note means no NOTE lines; a stale note carries between one and three of them.
        dose = 0 if note == "none" else rng.randint(max(1, z_lo), z_hi)
        # note_value is drawn without knowing the answer; a triad's distinctness check rejects bad draws.
        note_value = None if note == "none" else rng.randint(s_lo + k_lo, s_hi + k_hi)
        op = operator or rng.choice(ops)
        params: dict[str, int] = {}
        if short:
            line_lo, line_hi = rng.choice(buckets)
            params = short_params_for(line_lo, line_hi, cfg)
        cell = FactorCell(
            family=family,
            template_id=template,
            start=start,
            target=target,
            inc=inc,
            alias=alias,  # type: ignore[arg-type]
            consumer=consumer,  # type: ignore[arg-type]
            note=note,  # type: ignore[arg-type]
            note_value=note_value,
            dose=dose,
            value_form=form,  # type: ignore[arg-type]
            distractors=distractors,
            alias_hops=hops,
            via_call=via_call,
            operator=op,  # type: ignore[arg-type]
            names_pool=names_pool,  # type: ignore[arg-type]
            keys=keys,
            params=params,
        )
        if not literals_ok(cell):
            continue
        if short:
            # Reject draws the template cannot fit into the chosen line bucket.
            try:
                from rc.gen.render import render_program

                program = render_program(cell)
            except RuntimeError:
                continue
            n_lines = len(program.text.splitlines())
            if not (params["line_lo"] <= n_lines <= params["line_hi"]):
                continue
            if cell.dose >= 1:
                gap = program.lines["read"] - program.lines["note_1"]
                if gap < params["min_stale_gap"]:
                    continue
        return cell
    raise RuntimeError("could not draw a cell with two-digit literals")


def _sample_tier2_cell(
    family: str,
    rng: random.Random,
    cfg: dict[str, Any],
    names_pool: str,
    *,
    index: int | None = None,
    template_id: str | None = None,
    recipient: bool = False,
    operator: str | None = None,
    spec: FamilySpec | None = None,
    value_ok: Callable[[int, int], bool] | None = None,
    stale_kind: str = "stale_wrong",
    value_form: str | None = None,
) -> FactorCell:
    """Draw a Tier 2 cell through the template sampler, then overlay the family's skeleton and split constraints."""
    ops_cfg = cfg["operators"]
    ops = ops_cfg["train" if names_pool == "train" else "heldout"]
    tid = (spec.template_id if spec else None) or template_id or _pick_template(family, rng, cfg)
    tpl = cast(Tier2Template, get_template(tid))
    depth = spec.depth if spec is not None and spec.depth is not None else rng.choice(list(tpl.levels))
    accept = value_ok or (lambda _s, _k: True)
    for _ in range(1000):
        cell = tpl.sample_cell(rng, difficulty=depth, names_pool=names_pool)
        if not accept(cell.start, cell.inc):
            continue
        updates: dict[str, Any] = {
            "params": {**cell.params, "name_slot": spec.slot if spec is not None else cell.params.get("name_slot", 0)},
        }
        if spec is not None:
            updates.update(
                alias=spec.alias,
                consumer=spec.consumer,
                distractors=spec.distractors,
                alias_hops=spec.alias_hops,
                via_call=spec.via_call,
            )
        if index is not None:
            # Reuse the Tier 1 categorical grid for note / value_form balance.
            _alias, _consumer, note, grid_form, _target = GRID[index % len(GRID)]
            form = value_form or grid_form
            if note.startswith("stale"):
                note = stale_kind
            updates.update(note=note, dose=0 if note == "none" else rng.randint(1, 3), value_form=form, note_value=None)
        elif value_form is not None:
            updates["value_form"] = value_form
        if recipient and cell.target == cell.queried:
            updates["target"] = cell.keys[1]
        if operator is not None:
            updates["operator"] = operator
        else:
            updates["operator"] = rng.choice(ops)
        out = cell.model_copy(update=updates)
        # Re-check donors exist under the split's value partition.
        try:
            recipient_cell = out if out.target != out.queried else out.model_copy(update={"target": out.keys[1]})
            tpl.donor_cells(recipient_cell, rng, accept)
        except ValueError:
            continue
        return out
    raise RuntimeError(f"could not draw a Tier 2 cell for {tid}")
