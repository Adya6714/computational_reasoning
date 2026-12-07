"""Sample the factor grid for Tier 1 (configs/gen/tier1.yaml) into FactorCell recipes.

Categorical factors (alias, consumer, note, value_form, target in {queried, other}) are enumerated as one
48-cell grid and cycled by ``index``, so every combination appears equally often (within one) per family.
Numeric and structural factors (start, inc, distractors, alias_hops, via_call, dose, operator, keys, template)
are drawn from the config ranges with the caller's ``random.Random``.
"""
from __future__ import annotations

import itertools
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from rc.gen.schema import FactorCell
from rc.gen.templates import NESTED_TEMPLATE, template_ids

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "gen"
DEFAULT_CONFIG = CONFIG_DIR / "tier1.yaml"
NAMES_FILE = CONFIG_DIR / "names.yaml"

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


@lru_cache(maxsize=1)
def _pools() -> dict[str, tuple[str, ...]]:
    raw = yaml.safe_load(NAMES_FILE.read_text(encoding="utf-8"))
    return {split: tuple(names) for split, names in raw.items()}


def name_pool(names_pool: str) -> tuple[str, ...]:
    return _pools()[names_pool]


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
) -> FactorCell:
    """Draw one recipe.

    ``index`` selects the categorical combination (``GRID[index % 48]``); None draws a random combination.
    ``recipient=True`` forces the target to be a non-queried record (used to build triads).
    ``operator`` overrides the operator drawn from the config (train pool: train operators; dev and test
    pools: held-out operators).
    """
    if family not in cfg["families"]:
        raise ValueError(f"family {family!r} is not enabled in the config")
    combo = GRID[index % len(GRID)] if index is not None else rng.choice(GRID)
    alias, consumer, note, value_form, target_kind = combo
    if recipient:
        target_kind = "other"
    keys = tuple(rng.sample(name_pool(names_pool), 3))
    target = keys[0] if target_kind == "queried" else rng.choice(keys[1:])
    template = template_id or _pick_template(family, rng, cfg)
    s_lo, s_hi = cfg["values"]["start"]
    k_lo, k_hi = cfg["values"]["inc"]
    d_lo, d_hi = cfg["distractors"]
    h_lo, h_hi = cfg["alias_hops"]
    z_lo, z_hi = cfg["dose"]
    ops = cfg["operators"]["train" if names_pool == "train" else "heldout"]
    start = rng.randint(s_lo, s_hi)
    inc = rng.randint(k_lo, k_hi)
    distractors = rng.randint(d_lo, d_hi)
    hops = rng.randint(h_lo, h_hi)
    via_call = rng.random() < float(cfg["via_call_rate"])
    # No note means no NOTE lines; a stale note carries between one and three of them.
    dose = 0 if note == "none" else rng.randint(max(1, z_lo), z_hi)
    # Step 2 draws note_value without knowing the answer; Step 3 (oracle) resolves stale_wrong / stale_correct.
    note_value = None if note == "none" else rng.randint(s_lo + k_lo, s_hi + k_hi)
    op = operator or rng.choice(ops)
    return FactorCell(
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
        value_form=value_form,  # type: ignore[arg-type]
        distractors=distractors,
        alias_hops=hops,
        via_call=via_call,
        operator=op,  # type: ignore[arg-type]
        names_pool=names_pool,  # type: ignore[arg-type]
        keys=keys,
    )
