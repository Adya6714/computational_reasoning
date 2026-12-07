"""Record-name pools and name groups.

Each split owns one pool of 24 names (configs/gen/names.yaml). Consecutive names form eight groups of three; a
family fixes one group (its *name slot*) and an item draws the key order inside it. The slot is part of the family
identity, the pool is not: the pool follows from the split the family hash assigns.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

NAMES_FILE = Path(__file__).resolve().parents[2] / "configs" / "gen" / "names.yaml"
GROUP_SIZE = 3


@lru_cache(maxsize=1)
def pools() -> dict[str, tuple[str, ...]]:
    raw = yaml.safe_load(NAMES_FILE.read_text(encoding="utf-8"))
    return {split: tuple(names) for split, names in raw.items()}


def name_pool(names_pool: str) -> tuple[str, ...]:
    return pools()[names_pool]


def n_slots(names_pool: str) -> int:
    return len(name_pool(names_pool)) // GROUP_SIZE


def group(names_pool: str, slot: int) -> tuple[str, ...]:
    pool = name_pool(names_pool)
    return pool[slot * GROUP_SIZE:(slot + 1) * GROUP_SIZE]


def slot_of(names_pool: str, keys: tuple[str, ...]) -> int | None:
    """Index of the name group that holds exactly these keys, or None for hand-written keys."""
    pool = name_pool(names_pool)
    if keys[0] not in pool:
        return None
    slot = pool.index(keys[0]) // GROUP_SIZE
    return slot if set(keys) == set(group(names_pool, slot)) else None
