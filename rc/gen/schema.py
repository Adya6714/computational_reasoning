"""Pydantic schemas for the Tier 1 generator: the recipe (FactorCell), the rendered Program and the Item.

All models are frozen and round-trip through JSON. ``Program.answer`` is always None in Step 2; the
Step 3 oracle fills it by executing the program.
"""
from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Tier 1 (families R1 to R3) hardness ranges, enforced for every Tier 1 cell.
START_RANGE = (10, 89)
INC_RANGE = (10, 39)
DOSE_RANGE = (0, 3)
DISTRACTOR_RANGE = (3, 8)
HOP_RANGE = (1, 3)
TIER1_FAMILIES = ("R1", "R2", "R3")
# Tier 2 (algorithm families such as A1, A4, A8) keep values small enough for the algorithm state
# (edge weights, table cells, registers) and set their own domain in configs/gen/tier2.yaml.
TIER2_RANGES = {
    "start": (1, 89),
    "inc": (1, 39),
    "dose": DOSE_RANGE,
    "distractors": (0, 8),
    "alias_hops": (0, 3),
}

Operator = Literal["v-c", "v+c", "v*3", "v+100", "v//5", "max(v,c)"]
OPERATORS: tuple[str, ...] = ("v-c", "v+c", "v*3", "v+100", "v//5", "max(v,c)")
NamesPool = Literal["train", "dev", "test"]


class FactorCell(BaseModel):
    """One recipe: every factor needed to render a program, with no randomness left."""

    model_config = ConfigDict(frozen=True)

    family: str = Field(pattern=r"^[A-Z][0-9]+$")
    template_id: str = Field(pattern=r"^[A-Z][0-9]+\.[a-z0-9_]+$")
    start: int
    target: str
    inc: int
    alias: Literal["alias", "copy"]
    consumer: Literal["FRESH", "SNAPSHOT"]
    note: Literal["none", "stale_wrong", "stale_correct"]
    note_value: int | None
    dose: int
    value_form: Literal["computed", "written"]
    distractors: int
    alias_hops: int
    via_call: bool
    operator: Operator
    names_pool: NamesPool
    keys: tuple[str, ...]
    # Family-specific integer settings (graph size, edge weights, ...). Empty for Tier 1.
    params: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> FactorCell:
        if not self.template_id.startswith(self.family + "."):
            raise ValueError(f"template_id {self.template_id!r} does not belong to family {self.family!r}")
        tier1 = self.family in TIER1_FAMILIES
        ranges = (
            {"start": START_RANGE, "inc": INC_RANGE, "dose": DOSE_RANGE, "distractors": DISTRACTOR_RANGE,
             "alias_hops": HOP_RANGE}
            if tier1 else TIER2_RANGES
        )
        for name, (lo, hi) in ranges.items():
            value = getattr(self, name)
            if not lo <= value <= hi:
                raise ValueError(f"{name}={value} outside {lo}..{hi} for {'Tier 1' if tier1 else 'Tier 2'} family {self.family}")
        min_keys = 3 if tier1 else 2
        if len(self.keys) < min_keys or len(set(self.keys)) != len(self.keys):
            raise ValueError(f"keys must hold at least {min_keys} distinct names")
        if len({len(k) for k in self.keys}) != 1:
            raise ValueError("keys must all have the same character length")
        if self.target not in self.keys:
            raise ValueError("target must be one of keys")
        if self.note == "none" and (self.note_value is not None or self.dose != 0):
            raise ValueError("note='none' requires note_value=None and dose=0")
        # Tier 2 leaves note_value unresolved until execution fills it; Tier 1 always states it.
        if tier1 and self.note != "none" and self.note_value is None:
            raise ValueError("a stale note needs a note_value")
        return self

    @property
    def queried(self) -> str:
        return self.keys[0]

    def canonical_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


class Program(BaseModel):
    """Program text with an exact 1-based map of its key lines (filled while writing, never searched)."""

    model_config = ConfigDict(frozen=True)

    text: str
    lines: dict[str, int]
    query_expr: str
    answer: int | None = None


class Item(BaseModel):
    """A rendered program with its recipe and provenance."""

    model_config = ConfigDict(frozen=True)

    item_id: str
    split: str
    family_id: str
    cell: FactorCell
    program: Program
    generator_commit: str


def item_id_of(program_text: str, cell: FactorCell) -> str:
    """First 16 hex digits of sha256 over the program text and the canonical cell JSON."""
    digest = hashlib.sha256((program_text + "\n" + cell.canonical_json()).encode("utf-8"))
    return digest.hexdigest()[:16]


STRUCTURAL_FIELDS = ("alias", "dose", "distractors", "value_form", "consumer", "via_call", "alias_hops")


def family_id_of(cell: FactorCell) -> str:
    """Identity of the skeleton family: template, structural factors, keys and pool.

    Recipient and donors of one triad share it, so splits can keep them together.
    """
    payload = json.dumps(
        [cell.template_id, [getattr(cell, f) for f in STRUCTURAL_FIELDS], list(cell.keys), cell.names_pool],
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
