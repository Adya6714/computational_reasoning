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
# Envelope for Tier 1 cells. Default hardness still comes from configs/gen/tier1.yaml (3..8);
# configs/gen/tier1_short.yaml uses the lower end (0..3) for E0 calibration.
DISTRACTOR_RANGE = (0, 8)
HOP_RANGE = (1, 3)
TIER1_FAMILIES = ("R1", "R2", "R3")
# Tier 2 (algorithm families such as A1, A4, A8) keep values small enough for the algorithm state
# (edge weights, table cells, registers) and set their own domain in configs/gen/tier2.yaml.
TIER2_RANGES = {
    "start": (1, 89),
    "inc": (1, 70),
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
    # Tier 2 monotone difficulty knob (graph size / DP length / VM steps). None for Tier 1.
    # Mirrored in params["depth"] so E0/E2 can filter and balance by it as a cell field.
    # Omit null from dumps so Tier 1 fixtures stay byte-identical.
    depth: int | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def _check(self) -> FactorCell:
        if not self.template_id.startswith(self.family + "."):
            raise ValueError(f"template_id {self.template_id!r} does not belong to family {self.family!r}")
        tier1 = self.family in TIER1_FAMILIES
        single_digit = bool(self.params.get("single_digit"))
        ranges = (
            {"start": (0, 9), "inc": (1, 9), "dose": DOSE_RANGE, "distractors": DISTRACTOR_RANGE,
             "alias_hops": HOP_RANGE}
            if tier1 and single_digit else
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
    trace_path: str | None = None


class Triad(BaseModel):
    """A recipient and its three donors with every rival prediction (runbook S2.5).

    ``rivals`` maps operator -> rival -> donor -> predicted integer, for every operator the oracle ran;
    ``valid_operators`` are those that pass distinctness and the signature rules, and ``operator`` (the one the
    four items were rendered with) is always one of them.
    """

    model_config = ConfigDict(frozen=True)

    triad_id: str
    split: str
    family_id: str
    operator: str
    recipient: Item
    donors: dict[str, Item]
    rivals: dict[str, dict[str, dict[str, int]]]
    valid_operators: list[str]
    token_aligned: bool
    tokenizer_revision: str
    positions: dict[str, int]
    generator_commit: str


def item_id_of(program_text: str, cell: FactorCell) -> str:
    """First 16 hex digits of sha256 over the program text and the canonical cell JSON."""
    digest = hashlib.sha256((program_text + "\n" + cell.canonical_json()).encode("utf-8"))
    return digest.hexdigest()[:16]


# D1: family = template + skeleton (distractor layout, alias hops, via_call) + name group.
# alias/consumer also fix the skeleton (they do not vary within a family). dose and value_form vary inside it.
STRUCTURAL_FIELDS = ("alias", "distractors", "consumer", "via_call", "alias_hops")


def family_key(cell: FactorCell) -> list[object]:
    """What makes two cells members of one family: template, skeleton factors and the name slot.

    Within a family only start, inc, note, dose, value_form and operator vary (PI decision D1).
    The name slot is the index of the group of three names the keys come from (``rc.gen.names``). Keys that are not a
    pool group (hand-written cells in tests) fall back to the sorted key set.
    Tier 2 families also fix ``depth`` (the difficulty knob) and use ``params['name_slot']`` when keys are
    algorithmic (e00, i00, r0) rather than name-pool records.
    """
    from rc.gen.names import slot_of

    slot = slot_of(cell.names_pool, cell.keys)
    structural: list[object] = [getattr(cell, f) for f in STRUCTURAL_FIELDS]
    if cell.depth is not None:
        structural.append(cell.depth)
    if slot is None and "name_slot" in cell.params:
        slot = cell.params["name_slot"]
    return [
        cell.template_id,
        structural,
        slot if slot is not None else sorted(cell.keys),
    ]


def family_hash(payload: list[object]) -> str:
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def family_id_of(cell: FactorCell) -> str:
    """Identity of the skeleton family. Recipient, donors and rival edits of one triad share it.

    Splits are assigned from this id (``rc.gen.splits``), so the name pool is not part of it: the pool is a
    consequence of the split.
    """
    return family_hash(family_key(cell))


class FamilySpec(BaseModel):
    """The skeleton half of a cell. A family is every cell that shares it (see ``family_key``).

    dose and value_form are not here: they vary within the family (PI decision D1).
    ``depth`` is the Tier 2 difficulty knob (None for Tier 1).
    """

    model_config = ConfigDict(frozen=True)

    template_id: str
    alias: Literal["alias", "copy"]
    distractors: int
    consumer: Literal["FRESH", "SNAPSHOT"]
    via_call: bool
    alias_hops: int
    slot: int
    depth: int | None = None

    @property
    def family_id(self) -> str:
        values = self.model_dump()
        structural: list[object] = [values[f] for f in STRUCTURAL_FIELDS]
        if self.depth is not None:
            structural.append(self.depth)
        return family_hash([self.template_id, structural, self.slot])
