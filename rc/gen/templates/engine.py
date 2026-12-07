"""Shared rendering flow for the Tier 1 record, list and loop templates.

``RecordTemplate`` writes every program in one fixed order:

    prelude (data and init line, tagged "init")
    handle chain (``alias_hops`` names; plain references for alias="alias", a copy at the first hop for "copy")
    decoy copy (``snap``), updater function (only when via_call), extra lines (R3 sequence)
    NOTE slot 1
    distractors before the update, the update block (tagged "update"), distractors after it
    optional shift event (R2), write-back (copy only), snapshot (SNAPSHOT consumer only)
    NOTE slot 3
    ``v = <query_expr>`` (tagged "read"), the operator line, ``print(x)`` (tagged "print")

Subclasses only supply surface forms (names, string shapes, constants). Two skeletons per template are
selected by the parity of ``cell.distractors``: variant 0 (odd) puts the update early, variant 1 (even) puts it
late and uses different names and syntax. Everything the skeleton depends on is a structural factor, so the
members of a triad always share it.

Nothing here computes an answer. The only arithmetic is the literal written by value_form="written", which is
the targeted record's own post-update value (start + inc), not the program's printed result.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from rc.gen.schema import FactorCell, Program
from rc.gen.templates.base import (
    NOTE_FILL,
    NOTE_NONE,
    OPERATOR_LINES,
    LineBuilder,
    make_donors,
    note_text,
)

# Fixed initial values of the two non-queried records (keys[1], keys[2]).
OTHER_INIT = (70, 55)

# Ordered distractor statements: (kind, handle, key index, amount). The first n are used for n distractors.
# Handle "first" and "last" are the first and last names of the alias chain, "snap" is the decoy copy.
# Index 0 (the queried record) only ever appears with handle "snap".
DISTRACTORS: tuple[tuple[str, str, int, int], ...] = (
    ("upd", "first", 2, 14),
    ("upd", "last", 1, 9),
    ("upd", "snap", 0, 30),
    ("upd", "first", 2, 6),
    ("loop", "first", -1, 0),
    ("upd", "last", 1, 4),
    ("upd", "first", 2, 11),
    ("upd", "snap", 0, 8),
)


@dataclass(frozen=True)
class Names:
    handles: tuple[str, str, str]
    snap: str
    cur: str
    fn: str


@dataclass(frozen=True)
class ShiftPlan:
    when: str  # "end" (after the last distractor) or "before_update"
    line: str  # statement template with {h} for the handle
    delta: int  # shift of the queried index afterwards


@dataclass
class Ctx:
    cell: FactorCell
    variant: int
    names: Names
    vals: dict[str, int]
    store: str
    query_expr: str
    final_shift: int
    handles: list[str] = field(default_factory=list)
    notes_written: int = 0

    @property
    def first(self) -> str:
        return self.handles[0]

    @property
    def last(self) -> str:
        return self.handles[-1]


class RecordTemplate:
    family = ""
    template_id = ""
    slot2_inside_update = False

    # ---- surface hooks (override in subclasses) ----
    def names(self, variant: int) -> Names:
        raise NotImplementedError

    def prelude(self, c: Ctx) -> list[tuple[str, str | None]]:
        raise NotImplementedError

    def store(self, variant: int) -> str:
        raise NotImplementedError

    def copy_expr(self, variant: int, src: str) -> str:
        raise NotImplementedError

    def writeback(self, variant: int, h: str) -> str:
        raise NotImplementedError

    def fn_lines(self, variant: int) -> list[str]:
        return []

    def keyexpr(self, key: str, shift: int) -> str:
        return f'"{key}"'

    def elem(self, variant: int, h: str, kx: str) -> str:
        return f"{h}[{kx}]"

    def call_stmt(self, variant: int, h: str, kx: str, amt: str) -> str:
        return f"{self.names(variant).fn}({h}, {kx}, {amt})"

    def extra_lines(self, c: Ctx) -> list[str]:
        return []

    def shift_plan(self, variant: int) -> ShiftPlan | None:
        return None

    def pre_count(self, n: int, variant: int) -> int:
        return 2 if variant == 0 else n - 1

    def update_block(self, lb: LineBuilder, c: Ctx, shift: int) -> None:
        cell = c.cell
        kx = self.keyexpr(cell.target, shift)
        if cell.value_form == "written":
            stmt = self.assign_stmt(c, c.last, kx, c.vals[cell.target] + cell.inc)
        else:
            stmt = self.upd_stmt(c, c.last, kx, str(cell.inc))
        lb.add(stmt, "update")

    # ---- shared pieces ----
    def variant_of(self, cell: FactorCell) -> int:
        return 0 if cell.distractors % 2 == 1 else 1

    def upd_stmt(self, c: Ctx, h: str, kx: str, amt: str) -> str:
        if c.cell.via_call:
            return self.call_stmt(c.variant, h, kx, amt)
        return f"{self.elem(c.variant, h, kx)} += {amt}"

    def assign_stmt(self, c: Ctx, h: str, kx: str, value: int) -> str:
        return f"{self.elem(c.variant, h, kx)} = {value}"

    def loop_lines(self, c: Ctx, h: str, shift: int) -> list[str]:
        k1 = self.keyexpr(c.cell.keys[1], shift)
        k2 = self.keyexpr(c.cell.keys[2], shift)
        cell_k = self.elem(c.variant, h, "k")
        return [f"for k in [{k1}, {k2}]:", f"    if {cell_k} % 2 == 0:", f"        {cell_k} += 1"]

    def _context(self, cell: FactorCell) -> Ctx:
        variant = self.variant_of(cell)
        names = self.names(variant)
        keys = cell.keys
        vals = {keys[0]: cell.start, keys[1]: OTHER_INIT[0], keys[2]: OTHER_INIT[1]}
        store = self.store(variant)
        plan = self.shift_plan(variant)
        final_shift = plan.delta if plan else 0
        root = names.cur if cell.consumer == "SNAPSHOT" else store
        query_expr = self.elem(variant, root, self.keyexpr(cell.queried, final_shift))
        c = Ctx(cell, variant, names, vals, store, query_expr, final_shift)
        c.handles = list(names.handles[: cell.alias_hops])
        return c

    def _slot(self, lb: LineBuilder, c: Ctx, slot: int) -> None:
        if slot in NOTE_FILL[c.cell.dose]:
            c.notes_written += 1
            lb.add(note_text(c.query_expr, c.cell.note_value), f"note_{c.notes_written}")
        else:
            lb.add(NOTE_NONE)

    def _distractor(self, lb: LineBuilder, c: Ctx, spec: tuple[str, str, int, int], shift: int) -> None:
        kind, who, key_index, amt = spec
        if kind == "loop":
            for line in self.loop_lines(c, c.first, shift):
                lb.add(line)
            return
        h = {"first": c.first, "last": c.last, "snap": c.names.snap}[who]
        sh = 0 if who == "snap" else shift
        kx = self.keyexpr(c.cell.keys[key_index], sh)
        lb.add(self.upd_stmt(c, h, kx, str(amt)))

    def render(self, cell: FactorCell) -> Program:
        c = self._context(cell)
        v = c.variant
        lb = LineBuilder()
        for line, tag in self.prelude(c):
            lb.add(line, tag)
        hs = c.handles
        if cell.alias == "alias":
            lb.add(f"{hs[0]} = {c.store}")
        else:
            lb.add(f"{hs[0]} = {self.copy_expr(v, c.store)}")
        for i in range(1, len(hs)):
            lb.add(f"{hs[i]} = {hs[i - 1]}")
        lb.add(f"{c.names.snap} = {self.copy_expr(v, hs[0])}")
        if cell.via_call:
            for line in self.fn_lines(v):
                lb.add(line)
        for line in self.extra_lines(c):
            lb.add(line)

        self._slot(lb, c, 1)
        specs = DISTRACTORS[: cell.distractors]
        pre = self.pre_count(cell.distractors, v)
        plan = self.shift_plan(v)
        shift = 0
        for i in range(pre):
            self._distractor(lb, c, specs[i], shift)
            if v == 1 and not self.slot2_inside_update and i + 1 == pre // 2:
                self._slot(lb, c, 2)
        if plan and plan.when == "before_update":
            lb.add(plan.line.format(h=c.last))
            shift = plan.delta
        self.update_block(lb, c, shift)
        if v == 0 and not self.slot2_inside_update:
            self._slot(lb, c, 2)
        for spec in specs[pre:]:
            self._distractor(lb, c, spec, shift)
        if plan and plan.when == "end":
            lb.add(plan.line.format(h=c.last))
            shift = plan.delta

        if cell.alias == "copy":
            lb.add(self.writeback(v, c.last))
        if cell.consumer == "SNAPSHOT":
            lb.add(f"{c.names.cur} = {self.copy_expr(v, c.store)}")
        self._slot(lb, c, 3)
        lb.add(f"v = {c.query_expr}", "read")
        lb.add(OPERATOR_LINES[cell.operator])
        lb.add("print(x)", "print")
        return lb.program(c.query_expr)

    def donor_cells(self, recipient: FactorCell, rng: random.Random) -> dict[str, FactorCell]:
        return make_donors(recipient, rng)
