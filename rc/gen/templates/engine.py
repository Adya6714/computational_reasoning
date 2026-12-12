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
from collections.abc import Callable
from dataclasses import dataclass, field

from rc.gen.schema import FactorCell, Program
from rc.gen.templates.base import (
    NOTE_FILL,
    NOTE_NONE,
    OPERATOR_LINES,
    OTHER_INIT,
    LineBuilder,
    make_donors,
    note_text,
)

# Ordered distractor blocks: (kind, handle, key index, amount). The first n are used for n distractors.
# Handle "first" and "last" are the first and last names of the alias chain; "snap" and "snap_alias" are the decoy copy.
# Index 0 (the queried record) only ever appears with handles "snap" and "snap_alias".
DISTRACTORS: tuple[tuple[str, str, int, int], ...] = (
    ("loop", "first", -1, 0),
    ("guard_pair", "last", 2, 14),
    ("guard_snap", "first", 1, 9),
    ("upd", "first", 2, 6),
    ("pair", "last", 1, 4),
    ("guard_odd", "first", 2, 11),
    ("upd", "snap", 0, 8),
    ("loop_rev", "last", -1, 0),
)


@dataclass(frozen=True)
class Names:
    handles: tuple[str, str, str]
    snap: str
    snap_alias: str
    cur: str
    fn: str
    audit_fn: str = "audit"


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
    decoys: int = 0
    slot1_line: int | None = None

    def decoy(self) -> str:
        """Tag for the next line that updates the decoy copy of the queried record."""
        self.decoys += 1
        return f"decoy_{self.decoys}"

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

    def audit_lines(self, variant: int) -> list[str]:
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
        if n <= 0:
            return 0
        if variant == 0:
            return min(2, n)
        return max(0, n - 1)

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

    def loop_lines(self, c: Ctx, h: str, shift: int, reverse: bool = False) -> list[str]:
        k1 = self.keyexpr(c.cell.keys[1], shift)
        k2 = self.keyexpr(c.cell.keys[2], shift)
        pair = f"[{k2}, {k1}]" if reverse else f"[{k1}, {k2}]"
        cell_k = self.elem(c.variant, h, "k")
        if reverse:
            return [f"for k in {pair}:", f"    if {cell_k} > 10:", f"        {self.upd_stmt(c, h, 'k', '2')}"]
        return [f"for k in {pair}:", f"    if {cell_k} % 2 == 0:", f"        {self.upd_stmt(c, h, 'k', '1')}"]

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
            line_no = lb.add(note_text(c.query_expr, c.cell.note_value), f"note_{c.notes_written}")
        else:
            line_no = lb.add(NOTE_NONE)
        if slot == 1:
            c.slot1_line = line_no

    def _distractor(self, lb: LineBuilder, c: Ctx, spec: tuple[str, str, int, int], shift: int) -> None:
        kind, who, key_index, amt = spec
        h_map = {"first": c.first, "last": c.last, "snap": c.names.snap, "snap_alias": c.names.snap_alias}
        if kind == "loop":
            for line in self.loop_lines(c, h_map[who], shift):
                lb.add(line)
            return
        if kind == "loop_rev":
            for line in self.loop_lines(c, h_map[who], shift, reverse=True):
                lb.add(line)
            return
        if kind == "guard_pair":
            h = h_map[who]
            kx = self.keyexpr(c.cell.keys[key_index], shift)
            k0_snap = self.keyexpr(c.cell.keys[0], 0)
            lb.add(f"if {self.elem(c.variant, h, kx)} > 0:")
            lb.add(f"    {self.upd_stmt(c, h, kx, str(amt))}")
            lb.add(f"    {self.upd_stmt(c, c.names.snap_alias, k0_snap, '12')}", c.decoy())
            return
        if kind == "guard_snap":
            h = h_map[who]
            kx = self.keyexpr(c.cell.keys[key_index], shift)
            k1_snap = self.keyexpr(c.cell.keys[1], 0)
            k0_snap = self.keyexpr(c.cell.keys[0], 0)
            lb.add(f"if {self.elem(c.variant, c.names.snap, k1_snap)} >= 0:")
            lb.add(f"    {self.upd_stmt(c, c.names.snap, k0_snap, '30')}", c.decoy())
            lb.add(f"    {self.upd_stmt(c, h, kx, str(amt))}")
            return
        if kind == "pair":
            h = h_map[who]
            kx = self.keyexpr(c.cell.keys[key_index], shift)
            k2_snap = self.keyexpr(c.cell.keys[2], 0)
            lb.add(self.upd_stmt(c, h, kx, str(amt)))
            lb.add(self.upd_stmt(c, c.names.snap_alias, k2_snap, "7"))
            return
        if kind == "guard_odd":
            h = h_map[who]
            kx = self.keyexpr(c.cell.keys[key_index], shift)
            lb.add(f"if {self.elem(c.variant, h, kx)} % 2 == 1:")
            lb.add(f"    {self.upd_stmt(c, h, kx, str(amt))}")
            return
        h = h_map[who]
        sh = 0 if who in ("snap", "snap_alias") else shift
        kx = self.keyexpr(c.cell.keys[key_index], sh)
        lb.add(self.upd_stmt(c, h, kx, str(amt)), c.decoy() if key_index == 0 else None)

    def _audit_block(self, lb: LineBuilder, c: Ctx, shift: int) -> None:
        lines = self.audit_lines(c.variant)
        if not lines:
            return
        k1 = self.keyexpr(c.cell.keys[1], shift)
        k2 = self.keyexpr(c.cell.keys[2], shift)
        k0_snap = self.keyexpr(c.cell.keys[0], 0)
        lb.add(f"chk = {c.names.audit_fn}({c.first}, {k1}, {k2})")
        lb.add("if chk > 0:")
        lb.add(f"    {self.upd_stmt(c, c.names.snap_alias, k0_snap, '5')}", c.decoy())

    def _compact(self, cell: FactorCell) -> bool:
        """True when short-program params ask to drop the audit helper (absent on default tier1)."""
        if cell.params.get("compact"):
            return True
        hi = cell.params.get("line_hi")
        return hi is not None and int(hi) < 25

    def _honour_short_bounds(self, program: Program, cell: FactorCell, slot1_line: int | None) -> Program:
        """Pad after NOTE slot 1 so length and stale gap fall inside cell.params bounds."""
        lo = cell.params.get("line_lo")
        hi = cell.params.get("line_hi")
        gap = cell.params.get("min_stale_gap")
        if lo is None or hi is None:
            return program
        lo, hi = int(lo), int(hi)
        gap_need = int(gap) if gap is not None else 0
        lines = program.text.splitlines()
        tags = dict(program.lines)
        slot1 = int(slot1_line or tags.get("note_1") or 0)
        if slot1 < 1:
            raise RuntimeError(f"{cell.template_id}: missing NOTE slot 1 for short-program padding")
        read = tags["read"]
        pads_for_gap = max(0, gap_need - (read - slot1)) if gap_need else 0
        pads_for_len = max(0, lo - (len(lines) + pads_for_gap))
        n_pad = pads_for_gap + pads_for_len
        if n_pad:
            pad_lines = [f"pad{i + 1} = {i + 1}" for i in range(n_pad)]
            lines = lines[:slot1] + pad_lines + lines[slot1:]
            tags = {k: (v + n_pad if v > slot1 else v) for k, v in tags.items()}
        n_lines = len(lines)
        if not lo <= n_lines <= hi:
            raise RuntimeError(
                f"{cell.template_id}: {n_lines} lines outside short bounds {lo}..{hi} "
                f"(distractors={cell.distractors}, hops={cell.alias_hops}, via_call={cell.via_call})"
            )
        if gap_need and tags["read"] - (tags.get("note_1") or slot1) < gap_need:
            raise RuntimeError(
                f"{cell.template_id}: NOTE gap {tags['read'] - slot1} < min_stale_gap {gap_need}"
            )
        return Program(text="\n".join(lines) + "\n", lines=tags, query_expr=program.query_expr, answer=program.answer)

    def render(self, cell: FactorCell) -> Program:
        c = self._context(cell)
        v = c.variant
        compact = self._compact(cell)
        lb = LineBuilder()
        for line, tag in self.prelude(c):
            lb.add(line, tag)
        hs = c.handles
        if cell.alias == "alias":
            lb.add(f"{hs[0]} = {c.store}", "alias_0")
        else:
            lb.add(f"{hs[0]} = {self.copy_expr(v, c.store)}", "alias_0")
        for i in range(1, len(hs)):
            lb.add(f"{hs[i]} = {hs[i - 1]}", f"alias_{i}")
        lb.add(f"{c.names.snap} = {self.copy_expr(v, hs[0])}", "snap")
        lb.add(f"{c.names.snap_alias} = {c.names.snap}", "snap_alias")
        if not compact:
            for line in self.audit_lines(v):
                lb.add(line)
        if cell.via_call:
            for line in self.fn_lines(v):
                lb.add(line)
        for n, line in enumerate(self.extra_lines(c)):
            lb.add(line, "data" if n == 0 else f"data_{n}")

        self._slot(lb, c, 1)
        specs = DISTRACTORS[: cell.distractors]
        pre = self.pre_count(cell.distractors, v)
        plan = self.shift_plan(v)
        shift = 0
        for i in range(pre):
            self._distractor(lb, c, specs[i], shift)
            if v == 1 and not self.slot2_inside_update and pre and i + 1 == pre // 2:
                self._slot(lb, c, 2)
        if plan and plan.when == "before_update":
            lb.add(plan.line.format(h=c.last))
            shift = plan.delta
        self.update_block(lb, c, shift)
        if v == 0 and not self.slot2_inside_update:
            self._slot(lb, c, 2)
        for spec in specs[pre:]:
            self._distractor(lb, c, spec, shift)
        if not compact:
            self._audit_block(lb, c, shift)
        if plan and plan.when == "end":
            lb.add(plan.line.format(h=c.last))
            shift = plan.delta

        if cell.alias == "copy":
            lb.add(self.writeback(v, c.last), "writeback")
        if cell.consumer == "SNAPSHOT":
            lb.add(f"{c.names.cur} = {self.copy_expr(v, c.store)}", "snapshot")
        self._slot(lb, c, 3)
        lb.add(f"v = {c.query_expr}", "read")
        lb.add(OPERATOR_LINES[cell.operator], "operator")
        lb.add("print(x)", "print")
        return self._honour_short_bounds(lb.program(c.query_expr), cell, c.slot1_line)

    def donor_cells(
        self,
        recipient: FactorCell,
        rng: random.Random,
        value_ok: Callable[[int, int], bool] | None = None,
    ) -> dict[str, FactorCell]:
        return make_donors(recipient, rng, value_ok)
