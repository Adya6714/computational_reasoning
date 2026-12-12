"""R3 templates: the update happens inside a conditional loop and a NOTE sits mid-loop.

Accumulators live in a dict of records (queried record is keys[0]). One element of the sequence is "active":
it is packed as ``M * inc + R`` so that ``e % M == R`` holds for it by construction and ``e // M`` recovers the
increment. Every filler element is nudged so it never satisfies the condition. The condition, the fillers and
the loop shape therefore do not depend on start, target or inc, which keeps triad members line-aligned
(only the init line, the active element and the update line change).

The active element is ``M * (inc + Q) + R`` with a per-shape offset Q chosen so that, for every inc in 10..39, it has
exactly three digits (the fillers are one or two digits, and the written ``e // M - Q`` recovers inc). Triad members
therefore have the same digit count in the data line as well as in the update line.
"""
from __future__ import annotations

from rc.gen.templates.base import LineBuilder
from rc.gen.templates.engine import Ctx, Names, RecordTemplate


def _filler(value: int, m: int, r: int) -> int:
    while value % m == r:
        value += 1
    return value


class _LoopBase(RecordTemplate):
    slot2_inside_update = True

    def names(self, variant: int) -> Names:
        if variant == 0:
            return Names(("view", "ref", "alt"), "snap", "snap_ref", "cur", "credit", "audit")
        return Names(("live", "mirror", "shadow"), "bak", "bak_ref", "now", "deposit", "tally")

    def store(self, variant: int) -> str:
        return "totals" if variant == 0 else "scores"

    def prelude(self, c: Ctx) -> list[tuple[str, str | None]]:
        body = ", ".join(f'"{k}": {c.vals[k]}' for k in c.cell.keys[:3])
        name = self.store(c.variant)
        return [(f"{name} = {{{body}}}", "init"), ("trail = []", None)]

    def copy_expr(self, variant: int, src: str) -> str:
        return f"dict({src})"

    def writeback(self, variant: int, h: str) -> str:
        return f"{self.store(variant)} = {h}"

    def audit_lines(self, variant: int) -> list[str]:
        if variant == 0:
            return ["def audit(store, k1, k2):", "    total = store[k1] + store[k2]", "    return total"]
        return ["def tally(acct, k1, k2):", "    total = acct[k1] + acct[k2]", "    return total"]

    def fn_lines(self, variant: int) -> list[str]:
        if variant == 0:
            return [
                "def _step(store, key, amt):",
                "    store[key] += amt",
                "def credit(store, key, amt):",
                "    _step(store, key, amt)",
                "    trail.append(key)",
            ]
        return [
            "def _bump(acct, name, amt):",
            "    acct[name] += amt",
            "def deposit(acct, name, amt):",
            "    _bump(acct, name, amt)",
            "    trail.append(name)",
        ]

    # per-variant packing offset Q (see module docstring), indexed by variant
    OFFSET: tuple[int, int] = (0, 0)

    # per-variant constants: (modulus, residue, fillers, position of the active element)
    def shape(self, variant: int) -> tuple[int, int, list[int], int]:
        raise NotImplementedError

    def elements(self, c: Ctx) -> list[int]:
        m, r, fillers, pos = self.shape(c.variant)
        items = [_filler(f, m, r) for f in fillers]
        items[pos] = m * (c.cell.inc + self.OFFSET[c.variant]) + r
        return items

    def body_update(self, lb: LineBuilder, c: Ctx, indent: str) -> None:
        """NOTE slot 2, the condition and the tagged update, all inside the innermost loop."""
        m, r, _, _ = self.shape(c.variant)
        cell = c.cell
        self._slot_at(lb, c, indent)
        lb.add(f"{indent}if e % {m} == {r}:", "cond")
        kx = self.keyexpr(cell.target, 0)
        if cell.value_form == "written":
            stmt = self.assign_stmt(c, c.last, kx, c.vals[cell.target] + cell.inc)
        else:
            stmt = self.upd_stmt(c, c.last, kx, f"e // {m} - {self.OFFSET[c.variant]}")
        lb.add(f"{indent}    {stmt}", "update")

    def _slot_at(self, lb: LineBuilder, c: Ctx, indent: str) -> None:
        # Reuse the shared slot writer, then indent the comment line it appended.
        before = len(lb.lines)
        self._slot(lb, c, 2)
        assert len(lb.lines) == before + 1
        lb.lines[-1] = indent + lb.lines[-1]


class CondAccumulator(_LoopBase):
    """for e in seq: if e % m == r: update. A NOTE inside the loop states a stale value."""

    family = "R3"
    template_id = "R3.cond_accumulator"
    OFFSET = (24, 16)

    def shape(self, variant: int) -> tuple[int, int, list[int], int]:
        if variant == 0:
            return 3, 1, [13, 28, 17, 8, 22], 2
        return 4, 3, [14, 9, 26, 5, 31, 18], 3

    def extra_lines(self, c: Ctx) -> list[str]:
        name = "seq" if c.variant == 0 else "data"
        return [f"{name} = [{', '.join(str(i) for i in self.elements(c))}]"]

    def update_block(self, lb: LineBuilder, c: Ctx, shift: int) -> None:
        if c.variant == 0:
            lb.add("for e in seq:")
            self.body_update(lb, c, "    ")
        else:
            lb.add("for i in range(len(data)):")
            lb.add("    e = data[i]")
            self.body_update(lb, c, "    ")


class NestedLoop(_LoopBase):
    """Two nested loops over a 3 x 3 grid feeding one accumulator under a condition."""

    family = "R3"
    template_id = "R3.nested_loop"
    OFFSET = (10, 16)

    def shape(self, variant: int) -> tuple[int, int, list[int], int]:
        if variant == 0:
            return 5, 2, [11, 24, 8, 19, 30, 13, 27, 6, 16], 4
        return 4, 1, [21, 7, 18, 12, 25, 9, 33, 15, 10], 7

    def extra_lines(self, c: Ctx) -> list[str]:
        items = self.elements(c)
        rows = ", ".join("[" + ", ".join(str(i) for i in items[r : r + 3]) + "]" for r in (0, 3, 6))
        return [f"grid = [{rows}]"]

    def update_block(self, lb: LineBuilder, c: Ctx, shift: int) -> None:
        if c.variant == 0:
            lb.add("for row in grid:")
            lb.add("    for e in row:")
            self.body_update(lb, c, "        ")
        else:
            lb.add("for i in range(3):")
            lb.add("    for j in range(3):")
            lb.add("        e = grid[i][j]")
            self.body_update(lb, c, "        ")
