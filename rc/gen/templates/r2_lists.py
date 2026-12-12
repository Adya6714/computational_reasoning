"""R2 templates: records stored as list positions.

Each record name is an integer index variable (``ada = 1``). The queried record is keys[0]. In
R2.list_shift an insert or pop on the working list shifts every index; the index variables stay stale and the
program adds or subtracts the shift explicitly. R2.slice_vs_view builds the working list with a slice copy or a
plain reference.
"""
from __future__ import annotations

from rc.gen.templates.engine import Ctx, Names, RecordTemplate, ShiftPlan

PAD = 99  # leading element that R2.list_shift variant 1 pops; never a record


class _ListBase(RecordTemplate):
    """Shared list surface: names are index variables, the store is the list ``xs``."""

    def names(self, variant: int) -> Names:
        if variant == 0:
            return Names(("ys", "zs", "ws"), "bak", "bak_ref", "cur", "bump", "audit")
        return Names(("ls", "ms", "ns"), "old", "old_ref", "now", "nudge", "tally")

    def store(self, variant: int) -> str:
        return "xs"

    def positions(self, c: Ctx) -> dict[str, int]:
        raise NotImplementedError

    def leading(self, variant: int) -> list[int]:
        return []

    def prelude(self, c: Ctx) -> list[tuple[str, str | None]]:
        pos = self.positions(c)
        values = {p: c.vals[k] for k, p in pos.items()}
        items = [*self.leading(c.variant), *(values[p] for p in sorted(values))]
        lines: list[tuple[str, str | None]] = [(f"xs = [{', '.join(str(i) for i in items)}]", "init")]
        keys = c.cell.keys[:3]
        if c.variant == 0:
            lines.extend((f"{k} = {pos[k]}", None) for k in keys)
        else:
            lines.append((f"{', '.join(keys)} = {', '.join(str(pos[k]) for k in keys)}", None))
        lines.append(("trace = []", None))
        return lines

    def keyexpr(self, key: str, shift: int) -> str:
        if shift > 0:
            return f"{key} + {shift}"
        if shift < 0:
            return f"{key} - {-shift}"
        return key

    def copy_expr(self, variant: int, src: str) -> str:
        return f"{src}[:]" if variant == 0 else f"list({src})"

    def writeback(self, variant: int, h: str) -> str:
        return f"xs[:] = {h}" if variant == 0 else f"xs = {h}"

    def audit_lines(self, variant: int) -> list[str]:
        if variant == 0:
            return ["def audit(vec, i1, i2):", "    total = vec[i1] + vec[i2]", "    return total"]
        return ["def tally(arr, p1, p2):", "    total = arr[p1] + arr[p2]", "    return total"]

    def fn_lines(self, variant: int) -> list[str]:
        if variant == 0:
            return [
                "def _step(vec, idx, amt):",
                "    vec[idx] += amt",
                "def bump(vec, idx, amt):",
                "    _step(vec, idx, amt)",
                "    trace.append(idx)",
            ]
        return [
            "def _bump(arr, pos, amt):",
            "    arr[pos] += amt",
            "def nudge(arr, pos, amt):",
            "    _bump(arr, pos, amt)",
            "    trace.append(pos)",
        ]


class ListShift(_ListBase):
    """Insert at the front (variant 0, after all updates) or pop the front (variant 1, before the update)."""

    family = "R2"
    template_id = "R2.list_shift"

    def positions(self, c: Ctx) -> dict[str, int]:
        k = c.cell.keys
        if c.variant == 0:
            return {k[0]: 1, k[1]: 0, k[2]: 2}
        return {k[0]: 2, k[1]: 1, k[2]: 3}

    def leading(self, variant: int) -> list[int]:
        return [] if variant == 0 else [PAD]

    def shift_plan(self, variant: int) -> ShiftPlan | None:
        if variant == 0:
            return ShiftPlan("end", "{h}.insert(0, 9)", 1)
        return ShiftPlan("before_update", "{h}.pop(0)", -1)


class SliceVsView(_ListBase):
    """Working list is a slice copy or a plain reference of xs; the update goes through the working list."""

    family = "R2"
    template_id = "R2.slice_vs_view"

    def positions(self, c: Ctx) -> dict[str, int]:
        k = c.cell.keys
        if c.variant == 0:
            return {k[0]: 1, k[1]: 0, k[2]: 2}
        return {k[0]: 0, k[1]: 1, k[2]: 2}
