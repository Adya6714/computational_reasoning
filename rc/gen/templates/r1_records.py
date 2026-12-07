"""R1 templates: records reached through aliases, objects and nested dicts.

The queried record is keys[0]. Distractors only touch keys[1] and keys[2], except decoys that update a copy of
the store. Whether the update lands on the queried record is decided by the cell's ``target``.
"""
from __future__ import annotations

from rc.gen.templates.engine import Ctx, Names, RecordTemplate


def _lit(c: Ctx, make: str) -> str:
    """Dict literal body ``"k": <make(value)>, ...`` in key order."""
    return ", ".join(f'"{k}": {make.format(v=c.vals[k])}' for k in c.cell.keys[:3])


class AliasChainFn(RecordTemplate):
    """Flat dict record store, an alias chain, updates through a function, decoy updates on a copy."""

    family = "R1"
    template_id = "R1.alias_chain_fn"

    def names(self, variant: int) -> Names:
        if variant == 0:
            return Names(("view", "ref", "alt"), "snap", "cur", "credit")
        return Names(("live", "mirror", "shadow"), "bak", "now", "deposit")

    def store(self, variant: int) -> str:
        return 'db["acct"]' if variant == 0 else 'bank["ledger"]'

    def prelude(self, c: Ctx) -> list[tuple[str, str | None]]:
        body = _lit(c, "{v}")
        if c.variant == 0:
            return [(f'db = {{"acct": {{{body}}}, "log": []}}', "init")]
        return [(f'bank = {{"ledger": {{{body}}}, "audit": []}}', "init")]

    def copy_expr(self, variant: int, src: str) -> str:
        return f"dict({src})"

    def writeback(self, variant: int, h: str) -> str:
        return f"{self.store(variant)} = {h}"

    def fn_lines(self, variant: int) -> list[str]:
        if variant == 0:
            return ["def credit(store, key, amt):", "    store[key] += amt", '    db["log"].append(key)']
        return ["def deposit(acct, name, amt):", "    acct[name] += amt", '    bank["audit"].append(name)']


class ObjectAttr(RecordTemplate):
    """Account objects whose methods mutate self.bal; aliasing through a second reference to the store."""

    family = "R1"
    template_id = "R1.object_attr"

    def names(self, variant: int) -> Names:
        if variant == 0:
            return Names(("view", "ref", "alt"), "snap", "cur", "credit")
        return Names(("live", "mirror", "shadow"), "bak", "now", "add")

    def store(self, variant: int) -> str:
        return "book" if variant == 0 else "vault"

    def prelude(self, c: Ctx) -> list[tuple[str, str | None]]:
        if c.variant == 0:
            cls = "Account"
            lines: list[tuple[str, str | None]] = [
                ("import copy", None),
                ("class Account:", None),
                ("    def __init__(self, bal):", None),
                ("        self.bal = bal", None),
                ("    def credit(self, amt):", None),
                ("        self.bal += amt", None),
                ("    def debit(self, amt):", None),
                ("        self.bal -= amt", None),
            ]
            body = _lit(c, cls + "({v})")
            lines.append((f"book = {{{body}}}", "init"))
            return lines
        cls = "Wallet"
        lines = [
            ("import copy", None),
            ("class Wallet:", None),
            ("    def __init__(self, amt):", None),
            ("        self.amt = amt", None),
            ("    def add(self, n):", None),
            ("        self.amt += n", None),
            ("    def sub(self, n):", None),
            ("        self.amt -= n", None),
        ]
        body = _lit(c, cls + "({v})")
        lines.append((f"vault = {{{body}}}", "init"))
        return lines

    def copy_expr(self, variant: int, src: str) -> str:
        return f"copy.deepcopy({src})"

    def writeback(self, variant: int, h: str) -> str:
        return f"{self.store(variant)} = {h}"

    def elem(self, variant: int, h: str, kx: str) -> str:
        return f"{h}[{kx}].bal" if variant == 0 else f"{h}[{kx}].amt"

    def call_stmt(self, variant: int, h: str, kx: str, amt: str) -> str:
        method = "credit" if variant == 0 else "add"
        return f"{h}[{kx}].{method}({amt})"


class NestedRecord(RecordTemplate):
    """Three-level dict, db["users"][key]["bal"], with an alias chain over the middle level."""

    family = "R1"
    template_id = "R1.nested_record"

    def names(self, variant: int) -> Names:
        if variant == 0:
            return Names(("view", "ref", "alt"), "snap", "cur", "credit")
        return Names(("live", "mirror", "shadow"), "bak", "now", "deposit")

    def store(self, variant: int) -> str:
        return 'db["users"]' if variant == 0 else 'reg["people"]'

    def prelude(self, c: Ctx) -> list[tuple[str, str | None]]:
        if c.variant == 0:
            body = ", ".join(f'"{k}": {{"bal": {c.vals[k]}, "ops": 0}}' for k in c.cell.keys[:3])
            return [("import copy", None), (f'db = {{"users": {{{body}}}, "log": []}}', "init")]
        body = ", ".join(f'"{k}": {{"amt": {c.vals[k]}}}' for k in c.cell.keys[:3])
        return [("import copy", None), (f'reg = {{"people": {{{body}}}, "audit": []}}', "init")]

    def copy_expr(self, variant: int, src: str) -> str:
        return f"copy.deepcopy({src})"

    def writeback(self, variant: int, h: str) -> str:
        return f"{self.store(variant)} = {h}"

    def elem(self, variant: int, h: str, kx: str) -> str:
        return f'{h}[{kx}]["bal"]' if variant == 0 else f'{h}[{kx}]["amt"]'

    def fn_lines(self, variant: int) -> list[str]:
        if variant == 0:
            return ["def credit(users, key, amt):", '    users[key]["bal"] += amt', '    db["log"].append(key)']
        return ["def deposit(group, name, amt):", '    group[name]["amt"] += amt', '    reg["audit"].append(name)']
