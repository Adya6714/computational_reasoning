"""Tier 2 family A1: shortest paths with a cached distance, plus the shared Tier 2 template machinery.

Skeletons:
    A1.dijkstra_cache  Dijkstra with a heap over a fixed directed graph.
    A1.bfs_levels      level-synchronous frontier expansion over integer edge lengths.

Both skeletons build the same graph for a given n_nodes: nodes 0 .. n-2 form a core (chain, skip and back edges)
and the single bridge edge (n-2, n-1) is the only way into the queried node n-1. The program computes the
distance table, stores cached = dist[q] (the stale competitor), changes one edge weight (the update), recomputes,
and reads v = dist[q] (FRESH) or v = cached (SNAPSHOT).

Triad factors: keys[0] is the bridge edge (the queried item), keys[1] is a core edge elsewhere. start is the base
weight of the changed edge, inc is the weight change, target names the changed edge. Difficulty knob: n_nodes.

The shared machinery (Domain, Names, Tail, emit_tail, tier2_donors, note_value_for, Tier2Template) is used by the
A4 and A8 modules as well, so every Tier 2 skeleton follows the same line layout and donor rule.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

try:
    from rc.gen.schema import FactorCell, Program  # type: ignore[attr-defined]
    from rc.gen.templates.base import LineBuilder, Template  # type: ignore[attr-defined]
except ImportError:
    from rc.gen.templates._tier2_shim import FactorCell, LineBuilder, Program, Template

NOTE_SLOTS = 3
NOTE_FILL: dict[int, tuple[int, ...]] = {0: (), 1: (3,), 2: (1, 3), 3: (1, 2, 3)}
POOLS = ("train", "dev", "test")
OPERATORS: dict[str, str] = {
    "v-c": "v - c",
    "v+c": "v + c",
    "v*3": "v * 3",
    "v+100": "v + 100",
    "v//5": "v // 5",
    "max(v,c)": "max(v, c)",
}
NOTE_RATES: dict[str, float] = {"none": 0.25, "stale_wrong": 0.375, "stale_correct": 0.375}
C_RANGE = (1, 2)
DISTRACTOR_RANGE = (0, 3)
ALIAS_HOP_RANGE = (0, 2)


@dataclass(frozen=True)
class Domain:
    """Legal values of the changed item: lo <= start, 1 <= inc, start + inc <= hi.

    The sampler draws start from [start_lo, start_hi] and inc from [1, hi - start]. start_lo >= lo + 1 guarantees
    that the D2 and D3 donors always exist.
    """

    lo: int
    hi: int
    start_lo: int
    start_hi: int

    def valid(self, start: int, inc: int) -> bool:
        return inc >= 1 and start >= self.lo and start + inc <= self.hi

    def draw(self, rng: random.Random) -> tuple[int, int]:
        start = rng.randint(self.start_lo, self.start_hi)
        return start, rng.randint(1, self.hi - start)


@dataclass(frozen=True)
class Names:
    """Variable names of one names pool: queried table, edited input, cache, alias handle and reader function."""

    table: str
    data: str
    cache: str
    handle: str
    reader: str


@dataclass(frozen=True)
class Tail:
    """Everything emit_tail needs to write the shared second half of a Tier 2 program."""

    names: Names
    subscript: str
    compute: tuple[str, ...]
    update: str
    recompute: tuple[str, ...]


def note_value_for(note: str, consumer: str, stale: int, fresh: int) -> int | None:
    """NOTE value for a cell, given the executed pre-update value (stale) and post-update value (fresh).

    stale_wrong states the pre-update value; stale_correct states the value the consumer line actually reads.
    Both inputs must come from running the program; templates never compute them.
    """
    if note == "none":
        return None
    if note == "stale_wrong":
        return stale
    return fresh if consumer == "FRESH" else stale


def draw_factors(rng: random.Random, names_pool: str | None = None) -> dict[str, Any]:
    """Draw the surface factors shared by all Tier 2 skeletons (note_value is left for execution to resolve)."""
    note = rng.choices(list(NOTE_RATES), weights=list(NOTE_RATES.values()))[0]
    return {
        "alias": rng.choice(["alias", "copy"]),
        "consumer": rng.choice(["FRESH", "SNAPSHOT"]),
        "note": note,
        "note_value": None,
        "dose": 0 if note == "none" else rng.randint(1, NOTE_SLOTS),
        "value_form": rng.choice(["computed", "written"]),
        "distractors": rng.randint(*DISTRACTOR_RANGE),
        "alias_hops": rng.randint(*ALIAS_HOP_RANGE),
        "via_call": rng.random() < 0.5,
        "operator": rng.choice(list(OPERATORS)),
        "names_pool": names_pool if names_pool is not None else rng.choice(POOLS),
    }


def tier2_donors(recipient: FactorCell, rng: random.Random, domain: Domain) -> dict[str, FactorCell]:
    """Donors D1 to D3: all target the queried item; every other setting is copied from the recipient.

    D1 keeps (s1, k1). D2 has s2 + k2 == s1 + k1 with k2 != k1. D3 keeps k1 with s3 != s1.
    """
    queried = recipient.keys[0]
    if recipient.target == queried:
        raise ValueError("the recipient must target the non-queried item keys[1]")
    s1, k1 = recipient.start, recipient.inc
    total = s1 + k1
    k2_options = [k for k in range(1, total - domain.lo + 1) if k != k1]
    s3_options = [s for s in range(domain.lo, domain.hi - k1 + 1) if s != s1]
    if not k2_options or not s3_options:
        raise ValueError(f"no D2/D3 donor exists for start={s1}, inc={k1} in {domain}")
    k2 = rng.choice(k2_options)
    s3 = rng.choice(s3_options)

    def donor(start: int, inc: int) -> FactorCell:
        return recipient.model_copy(update={"target": queried, "start": start, "inc": inc})

    return {"D1": donor(s1, k1), "D2": donor(total - k2, k2), "D3": donor(s3, k1)}


def update_rhs(cell: FactorCell, lhs: str, base: int) -> str:
    """New value of the updated slot: `lhs + inc` (computed) or the literal base + inc (written)."""
    return f"{lhs} + {cell.inc}" if cell.value_form == "computed" else str(base + cell.inc)


def access(cell: FactorCell, names: Names, table: str, subscript: str) -> str:
    """Expression that reads the queried state from a table, directly or through the reader function."""
    return f"{names.reader}({table})" if cell.via_call else f"{table}{subscript}"


def emit_reader(b: LineBuilder, cell: FactorCell, names: Names, subscript: str) -> None:
    """Define the reader function when the cell reads the state via a call."""
    if cell.via_call:
        b.add(f"def {names.reader}(table):")
        b.add(f"    return table{subscript}")
        b.add("")


def emit_note(b: LineBuilder, cell: FactorCell, state: str, slot: int) -> None:
    """Write NOTE slot `slot`: the cached-earlier claim if NOTE_FILL[dose] uses it, otherwise `# NOTE: none`."""
    if cell.note != "none" and slot in NOTE_FILL[cell.dose]:
        b.add(f"# NOTE (cached earlier): {state} is {cell.note_value}", f"note_{slot}")
    else:
        b.add("# NOTE: none", f"note_{slot}")


def emit_tail(b: LineBuilder, cell: FactorCell, tail: Tail) -> str:
    """Write compute, cache, update, recompute, distractors, handles, read, operator and print; return query_expr."""
    names = tail.names
    state = f"{names.table}{tail.subscript}"
    b.add(f"c = {cell.params['c']}")
    for line in tail.compute:
        b.add(line)
    b.add(f"{names.cache} = {access(cell, names, names.table, tail.subscript)}", "cache")
    emit_note(b, cell, state, 1)
    b.add(tail.update, "update")
    emit_note(b, cell, state, 2)
    for line in tail.recompute:
        b.add(line)
    for i in range(1, cell.distractors + 1):
        b.add(f"spare{i} = len({names.data}) + {i}")
    emit_note(b, cell, state, 3)
    table = names.table
    for hop in range(1, cell.alias_hops + 1):
        source = f"list({table})" if hop == 1 and cell.alias == "copy" else table
        table = f"{names.handle}{hop}"
        b.add(f"{table} = {source}")
    query = names.cache if cell.consumer == "SNAPSHOT" else access(cell, names, table, tail.subscript)
    b.add(f"v = {query}", "read")
    b.add(f"x = {OPERATORS[cell.operator]}")
    b.add("print(x)", "print")
    return query


class Tier2Template:
    """Common render/donor/sample flow; subclasses supply the skeleton body and the value sampler."""

    family: str = ""
    skeletons: tuple[str, ...] = ()
    knob: str = ""
    levels: tuple[int, ...] = ()
    domain: Domain = Domain(1, 20, 2, 16)

    def __init__(self, template_id: str) -> None:
        if template_id not in self.skeletons:
            raise ValueError(f"unknown {self.family} skeleton {template_id!r}")
        self.template_id = template_id

    def check(self, cell: FactorCell) -> None:
        """Reject cells this skeleton cannot render faithfully."""
        if cell.family != self.family or cell.template_id != self.template_id:
            raise ValueError(f"cell is for {cell.template_id}, not {self.template_id}")
        if len(cell.keys) != 2 or cell.keys[0] == cell.keys[1] or cell.target not in cell.keys:
            raise ValueError(f"keys must be (queried, other) and contain the target: {cell.keys}, {cell.target}")
        if not self.domain.valid(cell.start, cell.inc):
            raise ValueError(f"start={cell.start}, inc={cell.inc} outside {self.domain}")
        if cell.operator not in OPERATORS:
            raise ValueError(f"unknown operator {cell.operator!r}")
        if cell.names_pool not in POOLS:
            raise ValueError(f"unknown names pool {cell.names_pool!r}")
        if not 0 <= cell.dose <= NOTE_SLOTS or cell.distractors < 0 or cell.alias_hops < 0:
            raise ValueError("dose, distractors and alias_hops out of range")
        if cell.note != "none" and cell.dose > 0 and cell.note_value is None:
            raise ValueError("note_value must be resolved by execution before rendering a NOTE")
        if cell.params.get("difficulty") not in self.levels:
            raise ValueError(f"difficulty must be one of {self.levels}")

    def render(self, cell: FactorCell) -> Program:
        self.check(cell)
        return self.body(cell)

    def donor_cells(self, recipient: FactorCell, rng: random.Random) -> dict[str, FactorCell]:
        self.check(recipient)
        return tier2_donors(recipient, rng, self.domain)

    def sample_cell(
        self, rng: random.Random, difficulty: int | None = None, names_pool: str | None = None
    ) -> FactorCell:
        """Draw a recipient cell (target = keys[1]); note_value stays None until resolved by execution."""
        factors = draw_factors(rng, names_pool)
        level = difficulty if difficulty is not None else rng.choice(self.levels)
        if level not in self.levels:
            raise ValueError(f"difficulty must be one of {self.levels}")
        start, inc = self.domain.draw(rng)
        keys, params = self.draw_values(rng, level, start)
        params = {"difficulty": level, "c": rng.randint(*C_RANGE), **params}
        return FactorCell(
            family=self.family,
            template_id=self.template_id,
            start=start,
            target=keys[1],
            inc=inc,
            keys=keys,
            params=params,
            **factors,
        )

    def body(self, cell: FactorCell) -> Program:
        raise NotImplementedError

    def draw_values(self, rng: random.Random, level: int, start: int) -> tuple[tuple[str, str], dict[str, int]]:
        raise NotImplementedError


def edge_list(n_nodes: int) -> list[tuple[int, int]]:
    """Fixed directed edges for n_nodes: core chain, skip and back edges on 0 .. n-2, then the bridge into n-1."""
    core = n_nodes - 1
    edges = [(i, i + 1) for i in range(core - 1)]
    edges += [(i, i + 2) for i in range(core - 2)]
    edges += [(i + 2, i) for i in range(1, core - 2, 2)]
    edges.append((n_nodes - 2, n_nodes - 1))
    return sorted(edges)


def bridge_index(n_nodes: int) -> int:
    return edge_list(n_nodes).index((n_nodes - 2, n_nodes - 1))


def edge_key(index: int) -> str:
    """Item key of an edge; zero-padded so every key of a cell has the same length."""
    return f"e{index:02d}"


A1_NAMES = {
    "train": Names(table="dist", data="edges", cache="cached", handle="view", reader="read_dist"),
    "dev": Names(table="cost", data="links", cache="saved", handle="ref", reader="read_cost"),
    "test": Names(table="best", data="arcs", cache="before", handle="handle", reader="read_best"),
}
A1_FUNCS = {
    "A1.dijkstra_cache": {"train": "shortest", "dev": "settle", "test": "relax"},
    "A1.bfs_levels": {"train": "levels", "dev": "spread", "test": "expand"},
}


def dijkstra_lines(func: str, table: str) -> list[str]:
    return [
        "import heapq",
        "",
        f"def {func}(graph, n, src):",
        f"    {table} = [9999] * n",
        f"    {table}[src] = 0",
        "    heap = [(0, src)]",
        "    while heap:",
        "        d, a = heapq.heappop(heap)",
        f"        if d > {table}[a]:",
        "            continue",
        "        for u, b, w in graph:",
        f"            if u == a and d + w < {table}[b]:",
        f"                {table}[b] = d + w",
        "                heapq.heappush(heap, (d + w, b))",
        f"    return {table}",
        "",
    ]


def bfs_lines(func: str, table: str) -> list[str]:
    return [
        f"def {func}(graph, n, src):",
        f"    {table} = [-1] * n",
        f"    {table}[src] = 0",
        "    level = 0",
        f"    while -1 in {table}:",
        "        level = level + 1",
        "        for u, b, w in graph:",
        f"            if {table}[b] == -1 and {table}[u] != -1 and {table}[u] + w == level:",
        f"                {table}[b] = level",
        f"    return {table}",
        "",
    ]


class A1Paths(Tier2Template):
    """Shortest-path skeletons; params: difficulty, n_nodes, c, w0 .. w{m-1} (base weight of every edge)."""

    family = "A1"
    skeletons = ("A1.dijkstra_cache", "A1.bfs_levels")
    knob = "n_nodes"
    levels = (1, 2, 3, 4, 5)
    domain = Domain(lo=1, hi=20, start_lo=2, start_hi=16)
    weight_range = (1, 20)

    def check(self, cell: FactorCell) -> None:
        super().check(cell)
        n = cell.params.get("n_nodes")
        if n != 4 + cell.params["difficulty"]:
            raise ValueError("n_nodes must equal 4 + difficulty")
        m = len(edge_list(n))
        if cell.keys[0] != edge_key(bridge_index(n)):
            raise ValueError(f"keys[0] must be the bridge edge {edge_key(bridge_index(n))}")
        if cell.keys[1] not in {edge_key(i) for i in range(m)}:
            raise ValueError(f"keys[1] must name an edge e00 .. {edge_key(m - 1)}")
        if any(f"w{i}" not in cell.params for i in range(m)):
            raise ValueError("params must hold a base weight w{i} for every edge")

    def draw_values(self, rng: random.Random, level: int, start: int) -> tuple[tuple[str, str], dict[str, int]]:
        n = 4 + level
        m = len(edge_list(n))
        bridge = bridge_index(n)
        other = rng.choice([i for i in range(m) if i != bridge])
        params = {"n_nodes": n, **{f"w{i}": rng.randint(*self.weight_range) for i in range(m)}}
        params[f"w{other}"] = start
        return (edge_key(bridge), edge_key(other)), params

    def body(self, cell: FactorCell) -> Program:
        n = cell.params["n_nodes"]
        names = A1_NAMES[cell.names_pool]
        func = A1_FUNCS[self.template_id][cell.names_pool]
        subscript = f"[{n - 1}]"
        changed = int(cell.target[1:])
        b = LineBuilder()
        algorithm = dijkstra_lines if self.template_id == "A1.dijkstra_cache" else bfs_lines
        for line in algorithm(func, names.table):
            b.add(line)
        emit_reader(b, cell, names, subscript)
        b.add(f"{names.data} = [")
        for i, (u, w) in enumerate(edge_list(n)):
            weight = cell.start if i == changed else cell.params[f"w{i}"]
            b.add(f"    [{u}, {w}, {weight}],", "init" if edge_key(i) == cell.keys[0] else None)
        b.add("]")
        b.add(f"n = {n}")
        call = f"{names.table} = {func}({names.data}, n, 0)"
        lhs = f"{names.data}[{changed}][2]"
        tail = Tail(
            names=names,
            subscript=subscript,
            compute=(call,),
            update=f"{lhs} = {update_rhs(cell, lhs, cell.start)}",
            recompute=(call,),
        )
        return b.program(emit_tail(b, cell, tail))


DIJKSTRA_CACHE = A1Paths("A1.dijkstra_cache")
BFS_LEVELS = A1Paths("A1.bfs_levels")
TEMPLATES: dict[str, Template] = {t.template_id: t for t in (DIJKSTRA_CACHE, BFS_LEVELS)}
