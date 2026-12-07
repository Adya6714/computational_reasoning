"""Experiment E2 (runbook S7.2 to S7.7): interchange interventions on donor triads at held-out operators.

A unit is one donor triad scored under one consumer operator: a recipient program R, three token-aligned donors
D1, D2, D3 (D1 and D2 reach the same value by different updates, D1 and D3 apply the same update to different
starts), optional control programs, and the oracle prediction of R's printed answer after each donor patch under
every rival. Units arrive as JSONL (optionally zstd), one ``Unit`` per line:

    unit_id, triad_id, family_id, split, operator, template_id, value_form
    programs             {role: {text, lines, query_expr}}; roles recipient, D1, D2, D3 are required,
                         unrelated (R asks the other key), snapshot (R reads the pre-update snapshot) and
                         reverse (D1 asking R's operator; defaults to D1) are optional
    predictions          {value, instruction, binding, none: [p_D1, p_D2, p_D3]}
    extra_rivals         {name: [p_D1, p_D2, p_D3]}, also scored teacher-forced (optional)
    control_predictions  {unrelated: {key: [3]}, snapshot: {key: [3]}, reverse: {key: [1]}}

``lines`` is the generator's 1-based line map (update, read, note_k, ...). Token positions are found per tokenizer:
``pos_<tag>`` is the last token of that line, ``pos_read`` the last token of ``query_expr`` on the read line and
``pos_pre_answer`` the last prompt token.

Stages (each a CLI command under ``rc e2``):

    units      S7.2  pick per_family triads per dev family and ``pick`` held-out operators that pass distinctness
    sweep      S7.3  every layer x {pos_update, pos_read, pos_pre_answer} x {resid, attn, mlp}, D1 to D3 patched
                     into R, teacher-forced margins only; shardable by layer (layer % n == i)
    localize   S7.3 to S7.5  top_k sweep sites plus DAS (rank 1, 4, 16 at the top das.top_sites (layer, position)
                     pairs, trained on training-operator units) with free generation, teacher-forced margins and
                     every control; applies the pre-specified site rule and proposes sites.yaml
    write-sites      S7.5  copy the proposal (and any DAS basis) into prereg/
    test       S7.7  the frozen site only, on the sealed test units opened through rc.analysis.sealed.open_test
    estimate         dry-run pass, token and rupee count for every stage (also ``--dry-run`` on each stage)

Controls, each run with free generation and teacher-forced scores (design_v1.1.md worked example):

    self_swap      R's own activation at the site, captured in a separate pass             predicts none
    sham           a hook at the site that writes the hidden state back unchanged           predicts none
    random         n_seeds equal-norm random directions (DAS: random rank-k subspaces)      predicts none
    non_candidate  the same layer and kind at the first of non_candidate_lines present      predicts none
    unrelated      donors patched into R asking the other key                               control_predictions
    snapshot       donors patched into R reading the pre-update snapshot                    control_predictions
    reverse        R patched into D1 (the reverse swap direction)                           control_predictions

Every patched pass reuses an unpatched prefix cache of the tokens before the patch position and runs only the
suffix with the patch hook, then scores rival strings and decodes greedily from that suffix's KV cache. A patch
at position p cannot change earlier tokens, so this is exact; tests check it against rc.run.score and
rc.run.generate.

Labels come from rc.analysis.triad_rule.label_triad. Win share (prereg/triad_rule.md step 3) is labelled triads
over all scored triads, per family, then averaged over families. The site rule (S7.5) and the random median are
documented on ``evaluate`` and ``choose_site``.

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import shutil
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer
import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from rc.analysis import triad_rule
from rc.analysis.stats import family_bootstrap, lofo_range
from rc.common.hashing import sha256_file
from rc.common.manifest import MANIFEST_NAME, ROOT, finish_manifest, write_manifest
from rc.run import hooks
from rc.run.generate import parse_int, stop_ids
from rc.run.prompts import encode, render
from rc.run.score import pad_id, rival_ids

TRAIN_OPERATORS = ("v-c", "v+c")
HELDOUT_OPERATORS = ("v*3", "v+100", "v//5", "max(v,c)")
DONORS = ("D1", "D2", "D3")
REQUIRED_ROLES = ("recipient", *DONORS)
PATTERNS = triad_rule.PATTERNS
RIVALS = (*PATTERNS, triad_rule.NONE)
POSITIONS = ("pos_update", "pos_read", "pos_pre_answer")
KINDS = ("resid", "attn", "mlp")
NULL_CONTROLS = ("self_swap", "sham", "random", "non_candidate")
PREDICTION_CONTROLS = ("unrelated", "snapshot", "reverse")
CONDITIONS = ("targeted", *NULL_CONTROLS, *PREDICTION_CONTROLS)
CONTROL_LENGTHS = {"unrelated": 3, "snapshot": 3, "reverse": 1}
UNIT_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
UNITS_NAME = "triads_e2.jsonl.zst"
SITES_NAME = "sites.yaml"
SUMS_NAME = "SHA256SUMS"
PREREG_SITES = Path("prereg") / SITES_NAME
PREREG_DAS = Path("prereg") / "das"
SITE_RULE = (
    "Primary site = highest dev family-mean win share for any pattern whose advantage over the strongest control "
    "has a dev bootstrap interval above zero. Ties go to the earlier layer, then the lower-dimensional "
    "intervention (tie_order). Up to two secondary sites are reported as exploratory. (runbook S7.5)"
)

DEFAULTS: dict[str, Any] = {
    "seed": 0,
    "positions": list(POSITIONS),
    "kinds": list(KINDS),
    "top_k": 10,
    "random_seeds": hooks.N_CONTROL_SEEDS,
    "non_candidate_lines": ["note_1", "snap"],
    "conditions": list(CONDITIONS),
    "max_rows": 64,
    "max_new_tokens": 8,
    "n_secondary": 2,
    "tie_order": ["das1", "das4", "resid", "attn", "mlp", "das16"],
    "das": {"top_sites": 5, "ranks": [1, 4, 16], "lr": 1e-3, "batch_size": 32, "steps": 200, "epochs": None},
    "cost": {
        "prompt_tokens": 600,
        "suffix_fraction": {"pos_update": 0.25, "pos_read": 0.06},
        "answer_tokens": 4,
        "gen_steps": 5,
        "pass_overhead_s": 0.025,
        "tokens_per_second": 12000,
        "train_slowdown": 3.0,
        "rupees_per_gpu_hour": 84.0,
        "gst": 0.18,
        "setup_hours_per_instance": 0.5,
        "instances": 3,
        "n_units": 240,
        "n_test_units": 240,
        "n_train_units": 240,
    },
}


# ---------------------------------------------------------------------------------------------------------------
# Unit schema, distinctness, IO and the S7.2 selection
# ---------------------------------------------------------------------------------------------------------------


class ProgramSpec(BaseModel):
    """One rendered program with its 1-based line map and the expression the read line queries."""

    model_config = ConfigDict(frozen=True)

    text: str
    lines: dict[str, int]
    query_expr: str


class Unit(BaseModel):
    """A donor triad under one operator, with the oracle predictions for every rival and control."""

    model_config = ConfigDict(frozen=True)

    unit_id: str
    triad_id: str
    family_id: str
    split: str
    operator: str
    template_id: str = ""
    value_form: str = ""
    programs: dict[str, ProgramSpec]
    predictions: dict[str, list[int]]
    extra_rivals: dict[str, list[int]] = {}
    control_predictions: dict[str, dict[str, list[int]]] = {}

    @model_validator(mode="after")
    def _check(self) -> Unit:
        if not UNIT_ID_RE.match(self.unit_id):
            raise ValueError(f"unit_id {self.unit_id!r} must match {UNIT_ID_RE.pattern}")
        missing = [r for r in REQUIRED_ROLES if r not in self.programs]
        if missing:
            raise ValueError(f"{self.unit_id}: missing programs {missing}")
        if set(self.predictions) != set(RIVALS):
            raise ValueError(f"{self.unit_id}: predictions must have exactly {RIVALS}")
        for name, p in {**self.predictions, **self.extra_rivals}.items():
            if len(p) != 3:
                raise ValueError(f"{self.unit_id}: {name} must predict three answers")
        for cond, table in self.control_predictions.items():
            if cond not in CONTROL_LENGTHS:
                raise ValueError(f"{self.unit_id}: unknown control {cond!r}")
            if cond != "reverse" and cond not in self.programs:
                raise ValueError(f"{self.unit_id}: control {cond!r} has predictions but no program")
            if any(len(v) != CONTROL_LENGTHS[cond] for v in table.values()):
                raise ValueError(f"{self.unit_id}: {cond} predictions must have {CONTROL_LENGTHS[cond]} entries")
        return self


def make_unit_id(triad_id: str, operator: str) -> str:
    """File-safe id for (triad, operator)."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", f"{triad_id}.{operator}")


def rejection_reason(predictions: Mapping[str, Sequence[int]]) -> str | None:
    """Why a unit cannot separate the rivals (runbook S2.3), or None if it can.

    Within each donor the four rival answers must differ; value must predict D1 = D2 != D3, instruction
    D1 = D3 != D2, binding all equal and different from none, none all equal."""
    pred = {k: tuple(int(x) for x in predictions[k]) for k in RIVALS}
    for d in range(3):
        seen: dict[int, str] = {}
        for k in RIVALS:
            if pred[k][d] in seen:
                return f"collision:{seen[pred[k][d]]}={k}"
            seen[pred[k][d]] = k
    v, i, b, n = (pred[k] for k in RIVALS)
    if not (v[0] == v[1] != v[2]):
        return "signature:value"
    if not (i[0] == i[2] != i[1]):
        return "signature:instruction"
    if not (b[0] == b[1] == b[2] and b[0] != n[0]):
        return "signature:binding"
    if not (n[0] == n[1] == n[2]):
        return "signature:none"
    return None


def read_units(path: str | Path) -> list[Unit]:
    """Units from a JSONL file, zstd-compressed when the name ends in .zst."""
    p = Path(path)
    raw = p.read_bytes()
    if p.suffix == ".zst":
        import zstandard

        raw = zstandard.ZstdDecompressor().decompress(raw, max_output_size=1 << 31)
    units = [Unit.model_validate_json(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    ids = [u.unit_id for u in units]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{p}: duplicate unit ids")
    return units


def write_units(units: Iterable[Unit], path: str | Path) -> Path:
    """Write units as JSONL (zstd when the name ends in .zst); refuses to overwrite."""
    p = Path(path)
    data = "".join(u.model_dump_json() + "\n" for u in units).encode("utf-8")
    if p.suffix == ".zst":
        import zstandard

        data = zstandard.ZstdCompressor(level=10).compress(data)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "xb") as f:
        f.write(data)
    return p


def _rank(*parts: object) -> str:
    return hashlib.sha256(":".join(str(x) for x in parts).encode("utf-8")).hexdigest()


def select_units(
    units: Sequence[Unit], split: str = "dev", per_family: int = 3, pick: int = 2,
    operators: Sequence[str] = HELDOUT_OPERATORS, seed: int = 0,
) -> tuple[list[Unit], dict[str, Any]]:
    """S7.2: per family, ``per_family`` triads with ``pick`` operators each that pass distinctness.

    Triads and operators are ordered by sha256 of (seed, id) so the draw is reproducible and blind to outcomes."""
    rejections: Counter[str] = Counter()
    passing: dict[str, dict[str, list[Unit]]] = {}
    for u in units:
        if u.split != split or u.operator not in operators:
            continue
        reason = rejection_reason(u.predictions)
        if reason:
            rejections[reason] += 1
            continue
        passing.setdefault(u.family_id, {}).setdefault(u.triad_id, []).append(u)
    chosen: list[Unit] = []
    short: list[str] = []
    for fam in sorted(passing):
        triads = sorted(passing[fam], key=lambda t: _rank(seed, t))
        taken = 0
        for t in triads:
            ops = sorted(passing[fam][t], key=lambda u: _rank(seed, t, u.operator))
            if len(ops) < pick:
                continue
            chosen.extend(ops[:pick])
            taken += 1
            if taken == per_family:
                break
        if taken < per_family:
            short.append(fam)
    report = dict(split=split, per_family=per_family, pick=pick, operators=list(operators), seed=seed,
                  n_families=len({u.family_id for u in chosen}), n_units=len(chosen),
                  families_short=short, rejections=dict(rejections))
    return chosen, report


# ---------------------------------------------------------------------------------------------------------------
# Token positions and per-unit activations
# ---------------------------------------------------------------------------------------------------------------


def program_positions(tok, spec: ProgramSpec) -> tuple[list[int], dict[str, int]]:
    """P1 token ids for ``spec`` and the named token positions (see module docstring)."""
    text = render(tok, spec.text)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    if ids != encode(tok, text):
        raise RuntimeError("offset tokenisation disagrees with rc.run.prompts.encode")
    offsets = [tuple(o) for o in enc["offset_mapping"]]
    body = spec.text.rstrip("\n")
    start = text.find(body)
    if start < 0 or text.find(body, start + 1) >= 0:
        raise ValueError("program text must appear exactly once in the rendered prompt")
    line_start = [start]
    for line in body.split("\n")[:-1]:
        line_start.append(line_start[-1] + len(line) + 1)
    lines = body.split("\n")

    def token_at(c: int) -> int:
        for i, (a, b) in enumerate(offsets):
            if a <= c < b:
                return i
        raise ValueError(f"no token covers character {c}")

    def line_end(n: int) -> int:
        if not 1 <= n <= len(lines) or not lines[n - 1].strip():
            raise ValueError(f"line {n} is missing or blank")
        return line_start[n - 1] + len(lines[n - 1].rstrip()) - 1

    pos = {f"pos_{name}": token_at(line_end(n)) for name, n in spec.lines.items()}
    if "read" in spec.lines:
        n = spec.lines["read"]
        k = lines[n - 1].rfind(spec.query_expr)
        if k < 0:
            raise ValueError(f"query_expr {spec.query_expr!r} not on the read line")
        pos["pos_read"] = token_at(line_start[n - 1] + k + len(spec.query_expr) - 1)
    pos["pos_pre_answer"] = len(ids) - 1
    return ids, pos


@dataclass
class Prepared:
    """Token ids, named positions and captured site activations [P, d] for every program of one unit."""

    unit: Unit
    ids: dict[str, list[int]]
    pos: dict[str, dict[str, int]]
    acts: dict[str, dict[tuple[str, int], Any]]
    order: dict[str, list[str]]

    def vec(self, role: str, site: str, layer: int, position: str):
        return self.acts[role][(site, layer)][self.order[role].index(position)]

    def has(self, roles: Iterable[str], position: str) -> bool:
        return all(position in self.pos.get(r, {}) for r in roles)


def prepare(loaded, unit: Unit, layers: Sequence[int], sites: Sequence[str] = KINDS) -> Prepared:
    """One capture pass per program at every named position, for ``sites`` at ``layers``."""
    import torch

    ids, pos, acts, order = {}, {}, {}, {}
    for role, spec in unit.programs.items():
        ids[role], pos[role] = program_positions(loaded.tok, spec)
        order[role] = list(pos[role])
        store: dict = {}
        if layers:
            idx = [pos[role][n] for n in order[role]]
            with torch.no_grad(), ExitStack() as stack:
                for s in sites:
                    stack.enter_context(hooks.capture(loaded, s, list(layers), store, idx))
                loaded.model(input_ids=torch.tensor([ids[role]], device=loaded.device))
        acts[role] = {k: v[0] for k, v in store.items()}
    return Prepared(unit=unit, ids=ids, pos=pos, acts=acts, order=order)


# ---------------------------------------------------------------------------------------------------------------
# Interventions and the patched-run engine
# ---------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Intervention:
    """A site: kind in {resid, attn, mlp, das}, layer, named position; DAS carries an orthonormal basis R [d, rank]."""

    kind: str
    layer: int
    position: str
    rank: int | None = None
    R: Any = field(default=None, compare=False, repr=False)

    @property
    def family(self) -> str:
        return f"das{self.rank}" if self.kind == "das" else self.kind

    @property
    def id(self) -> str:
        return f"L{self.layer}.{self.position}.{self.family}"

    @property
    def site(self) -> str:
        return "resid" if self.kind in ("resid", "das") else self.kind

    def at(self, position: str) -> Intervention:
        return replace(self, position=position)

    def meta(self) -> dict[str, Any]:
        return dict(intervention=self.id, kind=self.kind, layer=self.layer, position=self.position,
                    rank=-1 if self.rank is None else self.rank)

    def patch(self, loaded, positions: Sequence[int], values):
        if self.kind == "resid":
            return hooks.patch_resid(loaded, self.layer, positions, values)
        if self.kind in hooks.COMPONENTS:
            return hooks.patch_component(loaded, self.layer, self.kind, positions, values)
        if self.kind == "das":
            return hooks.patch_subspace(loaded, self.layer, positions, self.R, values)
        raise ValueError(f"unknown kind {self.kind!r}")

    def random(self, loaded, positions: Sequence[int], values, n_seeds: int, seed: int):
        rank = self.rank if self.kind == "das" else None
        return hooks.random_control(loaded, self.layer, positions, values, n_seeds=n_seeds, seed=seed, rank=rank,
                                    site=self.site)

    def sham(self, loaded, positions: Sequence[int]):
        return hooks.sham(loaded, self.site, self.layer, positions)


@dataclass(frozen=True)
class Request:
    """One patched row: the source vector [d] (None for unpatched or sham rows) and the rival table to score."""

    vec: Any
    table: dict[str, int]


@dataclass(frozen=True)
class Result:
    """Greedy text and parsed integer, teacher-forced logP for every table key, and the top-scoring value."""

    text: str | None
    value: int | None
    logp: dict[str, float]
    pick: int | None


MakeCM = Callable[[Any, int, int], Any]


class Engine:
    """Runs patched passes from a cached unpatched prefix: suffix pass under the hook, then scoring and decoding."""

    def __init__(self, loaded, max_new_tokens: int = 8, max_rows: int = 64) -> None:
        import inspect

        self.loaded = loaded
        self.max_new_tokens = max_new_tokens
        self.max_rows = max_rows
        params = inspect.signature(loaded.model.forward).parameters
        self._cache_kw = "cache" if "cache" in params else "past_key_values"
        self._stops = stop_ids(loaded)
        self._pad = pad_id(loaded.tok)
        self._prefix: dict[tuple[int, ...], Any] = {}
        self._conts: dict[tuple[int, ...], dict[int, list[int]]] = {}
        self.n_passes = 0
        self.n_tokens = 0

    def reset(self) -> None:
        self._prefix.clear()

    def _forward(self, x, cache, keep: int | None = None):
        kw: dict[str, Any] = {"use_cache": True}
        if cache is not None:
            kw[self._cache_kw] = cache
        if keep is not None:
            kw["logits_to_keep"] = keep
        out = self.loaded.model(input_ids=x.to(self.loaded.device), **kw)
        self.n_passes += 1
        self.n_tokens += int(x.numel())
        new = getattr(out, "cache", None)
        return out.logits, (new if new is not None else out.past_key_values)

    def _expand(self, ids: Sequence[int], p: int, rows: int):
        import torch

        if p == 0:
            return None
        key = tuple(ids[:p])
        if key not in self._prefix:
            _, self._prefix[key] = self._forward(torch.tensor([list(key)]), None, keep=1)
        cache = copy.deepcopy(self._prefix[key])
        cache.reorder_cache(torch.zeros(rows, dtype=torch.long, device=self.loaded.device))
        return cache

    def _cont_ids(self, values: Sequence[int]) -> dict[int, list[int]]:
        key = tuple(values)
        if key not in self._conts:
            ids = rival_ids(self.loaded.tok, {str(v): int(v) for v in values})
            self._conts[key] = {int(v): ids[str(v)] for v in values}
        return self._conts[key]

    def _teacher_forced(self, last, cache, rows: list[tuple[int, list[int]]]) -> list[float]:
        import torch

        out: list[float] = []
        for start in range(0, len(rows), self.max_rows):
            chunk = rows[start : start + self.max_rows]
            vals = [float(last[b, c[0]]) for b, c in chunk]
            n = max(len(c) for _, c in chunk) - 1
            if n > 0:
                sub = copy.deepcopy(cache)
                sub.reorder_cache(torch.tensor([b for b, _ in chunk], device=self.loaded.device))
                x = torch.full((len(chunk), n), self._pad, dtype=torch.long)
                for i, (_, c) in enumerate(chunk):
                    if len(c) > 1:
                        x[i, : len(c) - 1] = torch.tensor(c[:-1])
                lp = torch.log_softmax(self._forward(x, sub)[0].float(), dim=-1)
                for i, (_, c) in enumerate(chunk):
                    vals[i] += sum(float(lp[i, t - 1, c[t]]) for t in range(1, len(c)))
            out.extend(vals)
        return out

    def _greedy(self, last, cache) -> list[tuple[str, int | None]]:
        B = last.shape[0]
        nxt = last.argmax(dim=-1)
        new: list[list[int]] = [[] for _ in range(B)]
        done = [False] * B
        for step in range(self.max_new_tokens):
            for b in range(B):
                if not done[b]:
                    new[b].append(int(nxt[b]))
                    done[b] = int(nxt[b]) in self._stops
            if all(done) or step == self.max_new_tokens - 1:
                break
            logits, cache = self._forward(nxt[:, None], cache, keep=1)
            nxt = logits[:, -1].float().argmax(dim=-1)
        texts = [self.loaded.tok.decode(t, skip_special_tokens=True) for t in new]
        return [(t, parse_int(t)) for t in texts]

    def run(
        self, ids: Sequence[int], p: int, requests: Sequence[Request], make_cm: MakeCM, groups: int = 1,
        tf: bool = True, gen: bool = True,
    ) -> list[list[Result]]:
        """Results [group][request] for ``requests`` patched at absolute position ``p`` of ``ids``.

        ``make_cm(values, first_group, n_groups)`` returns the hook context for the suffix pass, where ``values``
        is [rows, 1, d] in seed-major order (rows [g*m, (g+1)*m) are group g) and the patch index is 0."""
        import torch

        if not 0 <= p < len(ids):
            raise IndexError(f"position {p} outside a prompt of {len(ids)} tokens")
        with_vec = [r.vec is not None for r in requests]
        if any(with_vec) and not all(with_vec):
            raise ValueError("requests must all carry a vector or none")
        m = len(requests)
        base = torch.stack([r.vec for r in requests]) if all(with_vec) else None
        conts = [self._cont_ids(list(dict.fromkeys(r.table.values()))) for r in requests]
        per_chunk = max(1, self.max_rows // m)
        results: list[list[Result]] = []
        with torch.no_grad():
            for g0 in range(0, groups, per_chunk):
                ng = min(per_chunk, groups - g0)
                B = ng * m
                values = None if base is None else base.unsqueeze(1).repeat(ng, 1, 1)
                cache = self._expand(ids, p, B)
                x = torch.tensor([list(ids[p:])] * B)
                with make_cm(values, g0, ng):
                    logits, cache = self._forward(x, cache, keep=1)
                last = torch.log_softmax(logits[:, -1].float(), dim=-1)
                lps: list[dict[int, float]] = [{} for _ in range(B)]
                if tf:
                    rows = [(b, c) for b in range(B) for c in conts[b % m].values()]
                    flat = iter(self._teacher_forced(last, cache, rows))
                    for b in range(B):
                        lps[b] = {v: next(flat) for v in conts[b % m]}
                gens = self._greedy(last, cache) if gen else [(None, None)] * B
                for g in range(ng):
                    row = []
                    for j, r in enumerate(requests):
                        b = g * m + j
                        lp = {k: lps[b][int(v)] for k, v in r.table.items()} if tf else {}
                        pick = max(lps[b], key=lambda v: lps[b][v]) if tf else None
                        row.append(Result(text=gens[b][0], value=gens[b][1], logp=lp, pick=pick))
                    results.append(row)
        return results


def pattern_table(unit: Unit, d: int) -> dict[str, int]:
    """Rival answers for donor d: the four patterns plus extra rivals (prefixed ``x:``)."""
    table = {k: int(unit.predictions[k][d]) for k in RIVALS}
    table.update({f"x:{k}": int(v[d]) for k, v in unit.extra_rivals.items()})
    return table


def control_table(unit: Unit, condition: str, d: int) -> dict[str, int]:
    return {k: int(v[d]) for k, v in unit.control_predictions[condition].items()}


def _unit_meta(u: Unit) -> dict[str, Any]:
    return dict(unit_id=u.unit_id, triad_id=u.triad_id, family_id=u.family_id, operator=u.operator,
                value_form=u.value_form, template_id=u.template_id)


def _rows(u: Unit, iv_meta: dict, condition: str, results: list[list[Result]], donors: Sequence[str],
          seeds: Sequence[int], position: str) -> list[dict[str, Any]]:
    out = []
    for g, res in enumerate(results):
        for i, r in enumerate(res):
            out.append(dict(**_unit_meta(u), **iv_meta, condition=condition, seed=int(seeds[g]), donor=donors[i],
                            donor_idx=i, position_used=position, gen_text=r.text, gen_value=r.value,
                            tf_logp=json.dumps(r.logp, sort_keys=True), tf_value=r.pick))
    return out


CLEAN_META = dict(intervention="clean", kind="none", layer=-1, position="none", rank=-1)


def clean_rows(engine: Engine, prep: Prepared) -> list[dict[str, Any]]:
    """Unpatched recipient: free generation and teacher-forced scores against each donor's rival table."""
    u, rec = prep.unit, prep.ids["recipient"]
    reqs = [Request(None, pattern_table(u, i)) for i in range(3)]
    res = engine.run(rec, len(rec) - 1, reqs, lambda v, g0, ng: nullcontext())
    return _rows(u, CLEAN_META, "clean", res, DONORS, [-1], "none")


def run_conditions(
    engine: Engine, prep: Prepared, iv: Intervention, conditions: Sequence[str] = CONDITIONS,
    n_seeds: int = hooks.N_CONTROL_SEEDS, seed: int = 0, non_candidate_lines: Sequence[str] = ("note_1", "snap"),
    gen: bool = True,
) -> list[dict[str, Any]]:
    """Targeted patch and every control at one intervention; long rows, one per (condition, seed, donor)."""
    L, u, meta = engine.loaded, prep.unit, iv.meta()
    if not prep.has(REQUIRED_ROLES, iv.position):
        return []
    rec = prep.ids["recipient"]
    p = prep.pos["recipient"][iv.position]
    tables = [pattern_table(u, i) for i in range(3)]
    donor_vecs = [prep.vec(d, iv.site, iv.layer, iv.position) for d in DONORS]
    own = prep.vec("recipient", iv.site, iv.layer, iv.position)
    rows: list[dict[str, Any]] = []

    def patch_with(this: Intervention) -> MakeCM:
        return lambda v, g0, ng: this.patch(L, [0], v)

    def go(cond, ids, pos, reqs, make_cm, groups=1, donors=DONORS, seeds=(-1,), position=iv.position):
        res = engine.run(ids, pos, reqs, make_cm, groups=groups, gen=gen)
        rows.extend(_rows(u, meta, cond, res, donors, seeds, position))

    if "targeted" in conditions:
        go("targeted", rec, p, [Request(v, t) for v, t in zip(donor_vecs, tables)], patch_with(iv))
    if "self_swap" in conditions:
        go("self_swap", rec, p, [Request(own, t) for t in tables], patch_with(iv))
    if "sham" in conditions:
        go("sham", rec, p, [Request(None, t) for t in tables], lambda v, g0, ng: iv.sham(L, [0]))
    if "random" in conditions:
        go("random", rec, p, [Request(v, t) for v, t in zip(donor_vecs, tables)],
           lambda v, g0, ng: iv.random(L, [0], v, ng, seed + g0), groups=n_seeds,
           seeds=[seed + g for g in range(n_seeds)])
    if "non_candidate" in conditions:
        nc = next((f"pos_{n}" for n in non_candidate_lines
                   if f"pos_{n}" != iv.position and prep.has(REQUIRED_ROLES, f"pos_{n}")), None)
        if nc is not None:
            ivn = iv.at(nc)
            vecs = [prep.vec(d, iv.site, iv.layer, nc) for d in DONORS]
            go("non_candidate", rec, prep.pos["recipient"][nc], [Request(v, t) for v, t in zip(vecs, tables)],
               patch_with(ivn), position=nc)
    for cond in ("unrelated", "snapshot"):
        if cond in conditions and cond in u.control_predictions and prep.has([cond], iv.position):
            reqs = [Request(donor_vecs[i], control_table(u, cond, i)) for i in range(3)]
            go(cond, prep.ids[cond], prep.pos[cond][iv.position], reqs, patch_with(iv))
    if "reverse" in conditions and "reverse" in u.control_predictions:
        role = "reverse" if "reverse" in u.programs else "D1"
        if prep.has([role], iv.position):
            go("reverse", prep.ids[role], prep.pos[role][iv.position],
               [Request(own, control_table(u, "reverse", 0))], patch_with(iv), donors=("R",))
    return rows


def sweep_unit(
    engine: Engine, prep: Prepared, layers: Sequence[int], positions: Sequence[str] = POSITIONS,
    kinds: Sequence[str] = KINDS,
) -> list[dict[str, Any]]:
    """S7.3 sweep: D1 to D3 patched into R at every site, teacher-forced rival scores only."""
    u, rec = prep.unit, prep.ids["recipient"]
    tables = [pattern_table(u, i) for i in range(3)]
    rows: list[dict[str, Any]] = []
    for position in positions:
        if not prep.has(REQUIRED_ROLES, position):
            continue
        p = prep.pos["recipient"][position]
        for layer in layers:
            for kind in kinds:
                iv = Intervention(kind, layer, position)
                reqs = [Request(prep.vec(d, iv.site, layer, position), tables[i]) for i, d in enumerate(DONORS)]
                res = engine.run(rec, p, reqs, lambda v, g0, ng: iv.patch(engine.loaded, [0], v), gen=False)[0]
                for i, r in enumerate(res):
                    rows.append(dict(**_unit_meta(u), **iv.meta(), donor=DONORS[i], donor_idx=i,
                                     **{f"lp_{k}": r.logp[k] for k in RIVALS}, tf_value=r.pick))
    return rows


# ---------------------------------------------------------------------------------------------------------------
# Labels, win shares and the site rule
# ---------------------------------------------------------------------------------------------------------------


def _answers(values: Iterable[Any]) -> list[int | None]:
    return [None if v is None or (isinstance(v, float) and math.isnan(v)) else int(v) for v in values]


def sweep_labels(sweep: pd.DataFrame, units: dict[str, Unit]) -> pd.DataFrame:
    """Teacher-forced triad label and mean pattern-versus-none margin per (unit, site)."""
    out = []
    keys = ["unit_id", "layer", "position", "kind"]
    for key, g in sweep.sort_values("donor_idx").groupby(keys, sort=False):
        u = units[key[0]]
        row = dict(zip(keys, key), family_id=u.family_id, value_form=u.value_form,
                   tf_label=triad_rule.label_triad(_answers(g["tf_value"]), u.predictions))
        for k in PATTERNS:
            row[f"margin_{k}"] = float((g[f"lp_{k}"] - g["lp_none"]).mean())
        out.append(row)
    return pd.DataFrame(out)


def label_table(rows: pd.DataFrame, units: dict[str, Unit]) -> pd.DataFrame:
    """One row per (unit, intervention, condition, seed): free-generation and teacher-forced labels.

    Targeted, clean and null-control triads get triad_rule labels against the unit's predictions plus mean margins
    of each pattern versus none. Prediction controls get, per key, whether all answers equal that key's prediction."""
    out = []
    keys = ["unit_id", "intervention", "condition", "seed"]
    for key, g in rows.sort_values("donor_idx").groupby(keys, sort=False):
        u = units[key[0]]
        first = g.iloc[0]
        row = dict(zip(keys, key), family_id=u.family_id, value_form=u.value_form, operator=u.operator,
                   kind=first["kind"], layer=int(first["layer"]), position=first["position"],
                   rank=int(first["rank"]))
        gen, tf = _answers(g["gen_value"]), _answers(g["tf_value"])
        if key[2] in PREDICTION_CONTROLS:
            table = u.control_predictions[key[2]]
            row["gen_matches"] = json.dumps({k: gen == list(v) for k, v in table.items()}, sort_keys=True)
            row["tf_matches"] = json.dumps({k: tf == list(v) for k, v in table.items()}, sort_keys=True)
        else:
            row["gen_label"] = triad_rule.label_triad(gen, u.predictions)
            row["tf_label"] = triad_rule.label_triad(tf, u.predictions)
            lps = [json.loads(s) for s in g["tf_logp"]]
            for k in PATTERNS:
                row[f"margin_{k}"] = float(np.mean([lp[k] - lp["none"] for lp in lps]))
        out.append(row)
    return pd.DataFrame(out)


def family_mean(values: Any, families: Any) -> float:
    """Mean of per-family means (prereg/triad_rule.md step 3)."""
    v = np.asarray(values, dtype=float)
    f = np.asarray(families)
    if len(v) == 0:
        return float("nan")
    return float(np.mean([v[f == x].mean() for x in np.unique(f)]))


def site_scores(labels: pd.DataFrame) -> pd.DataFrame:
    """Family-mean teacher-forced win share of each pattern per sweep site."""
    out = []
    for (layer, position, kind), g in labels.groupby(["layer", "position", "kind"], sort=False):
        row = dict(layer=int(layer), position=position, kind=kind, n_units=len(g),
                   n_families=int(g["family_id"].nunique()))
        for k in PATTERNS:
            row[f"share_{k}"] = family_mean(g["tf_label"] == k, g["family_id"])
            row[f"margin_{k}"] = float(g[f"margin_{k}"].mean())
        shares = {k: row[f"share_{k}"] for k in PATTERNS}
        row["best_pattern"] = max(PATTERNS, key=lambda k: (shares[k], -PATTERNS.index(k)))
        row["best_share"] = shares[row["best_pattern"]]
        out.append(row)
    return pd.DataFrame(out)


def top_sites(scores: pd.DataFrame, k: int) -> list[dict[str, Any]]:
    """The k best sites by best-pattern win share; ties go to the earlier layer, then position and kind order."""
    s = scores.assign(_p=scores["position"].map(lambda x: POSITIONS.index(x) if x in POSITIONS else 99),
                      _k=scores["kind"].map(lambda x: KINDS.index(x)))
    s = s.sort_values(["best_share", "layer", "_p", "_k"], ascending=[False, True, True, True], kind="stable")
    return [dict(layer=int(r.layer), position=str(r.position), kind=str(r.kind), pattern=str(r.best_pattern),
                 share=float(r.best_share)) for r in s.head(k).itertuples()]


def _control_indicator(g: pd.DataFrame, condition: str, pattern: str, index: pd.Index) -> pd.Series | None:
    """Per-unit control indicator for ``pattern``: median over seeds of label == pattern (the random median)."""
    c = g[g["condition"] == condition]
    if c.empty:
        return None
    return (c["gen_label"] == pattern).astype(float).groupby(c["unit_id"]).median().reindex(index)


def evaluate(
    labels: pd.DataFrame, n_boot: int = 10000, alpha: float = 0.05, min_families: int = 5,
    min_margin: float = 0.0, seed: int = 0,
) -> pd.DataFrame:
    """Per (intervention, pattern): win share, each null control's share and the advantage over the strongest one.

    Win share is the family mean of 1[free-generation label == pattern] over all scored units. Each null control
    (self_swap, sham, random, non_candidate) contributes a per-unit indicator; for random it is the median over
    seeds. The strongest control is the one with the highest family-mean share for that pattern. The advantage is
    the family bootstrap (family-weighted, expanded percentile) of the per-unit difference on units where the
    control ran. ``eligible`` means the bootstrap interval exists and its lower bound exceeds ``min_margin``."""
    out = []
    pat = labels[~labels["condition"].isin(PREDICTION_CONTROLS) & (labels["intervention"] != "clean")]
    for iv_id, g in pat.groupby("intervention", sort=False):
        tgt = g[g["condition"] == "targeted"].set_index("unit_id")
        if tgt.empty:
            continue
        fam = tgt["family_id"]
        first = tgt.iloc[0]
        for k in PATTERNS:
            ind = (tgt["gen_label"] == k).astype(float)
            row: dict[str, Any] = dict(intervention=iv_id, kind=first["kind"], layer=int(first["layer"]),
                                       position=first["position"], rank=int(first["rank"]), pattern=k,
                                       share=family_mean(ind, fam),
                                       tf_share=family_mean(tgt["tf_label"] == k, fam),
                                       margin_mean=float(tgt[f"margin_{k}"].mean()),
                                       unmatched_share=family_mean(tgt["gen_label"] == triad_rule.UNMATCHED, fam),
                                       n_units=len(tgt), n_families=int(fam.nunique()))
            best: tuple[float, int, str] | None = None
            for j, c in enumerate(NULL_CONTROLS):
                ci = _control_indicator(g, c, k, tgt.index)
                if ci is None:
                    continue
                ok = ci.notna()
                row[f"share_{c}"] = family_mean(ci[ok], fam[ok])
                boot = family_bootstrap((ind[ok] - ci[ok]).to_numpy(), fam[ok].astype(str).to_numpy(), n_boot=n_boot,
                                        seed=seed, alpha=alpha, weighting="family", min_families=min_families)
                row.update({f"diff_{c}": boot["estimate"], f"lo_{c}": boot["lo"], f"hi_{c}": boot["hi"]})
                if best is None or (row[f"share_{c}"], -j) > (best[0], -best[1]):
                    best = (row[f"share_{c}"], j, c)
            if best is not None:
                c = best[2]
                lo = row[f"lo_{c}"]
                row.update(strongest_control=c, control_share=row[f"share_{c}"], advantage=row[f"diff_{c}"],
                           lo=lo, hi=row[f"hi_{c}"], eligible=bool(lo is not None and lo > min_margin))
            else:
                row.update(strongest_control=None, control_share=None, advantage=None, lo=None, hi=None,
                           eligible=False)
            out.append(row)
    return pd.DataFrame(out)


def prediction_control_shares(labels: pd.DataFrame) -> pd.DataFrame:
    """Family-mean share of units whose answers equal each prediction-control key, per intervention."""
    out = []
    pc = labels[labels["condition"].isin(PREDICTION_CONTROLS)]
    for (iv_id, cond), g in pc.groupby(["intervention", "condition"], sort=False):
        gen = [json.loads(s) for s in g["gen_matches"]]
        tf = [json.loads(s) for s in g["tf_matches"]]
        for key in gen[0]:
            out.append(dict(intervention=iv_id, condition=cond, key=key, n_units=len(g),
                            gen_share=family_mean([m[key] for m in gen], g["family_id"]),
                            tf_share=family_mean([m[key] for m in tf], g["family_id"])))
    return pd.DataFrame(out)


def choose_site(evals: pd.DataFrame, tie_order: Sequence[str], n_secondary: int = 2) -> dict[str, Any]:
    """S7.5: highest eligible win share; ties to the earlier layer, then ``tie_order``; then position order."""
    if evals.empty or not evals["eligible"].any():
        return dict(outcome="none_beats_control", primary=None, secondary=[])
    e = evals[evals["eligible"]].copy()
    e["_tie"] = [tie_order.index(f) if f in tie_order else len(tie_order)
                 for f in (f"das{r}" if k == "das" else k for k, r in zip(e["kind"], e["rank"]))]
    e["_p"] = e["position"].map(lambda x: POSITIONS.index(x) if x in POSITIONS else 99)
    e = e.sort_values(["share", "layer", "_tie", "_p"], ascending=[False, True, True, True], kind="stable")
    picks: list[dict[str, Any]] = []
    for r in e.to_dict("records"):
        if any(p["intervention"] == r["intervention"] for p in picks):
            continue
        picks.append({k: _plain(v) for k, v in r.items() if not k.startswith("_")})
        if len(picks) == 1 + n_secondary:
            break
    return dict(outcome="site", primary=picks[0], secondary=[{**p, "exploratory": True} for p in picks[1:]])


def _plain(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _json_default(v: Any) -> Any:
    out = _plain(v)
    if out is v:
        return str(v)
    return out


# ---------------------------------------------------------------------------------------------------------------
# DAS (S7.4)
# ---------------------------------------------------------------------------------------------------------------


def das_examples(tok, units: Sequence[Unit], position: str) -> list:
    """Training-operator examples: base R, source each donor, target the donor's value-transfer answer."""
    from rc.run.das import DASExample

    out = []
    for u in units:
        if u.operator not in TRAIN_OPERATORS:
            continue
        rec_ids, rec_pos = program_positions(tok, u.programs["recipient"])
        if position not in rec_pos:
            continue
        for i, d in enumerate(DONORS):
            d_ids, d_pos = program_positions(tok, u.programs[d])
            if position in d_pos:
                out.append(DASExample(base_ids=rec_ids, source_ids=d_ids, base_positions=[rec_pos[position]],
                                      source_positions=[d_pos[position]], target=int(u.predictions["value"][i])))
    return out


def das_epochs(cfg: dict[str, Any], n_examples: int) -> int:
    if cfg.get("epochs"):
        return int(cfg["epochs"])
    return max(1, math.ceil(int(cfg["steps"]) * int(cfg["batch_size"]) / max(1, n_examples)))


def train_das(loaded, train_units: Sequence[Unit], layer: int, position: str, rank: int, cfg: dict[str, Any],
              seed: int = 0):
    from rc.run import das

    examples = das_examples(loaded.tok, train_units, position)
    if not examples:
        raise ValueError(f"no training-operator DAS examples at {position}")
    return das.fit(loaded, layer, examples, rank=rank, epochs=das_epochs(cfg, len(examples)), lr=float(cfg["lr"]),
                   batch_size=int(cfg["batch_size"]), seed=seed)


# ---------------------------------------------------------------------------------------------------------------
# Cost estimate (dry run)
# ---------------------------------------------------------------------------------------------------------------


@dataclass
class Tally:
    """Forward passes and token-rows of one stage under the Engine's pass structure."""

    passes: int = 0
    tokens: int = 0
    train_tokens: int = 0

    def run(self, rows: int, suffix: int, conts_per_row: int, answer_tokens: int, gen_steps: int,
            max_rows: int, tf: bool = True, gen: bool = True) -> None:
        chunks = math.ceil(rows / max_rows)
        self.passes += chunks
        self.tokens += rows * suffix
        if tf and answer_tokens > 1:
            n = rows * conts_per_row
            self.passes += math.ceil(n / max_rows)
            self.tokens += n * (answer_tokens - 1)
        if gen and gen_steps > 1:
            self.passes += chunks * (gen_steps - 1)
            self.tokens += rows * (gen_steps - 1)

    def seconds(self, cost: dict[str, Any]) -> float:
        tokens = self.tokens + self.train_tokens * float(cost["train_slowdown"])
        return self.passes * float(cost["pass_overhead_s"]) + tokens / float(cost["tokens_per_second"])


def token_stats(tok, units: Sequence[Unit], positions: Sequence[str] = POSITIONS) -> dict[str, Any]:
    """Mean prompt length, suffix length per position (tokens from the position to the end) and answer length."""
    lengths: list[int] = []
    answers: list[int] = []
    suffix: dict[str, list[int]] = {p: [] for p in positions}
    for u in units:
        ids, pos = program_positions(tok, u.programs["recipient"])
        lengths.append(len(ids))
        for p in positions:
            if p in pos:
                suffix[p].append(len(ids) - pos[p])
        answers.extend(len(v) for v in rival_ids(tok, {str(x): x for x in set(u.predictions["value"])}).values())
    return dict(prompt_tokens=float(np.mean(lengths)), suffix={p: float(np.mean(v)) for p, v in suffix.items() if v},
                answer_tokens=float(np.mean(answers)), n_units=len(units))


def estimate(cfg: dict[str, Any], n_layers: int, stats: dict[str, Any] | None = None,
             n_units: int | None = None, n_test_units: int | None = None,
             n_train_units: int | None = None) -> dict[str, Any]:
    """Passes, token-rows, hours and rupees for sweep, localize (controls and DAS) and test.

    Prompt and suffix lengths come from ``stats`` (token_stats on real units) when given, else from cfg.cost.
    Hours use cost.pass_overhead_s per pass plus token-rows / cost.tokens_per_second (training tokens weighted by
    cost.train_slowdown); both defaults are assumptions to be replaced by the S6.1 timings."""
    c = cfg["cost"]
    T = int(round(stats["prompt_tokens"])) if stats else int(c["prompt_tokens"])
    suffix = {"pos_pre_answer": 1}
    for p, frac in c["suffix_fraction"].items():
        suffix[p] = max(1, int(round(T * float(frac))))
    if stats:
        suffix.update({p: max(1, int(round(s))) for p, s in stats["suffix"].items()})
    A = int(round(stats["answer_tokens"])) if stats else int(c["answer_tokens"])
    G = int(c["gen_steps"])
    U = int(n_units if n_units is not None else c["n_units"])
    UT = int(n_test_units if n_test_units is not None else c["n_test_units"])
    UTR = int(n_train_units if n_train_units is not None else c["n_train_units"])
    positions, kinds, mr = cfg["positions"], cfg["kinds"], int(cfg["max_rows"])
    roles = 7
    rivals = len(RIVALS)
    S = int(cfg["random_seeds"])

    def prep(t: Tally, units: int) -> None:
        t.passes += units * (roles + len(positions) + 1)
        t.tokens += units * roles * T + units * (len(positions) + 1) * T

    def conditions(t: Tally, units: int, positions_used: Sequence[str]) -> None:
        for p in positions_used:
            s = suffix.get(p, T // 4)
            for rows, conts in ((3, rivals), (3, rivals), (3, rivals), (3 * S, rivals), (3, rivals),
                                (3, rivals), (3, 2), (1, rivals)):
                for _ in range(units):
                    t.run(rows, s, conts, A, G, mr)

    sweep = Tally()
    prep(sweep, U)
    for p in positions:
        for _ in range(U * n_layers * len(kinds)):
            sweep.run(3, suffix.get(p, T // 4), rivals, A, G, mr, gen=False)

    loc = Tally()
    prep(loc, U)
    for _ in range(U):
        loc.run(3, 1, rivals, A, G, mr)
    k = int(cfg["top_k"])
    share = {p: 1 / len(positions) for p in positions}
    for p in positions:
        conditions(loc, round(U * k * share[p]), [p])
    d = cfg["das"]
    n_das = int(d["top_sites"]) * len(d["ranks"])
    n_ex = UTR * 3
    epochs = das_epochs(d, n_ex)
    das_t = Tally()
    das_t.passes += n_das * (n_ex + epochs * n_ex)
    das_t.train_tokens += n_das * epochs * n_ex * (T + A)
    das_t.tokens += n_das * n_ex * T
    for p in positions:
        conditions(das_t, round(U * n_das * share[p]), [p])

    test = Tally()
    prep(test, UT)
    for _ in range(UT):
        test.run(3, 1, rivals, A, G, mr)
    conditions(test, UT, ["pos_update"])

    rate = float(c["rupees_per_gpu_hour"])
    gst = 1 + float(c["gst"])
    inst = int(c["instances"])
    setup = float(c["setup_hours_per_instance"])
    stages = {}
    for name, t, n_inst in (("sweep", sweep, inst), ("localize_controls", loc, 1), ("das", das_t, 1),
                            ("test", test, 1)):
        hours = t.seconds(c) / 3600
        stages[name] = dict(passes=t.passes, token_rows=t.tokens + t.train_tokens, gpu_hours=round(hours, 3),
                            wall_hours=round(hours / n_inst, 3), instances=n_inst,
                            rupees_before_gst=round(hours * rate, 1))
    gpu_hours = sum(s["gpu_hours"] for s in stages.values())
    setup_hours = setup * (inst + 2)
    total = (gpu_hours + setup_hours) * rate
    return dict(
        assumptions=dict(prompt_tokens=T, suffix_tokens=suffix, answer_tokens=A, gen_steps=G, n_layers=n_layers,
                         n_units=U, n_test_units=UT, n_train_units=UTR, das_epochs=epochs,
                         from_units=bool(stats), **{k: c[k] for k in ("pass_overhead_s", "tokens_per_second",
                                                                       "train_slowdown", "rupees_per_gpu_hour")}),
        stages=stages, setup_hours=setup_hours, gpu_hours=round(gpu_hours, 2),
        rupees_before_gst=round(total, 0), rupees_with_gst=round(total * gst, 0),
    )


def measure_speed(loaded, ids: Sequence[int], rows: int = 8, repeats: int = 3) -> dict[str, float]:
    """Seconds per tiny pass (overhead) and token-rows per second for full prompts, on the loaded model."""
    import torch

    def timed(x) -> float:
        best = float("inf")
        for _ in range(repeats):
            if str(loaded.device).startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                loaded.model(input_ids=x.to(loaded.device), logits_to_keep=1)
            if str(loaded.device).startswith("cuda"):
                torch.cuda.synchronize()
            best = min(best, time.perf_counter() - t0)
        return best

    small = timed(torch.tensor([list(ids[:1])]))
    big = timed(torch.tensor([list(ids)] * rows))
    return dict(pass_overhead_s=small, tokens_per_second=rows * len(ids) / max(big - small, 1e-6))


# ---------------------------------------------------------------------------------------------------------------
# Stage drivers
# ---------------------------------------------------------------------------------------------------------------


def merge_config(cfg: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(DEFAULTS)
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    return out


def load_model(cfg: dict[str, Any]):
    from rc.run import model

    overrides: dict[str, Any] = {}
    if cfg.get("device"):
        overrides["device"] = "cuda" if cfg["device"] == "gpu" else cfg["device"]
    return model.load(model.load_cfg(cfg["model"], **overrides), local_files_only=bool(cfg.get("local_files_only")))


def parse_shard(shard: str) -> tuple[int, int]:
    i, n = (int(x) for x in shard.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"bad shard {shard!r}")
    return i, n


def _start(out: Path, cfg: dict[str, Any]) -> Path:
    """Manifest for this attempt; a resumed run writes resume_<k>/manifest.json next to the first one."""
    if not (out / MANIFEST_NAME).exists():
        return write_manifest(out, cfg)
    k = 1
    while (out / f"resume_{k}" / MANIFEST_NAME).exists():
        k += 1
    return write_manifest(out / f"resume_{k}", cfg)


def _finish(manifest: Path, cfg: dict[str, Any], t0: float) -> None:
    gpu = str(cfg.get("device", "cpu")) in ("gpu", "cuda")
    finish_manifest(manifest, gpu_seconds=time.time() - t0 if gpu else 0.0,
                    rupees_per_gpu_hour=float(cfg["cost"]["rupees_per_gpu_hour"]))


def write_sums(out: Path) -> Path:
    """SHA256SUMS over every file under ``out`` (sha256sum -c format)."""
    lines = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != SUMS_NAME:
            lines.append(f"{sha256_file(p)}  {p.relative_to(out).as_posix()}")
    path = out / SUMS_NAME
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _concat(paths: Iterable[Path]) -> pd.DataFrame:
    frames = [pd.read_parquet(p) for p in paths]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run_sweep(loaded, cfg: dict[str, Any], units: Sequence[Unit], out: Path, shard: tuple[int, int] = (0, 1),
              log: Callable[[str], None] = print) -> list[Path]:
    """S7.3 sweep for this shard's layers; one parquet per unit, finished units are skipped on resume."""
    i, n = shard
    layers = [L for L in range(loaded.n_layers) if L % n == i]
    engine = Engine(loaded, int(cfg["max_new_tokens"]), int(cfg["max_rows"]))
    d = out / "sweep"
    d.mkdir(parents=True, exist_ok=True)
    written = []
    t0 = time.time()
    for k, u in enumerate(units):
        path = d / f"{u.unit_id}.s{i}of{n}.parquet"
        if not path.exists():
            prep = prepare(loaded, u, layers)
            pd.DataFrame(sweep_unit(engine, prep, layers, cfg["positions"], cfg["kinds"])).to_parquet(path)
            engine.reset()
        written.append(path)
        rate = (k + 1) / max(time.time() - t0, 1e-9) * 60
        log(f"sweep {k + 1}/{len(units)} units, {rate:.1f}/min, eta {(len(units) - k - 1) / max(rate, 1e-9):.1f} min")
    return written


def _thresholds() -> dict[str, Any]:
    path = ROOT / "prereg" / "thresholds.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    stats = (data or {}).get("stats") or {}
    rule = (data or {}).get("triad_rule") or {}
    return dict(n_boot=int(stats.get("n_boot", 10000)), alpha=float(stats.get("alpha", 0.05)),
                min_families=int(stats.get("min_families", 5)), min_margin=float(rule.get("min_margin") or 0.0))


def run_localize(
    loaded, cfg: dict[str, Any], units: Sequence[Unit], train_units: Sequence[Unit], sweep_dirs: Sequence[Path],
    out: Path, log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """S7.3 (top sites with every control), S7.4 (DAS) and S7.5 (site rule) on dev units."""
    import torch

    by_id = {u.unit_id: u for u in units}
    sweep = _concat(p for d in sweep_dirs for p in sorted((Path(d) / "sweep").glob("*.parquet")))
    sweep = sweep[sweep["unit_id"].isin(by_id)]
    if sweep.empty:
        raise ValueError("no sweep rows for these units")
    scores = site_scores(sweep_labels(sweep, by_id))
    out.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(out / "site_scores.parquet")
    top = top_sites(scores, int(cfg["top_k"]))
    ivs = [Intervention(s["kind"], s["layer"], s["position"]) for s in top]
    das_cfg = cfg["das"]
    das_dir = out / "das"
    das_dir.mkdir(exist_ok=True)
    pairs = list(dict.fromkeys((s["layer"], s["position"]) for s in top))[: int(das_cfg["top_sites"])]
    das_log: list[dict[str, Any]] = []
    for layer, position in pairs:
        for rank in das_cfg["ranks"]:
            iv = Intervention("das", layer, position, int(rank))
            path = das_dir / f"{iv.id}.npy"
            if path.exists():
                R = np.load(path)
            else:
                log(f"DAS {iv.id}")
                res = train_das(loaded, train_units, layer, position, int(rank), das_cfg, int(cfg["seed"]))
                R = res.R.numpy()
                np.save(path, R)
                das_log.append(dict(intervention=iv.id, losses=res.losses))
            ivs.append(replace(iv, R=torch.from_numpy(np.asarray(R, dtype=np.float32))))
    plan = dict(top_sites=top, interventions=[iv.id for iv in ivs])
    plan_path = out / "plan.yaml"
    if plan_path.exists() and yaml.safe_load(plan_path.read_text(encoding="utf-8")) != plan:
        raise RuntimeError(f"{plan_path} differs from this run's plan; use a new --out")
    plan_path.write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
    if das_log:
        with open(das_dir / "losses.jsonl", "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in das_log)

    rows_dir = out / "rows"
    rows_dir.mkdir(exist_ok=True)
    engine = Engine(loaded, int(cfg["max_new_tokens"]), int(cfg["max_rows"]))
    layers = sorted({iv.layer for iv in ivs})
    t0 = time.time()
    for k, u in enumerate(units):
        path = rows_dir / f"{u.unit_id}.parquet"
        if not path.exists():
            prep = prepare(loaded, u, layers)
            rows = clean_rows(engine, prep)
            for iv in ivs:
                rows += run_conditions(engine, prep, iv, cfg["conditions"], int(cfg["random_seeds"]),
                                       int(cfg["seed"]), cfg["non_candidate_lines"])
            pd.DataFrame(rows).to_parquet(path)
            engine.reset()
        rate = (k + 1) / max(time.time() - t0, 1e-9) * 60
        log(f"localize {k + 1}/{len(units)} units, {rate:.1f}/min")
    return summarize_localize(out, cfg, by_id, loaded.cfg)


def summarize_localize(out: Path, cfg: dict[str, Any], by_id: dict[str, Unit], model_cfg: Any) -> dict[str, Any]:
    """Labels, evaluations and the S7.5 proposal from a localize directory (offline, deterministic)."""
    rows = _concat(sorted((out / "rows").glob("*.parquet")))
    labels = label_table(rows, by_id)
    labels.to_parquet(out / "labels.parquet")
    th = _thresholds()
    evals = evaluate(labels, th["n_boot"], th["alpha"], th["min_families"], th["min_margin"], int(cfg["seed"]))
    evals.to_parquet(out / "evaluations.parquet")
    prediction_control_shares(labels).to_parquet(out / "prediction_controls.parquet")
    choice = choose_site(evals, cfg["tie_order"], int(cfg["n_secondary"]))
    sites = sites_document(choice, out, cfg, model_cfg)
    (out / SITES_NAME).write_text(yaml.safe_dump(sites, sort_keys=False), encoding="utf-8")
    return sites


def sites_document(choice: dict[str, Any], run_dir: Path, cfg: dict[str, Any], model_cfg: Any) -> dict[str, Any]:
    def site(rec: dict[str, Any]) -> dict[str, Any]:
        s = {k: rec.get(k) for k in ("intervention", "kind", "layer", "position", "rank", "pattern", "share",
                                     "tf_share", "margin_mean", "strongest_control", "control_share", "advantage",
                                     "lo", "hi", "n_units", "n_families")}
        if s["rank"] is not None and s["rank"] < 0:
            s["rank"] = None
        s["das_basis"] = None
        if rec.get("kind") == "das":
            p = run_dir / "das" / f"{rec['intervention']}.npy"
            s["das_basis"] = dict(file=p.as_posix(), sha256=sha256_file(p))
        if rec.get("exploratory"):
            s["exploratory"] = True
        return s

    manifest = run_dir / MANIFEST_NAME
    return dict(
        status="proposed", rule=SITE_RULE, tie_order=list(cfg["tie_order"]), outcome=choice["outcome"],
        model=dict(name=getattr(model_cfg, "name", None), hf_id=getattr(model_cfg, "hf_id", None),
                   revision=getattr(model_cfg, "revision", None)),
        dev_run=dict(dir=run_dir.as_posix(), manifest_sha256=sha256_file(manifest) if manifest.exists() else None),
        controls=list(NULL_CONTROLS), random_seeds=int(cfg["random_seeds"]),
        non_candidate_lines=list(cfg["non_candidate_lines"]),
        primary=site(choice["primary"]) if choice["primary"] else None,
        secondary=[site(s) for s in choice["secondary"]],
    )


def frozen_by(rel: str) -> list[str]:
    from rc.analysis.sealed import read_ledger

    return [e["name"] for e in read_ledger() if e.get("event") == "freeze" and rel in (e.get("files") or {})]


def write_prereg_sites(run_dir: Path, root: Path = ROOT) -> Path:
    """Copy <run>/sites.yaml into prereg/, moving any DAS basis to prereg/das/. Refuses once sites.yaml is frozen."""
    names = frozen_by(PREREG_SITES.as_posix())
    if names:
        raise RuntimeError(f"{PREREG_SITES} is frozen by {names}; changes need a ledger amendment")
    sites = yaml.safe_load((run_dir / SITES_NAME).read_text(encoding="utf-8"))
    for s in [sites.get("primary"), *sites.get("secondary", [])]:
        if s and s.get("das_basis"):
            src = Path(s["das_basis"]["file"])
            dst = root / PREREG_DAS / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            if sha256_file(dst) != s["das_basis"]["sha256"]:
                raise RuntimeError(f"sha256 changed while copying {src}")
            s["das_basis"]["file"] = (PREREG_DAS / src.name).as_posix()
    path = root / PREREG_SITES
    path.write_text(yaml.safe_dump(sites, sort_keys=False), encoding="utf-8")
    return path


def frozen_intervention(sites: dict[str, Any], root: Path = ROOT) -> Intervention:
    p = sites.get("primary")
    if not p:
        raise RuntimeError("prereg/sites.yaml has no primary site")
    R = None
    if p["kind"] == "das":
        import torch

        f = root / p["das_basis"]["file"]
        if sha256_file(f) != p["das_basis"]["sha256"]:
            raise RuntimeError(f"{f} does not match the sha256 in sites.yaml")
        R = torch.from_numpy(np.load(f).astype(np.float32))
    return Intervention(p["kind"], int(p["layer"]), p["position"], p.get("rank"), R)


def run_test(loaded, cfg: dict[str, Any], units: Sequence[Unit], iv: Intervention, out: Path,
             log: Callable[[str], None] = print) -> dict[str, Any]:
    """S7.7 at the frozen site: targeted patch, every control, both directions, generation and margins."""
    by_id = {u.unit_id: u for u in units}
    engine = Engine(loaded, int(cfg["max_new_tokens"]), int(cfg["max_rows"]))
    rows_dir = out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    for k, u in enumerate(units):
        path = rows_dir / f"{u.unit_id}.parquet"
        if not path.exists():
            prep = prepare(loaded, u, [iv.layer], [iv.site])
            rows = clean_rows(engine, prep) + run_conditions(
                engine, prep, iv, cfg["conditions"], int(cfg["random_seeds"]), int(cfg["seed"]),
                cfg["non_candidate_lines"])
            pd.DataFrame(rows).to_parquet(path)
            engine.reset()
        log(f"test {k + 1}/{len(units)} units")
    return summarize_test(out, cfg, by_id)


def summarize_test(out: Path, cfg: dict[str, Any], by_id: dict[str, Unit]) -> dict[str, Any]:
    """Tables for the G1 analysis (S7.8 applies the frozen verdict): shares, controls, splits, agreement."""
    rows = _concat(sorted((out / "rows").glob("*.parquet")))
    labels = label_table(rows, by_id)
    labels.to_parquet(out / "labels.parquet")
    th = _thresholds()
    seed = int(cfg["seed"])
    evals = evaluate(labels, th["n_boot"], th["alpha"], th["min_families"], th["min_margin"], seed)
    evals.to_parquet(out / "evaluations.parquet")
    pcs = prediction_control_shares(labels)
    pcs.to_parquet(out / "prediction_controls.parquet")
    tgt = labels[labels["condition"] == "targeted"]
    summary: dict[str, Any] = dict(
        status="exploratory", n_units=len(tgt), n_families=int(tgt["family_id"].nunique()),
        win_shares=triad_rule.win_shares(tgt["gen_label"].tolist(), tgt["family_id"].tolist()),
        teacher_forced=triad_rule.teacher_forced_agreement(tgt["gen_label"].tolist(), tgt["tf_label"].tolist(),
                                                           tgt["family_id"].tolist()),
        evaluations=[{k: _plain(v) for k, v in r.items()} for r in evals.to_dict("records")],
        prediction_controls=[{k: _plain(v) for k, v in r.items()} for r in pcs.to_dict("records")],
        by_value_form={},
    )
    if not evals.empty:
        best = evals.sort_values("share", ascending=False, kind="stable").iloc[0]
        ind = (tgt["gen_label"] == best["pattern"]).astype(float)
        if tgt["family_id"].nunique() >= 2:
            summary["lofo"] = {k: v for k, v in lofo_range(ind.to_numpy(), tgt["family_id"].to_numpy(),
                                                           weighting="family").items() if k != "by_family"}
    for vf, g in labels.groupby("value_form"):
        e = evaluate(g, th["n_boot"], th["alpha"], th["min_families"], th["min_margin"], seed)
        summary["by_value_form"][str(vf)] = [{k: _plain(v) for k, v in r.items()} for r in e.to_dict("records")]
    try:
        thresholds = triad_rule.load_thresholds()
    except ValueError as e:
        summary["decide"] = f"not applied: {e}"
    else:
        summary["decide"] = triad_rule.decide(tgt["gen_label"].tolist(), tgt["family_id"].tolist(), thresholds,
                                              teacher_forced=tgt["tf_label"].tolist())
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------

app = typer.Typer(no_args_is_help=True, help="Experiment E2: interchange interventions on donor triads.")
ConfigOpt = Annotated[Path, typer.Option("--config", exists=True, dir_okay=False, help="Campaign YAML.")]
OutOpt = Annotated[Path, typer.Option("--out", file_okay=False, help="Output directory (manifest.json goes here).")]
DryOpt = Annotated[bool, typer.Option("--dry-run", help="Print the cost estimate and exit without loading a model.")]


def _load_cfg(path: Path) -> dict[str, Any]:
    return merge_config(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def _model_layers(cfg: dict[str, Any]) -> int:
    p = Path(cfg["model"])
    if not p.exists():
        p = ROOT / "configs" / "models" / f"{cfg['model']}.yaml"
    return int(yaml.safe_load(p.read_text(encoding="utf-8"))["n_layers"])


def _print_estimate(est: dict[str, Any], only: str | None = None) -> None:
    a = est["assumptions"]
    typer.echo(f"assumptions: {json.dumps(a)}")
    for name, s in est["stages"].items():
        if only and not name.startswith(only):
            continue
        typer.echo(f"  {name:18s} passes={s['passes']:>9,d} token_rows={s['token_rows']:>13,d} "
                   f"gpu_h={s['gpu_hours']:7.2f} wall_h={s['wall_hours']:6.2f} on {s['instances']} "
                   f"Rs={s['rupees_before_gst']:8.0f} (before GST)")
    if not only:
        typer.echo(f"  total gpu_h={est['gpu_hours']} + setup_h={est['setup_hours']} -> "
                   f"Rs {est['rupees_before_gst']:.0f} before GST, Rs {est['rupees_with_gst']:.0f} with GST")


def _dry_run(cfg: dict[str, Any], only: str) -> None:
    _print_estimate(estimate(cfg, _model_layers(cfg)), only)


@app.command("units")
def units_cmd(
    triads: Annotated[Path, typer.Option("--triads", exists=True, dir_okay=False, help="Candidate units (JSONL).")],
    out: OutOpt,
    split: Annotated[str, typer.Option(help="Split to draw from.")] = "dev",
    per_family: Annotated[int, typer.Option(help="Triads per family.")] = 3,
    pick: Annotated[int, typer.Option(help="Held-out operators per triad.")] = 2,
    seed: Annotated[int, typer.Option(help="Seed for the reproducible draw.")] = 0,
) -> None:
    """S7.2: select dev units (per_family triads x pick held-out operators that pass distinctness)."""
    cfg = dict(experiment="e2", stage="units", triads=str(triads), split=split, per_family=per_family, pick=pick,
               seed=seed)
    manifest = write_manifest(out, cfg)
    chosen, report = select_units(read_units(triads), split, per_family, pick, HELDOUT_OPERATORS, seed)
    path = write_units(chosen, out / UNITS_NAME)
    (out / "selection.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    typer.echo(f"wrote {path}: {report['n_units']} units over {report['n_families']} families; "
               f"short families {len(report['families_short'])}; rejections {report['rejections']}")
    finish_manifest(manifest)


@app.command("sweep")
def sweep_cmd(config: ConfigOpt, out: OutOpt,
              shard: Annotated[str, typer.Option(help="Layer shard i/n (layers with layer % n == i).")] = "0/1",
              dry_run: DryOpt = False) -> None:
    """S7.3 sweep: every layer x position x kind, teacher-forced margins only."""
    cfg = _load_cfg(config)
    if dry_run:
        return _dry_run(cfg, "sweep")
    t0 = time.time()
    manifest = _start(out, {**cfg, "stage": "sweep", "shard": shard})
    loaded = load_model(cfg)
    units = read_units(cfg["dev_units"])
    run_sweep(loaded, cfg, units, out, parse_shard(shard), log=typer.echo)
    _finish(manifest, cfg, t0)
    typer.echo(f"wrote {write_sums(out)}")


@app.command("localize")
def localize_cmd(
    config: ConfigOpt, out: OutOpt,
    sweep: Annotated[list[Path], typer.Option("--sweep", exists=True, file_okay=False, help="Sweep output dirs.")],
    dry_run: DryOpt = False,
) -> None:
    """S7.3 to S7.5: top sites and DAS with every control, then the pre-specified site rule (proposal)."""
    cfg = _load_cfg(config)
    if dry_run:
        return _dry_run(cfg, "")
    t0 = time.time()
    manifest = _start(out, {**cfg, "stage": "localize", "sweep": [str(s) for s in sweep]})
    loaded = load_model(cfg)
    sites = run_localize(loaded, cfg, read_units(cfg["dev_units"]), read_units(cfg["train_units"]), sweep, out,
                         log=typer.echo)
    _finish(manifest, cfg, t0)
    typer.echo(yaml.safe_dump({"outcome": sites["outcome"], "primary": sites["primary"]}, sort_keys=False))
    typer.echo(f"wrote {out / SITES_NAME} and {write_sums(out)}")


@app.command("write-sites")
def write_sites_cmd(run: Annotated[Path, typer.Option("--run", exists=True, file_okay=False,
                                                      help="Localize output dir.")]) -> None:
    """S7.5: copy the localize proposal into prereg/sites.yaml (refused once sites.yaml is frozen)."""
    typer.echo(f"wrote {write_prereg_sites(run)}")


@app.command("test")
def test_cmd(config: ConfigOpt, out: OutOpt,
             freeze: Annotated[str, typer.Option(help="Freeze name that covers prereg/sites.yaml (G1).")] = "G1",
             dry_run: DryOpt = False) -> None:
    """S7.7: the frozen site on the sealed test units, every control, both directions."""
    from rc.analysis.sealed import find_freeze, open_test

    cfg = _load_cfg(config)
    if dry_run:
        return _dry_run(cfg, "test")
    entry = find_freeze(freeze)
    if entry is None or PREREG_SITES.as_posix() not in (entry.get("files") or {}):
        raise typer.BadParameter(f"freeze {freeze!r} must exist and cover {PREREG_SITES}")
    sites = yaml.safe_load((ROOT / PREREG_SITES).read_text(encoding="utf-8"))
    iv = frozen_intervention(sites)
    t0 = time.time()
    manifest = _start(out, {**cfg, "stage": "test", "freeze": freeze, "site": iv.id})
    paths = [p for p in open_test(freeze, purpose="E2 test run (runbook S7.7)") if p.name == cfg["triads_file"]]
    if len(paths) != 1:
        raise typer.BadParameter(f"expected one {cfg['triads_file']} in the sealed split, found {len(paths)}")
    units = [u for u in read_units(paths[0]) if u.operator in HELDOUT_OPERATORS]
    loaded = load_model(cfg)
    summary = run_test(loaded, cfg, units, iv, out, log=typer.echo)
    _finish(manifest, cfg, t0)
    typer.echo(f"{summary['n_units']} units, {summary['n_families']} families; wrote {write_sums(out)}")


@app.command("estimate")
def estimate_cmd(
    config: ConfigOpt,
    out: Annotated[Path | None, typer.Option("--out", file_okay=False, help="Write estimate.json here.")] = None,
    from_units: Annotated[bool, typer.Option(help="Measure prompt and suffix lengths on cfg.dev_units.")] = False,
    measure: Annotated[bool, typer.Option(help="Load the model and time passes on this machine.")] = False,
) -> None:
    """Dry-run cost estimate for every stage (passes, token-rows, GPU hours, rupees)."""
    cfg = _load_cfg(config)
    stats, n_units, n_train = None, None, None
    n_layers = _model_layers(cfg)
    if from_units or measure:
        units = read_units(cfg["dev_units"])
        train = read_units(cfg["train_units"]) if cfg.get("train_units") else []
        n_units, n_train = len(units), len(train)
        if measure:
            loaded = load_model(cfg)
            tok, n_layers = loaded.tok, loaded.n_layers
            ids, _ = program_positions(tok, units[0].programs["recipient"])
            cfg["cost"].update(measure_speed(loaded, ids))
        else:
            from transformers import AutoTokenizer

            from rc.run.model import load_cfg

            mc = load_cfg(cfg["model"])
            tok = AutoTokenizer.from_pretrained(mc.hf_id, revision=mc.tokenizer_revision,
                                                local_files_only=bool(cfg.get("local_files_only")))
        stats = token_stats(tok, units, cfg["positions"])
    est = estimate(cfg, n_layers, stats, n_units=n_units, n_test_units=n_units, n_train_units=n_train)
    _print_estimate(est)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "estimate.json").write_text(json.dumps(est, indent=2) + "\n", encoding="utf-8")
