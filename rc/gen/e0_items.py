"""Single items for E0 (runbook S6.2): no triads and no donors.

Each item is one program from a dev family. The family id is ``FamilySpec.family_id`` / ``family_id_of`` (Step 2,
PI decision D1). The answer and every rival are integers the oracle prints after the same program edits as
``rc.gen.rivals`` (``none``, ``stale_note``, ``stale_plus_recipient_update``, ``wrong_key``, ``prior``). There is
no donor, so donor edits (``value``, ``instruction``, ``binding``, ``donor_copy``, ``stale_plus_donor_update``,
and the rest) are not built. Distinctness is the E0 scorability rule: a ``stale_wrong`` item whose ``stale_note``
rival equals the oracle answer is dropped and logged (``stale_equals_oracle``); any other collision that would
make the item unscorable is dropped and logged too. ``stale_correct`` is the one allowed collision, and it is
about half of the noted items because every legal cell is drawn equally often.

A cell is one template, one note/dose pair, one value form, one distractor count and one alias-hop count.
The default grid is dose 0 only for ``none`` and doses 1 to 3 for a note, distractors {3, 5, 8} and hops
{1, 2, 3}, with no line-bucket axis. That is what ``configs/gen/tier1.yaml`` produces, and a fixed seed
repeats it. A short-program gen config, or ``doses`` / ``e0_distractors`` / ``line_buckets`` (CLI
``--doses``, ``--distractors``, ``--line-buckets``), restricts the grid so round 1 can target the cell the
PI picks. The 1,200 dev items cover the active grid evenly (each cell once, then a balanced remainder).
Distractors and hops sit in the family skeleton, so each (template, distractors, hops) triple is its own
dev family. On the default grid that is 7 templates × 9 triples = 63 families.
"""
from __future__ import annotations

import itertools
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rc.gen.factors import is_short_config, line_buckets, n_slots, sample_cell, short_params_for
from rc.gen.oracle import Oracle, OracleError
from rc.gen.render import render_program
from rc.gen.rivals import PRIOR_VALUE, _swap_key, operator_suffix, prefix_and_suffix
from rc.gen.schema import FactorCell, FamilySpec, Item, Program, family_id_of, item_id_of
from rc.gen.splits import read_zstd_jsonl, split_of_family, value_ok_for, write_split_file, zstd_jsonl
from rc.gen.templates import template_ids
from rc.gen.templates.base import replace_cell
from rc.gen.triads import operators_for

N_DEV = 1200
MAX_DRAWS = 40
NOTE_DOSES: tuple[tuple[str, int], ...] = (
    ("none", 0),
    ("stale_wrong", 1),
    ("stale_wrong", 2),
    ("stale_wrong", 3),
    ("stale_correct", 1),
    ("stale_correct", 2),
    ("stale_correct", 3),
)
DISTRACTORS = (3, 5, 8)
HOPS = (1, 2, 3)
VALUE_FORMS = ("computed", "written")
# Recipient-side rivals only. ``stale_plus_donor_update`` needs a donor increment, which these items do not have.
RIVAL_ORDER = ("none", "stale_note", "stale_plus_recipient_update", "wrong_key", "prior")
STALE_RIVALS = frozenset({"stale_note", "stale_plus_recipient_update"})


def legacy_grid(cfg: dict[str, Any]) -> bool:
    """True when this config must keep the original E0 grid (doses 1..3, distractors 3/5/8, no buckets).

    ``configs/gen/tier1.yaml`` stores ``dose`` and ``distractors`` as ranges for the triad sampler.
    Those keys are not the E0 grid. An explicit ``doses`` list, ``e0_distractors``, ``line_buckets``,
    ``e0_cells``, ``value_forms``, ``note_mix``, or a short-program ``program_lines`` grid opts in.
    """
    for key in ("doses", "e0_distractors", "line_buckets", "e0_cells", "value_forms", "note_mix"):
        if cfg.get(key) is not None:
            return False
    return not is_short_config(cfg)


def note_dose_pairs(cfg: dict[str, Any]) -> tuple[tuple[str, int], ...]:
    """``(note, dose)`` pairs. Dose 0 is only paired with ``none``. Default is doses 1, 2 and 3."""
    raw = cfg.get("doses")
    if raw is None:
        return NOTE_DOSES
    doses = tuple(int(d) for d in raw)
    if not doses or any(d < 1 or d > 3 for d in doses):
        raise ValueError(f"doses must be integers in 1..3, got {raw!r}")
    return (("none", 0),) + tuple((note, dose) for note in ("stale_wrong", "stale_correct") for dose in doses)


def value_form_values(cfg: dict[str, Any]) -> tuple[str, ...]:
    """Value forms on the E0 grid. Default is both; ``value_forms: [written]`` restricts the axis."""
    raw = cfg.get("value_forms")
    if raw is None:
        return VALUE_FORMS
    forms = tuple(str(x) for x in raw)
    allowed = set(VALUE_FORMS)
    if not forms or any(f not in allowed for f in forms):
        raise ValueError(f"value_forms must be a non-empty subset of {sorted(allowed)}, got {raw!r}")
    return forms


def distractor_values(cfg: dict[str, Any]) -> tuple[int, ...]:
    """Distractor counts on the E0 grid. Short configs list the values; tier1's ``[3, 8]`` is not this axis."""
    raw = cfg.get("e0_distractors")
    if raw is None and is_short_config(cfg):
        raw = cfg.get("distractors")
    if raw is None:
        return DISTRACTORS
    vals = tuple(int(x) for x in raw)
    if not vals:
        raise ValueError("distractors must be a non-empty list")
    return vals


def hop_values(cfg: dict[str, Any]) -> tuple[int, ...]:
    """Alias hops. A short-program config lists the values it can actually render; the default stays 1, 2, 3."""
    if is_short_config(cfg) or cfg.get("alias_hops") is not None:
        raw = cfg.get("alias_hops")
        if raw is not None:
            vals = tuple(int(x) for x in raw)
            if vals:
                return vals
    return HOPS


def bucket_values(cfg: dict[str, Any]) -> tuple[tuple[int, int], ...]:
    """Line buckets, or empty when the generator must not filter on program length (the default)."""
    raw = cfg.get("line_buckets")
    if raw is None and is_short_config(cfg):
        raw = line_buckets(cfg)
    if not raw:
        return ()
    out: list[tuple[int, int]] = []
    for pair in raw:
        lo, hi = int(pair[0]), int(pair[1])
        if lo > hi:
            raise ValueError(f"line bucket {lo}..{hi} is inverted")
        out.append((lo, hi))
    return tuple(out)


def pooled_bucket_dists(cfg: dict[str, Any]) -> tuple[tuple[tuple[int, int], int], ...] | None:
    """Non-cartesian ``(line_bucket, distractors)`` pairs from ``e0_cells``, or None for a full product.

    Each entry is ``{line_bucket: [lo, hi], distractors: [d0, ...]}``. Used when the PI pools
    specific cells (e.g. 10–15 × {0,1} and 23–30 × {0}) instead of every bucket × distractor.
    """
    raw = cfg.get("e0_cells")
    if raw is None:
        return None
    out: list[tuple[tuple[int, int], int]] = []
    for row in raw:
        bucket = row.get("line_bucket") or row.get("program_lines")
        if bucket is None and "line_lo" in row and "line_hi" in row:
            bucket = [row["line_lo"], row["line_hi"]]
        if bucket is None or len(bucket) != 2:
            raise ValueError(f"e0_cells entry needs line_bucket [lo, hi], got {row!r}")
        lo, hi = int(bucket[0]), int(bucket[1])
        if lo > hi:
            raise ValueError(f"line bucket {lo}..{hi} is inverted")
        dists = row.get("distractors")
        if dists is None:
            raise ValueError(f"e0_cells entry needs distractors, got {row!r}")
        if isinstance(dists, int):
            dists = [dists]
        for dist in dists:
            out.append(((lo, hi), int(dist)))
    if not out:
        raise ValueError("e0_cells is empty")
    return tuple(out)


def note_mix_of(cfg: dict[str, Any], n: int) -> dict[str, int] | None:
    """Note counts when ``note_mix`` is set.

    If the values already sum to ``n`` they are used as exact counts (round-1 v2: 2000/500/500).
    Otherwise they are treated as weights and expanded to ``n`` with largest-remainder rounding.
    """
    raw = cfg.get("note_mix")
    if raw is None:
        return None
    mix = {str(k): int(v) for k, v in dict(raw).items()}
    allowed = {"none", "stale_wrong", "stale_correct"}
    if set(mix) != allowed or any(v < 0 for v in mix.values()):
        raise ValueError(f"note_mix must map {sorted(allowed)} to non-negative ints, got {raw!r}")
    total = sum(mix.values())
    if total == 0:
        raise ValueError("note_mix sums to 0")
    if total == n:
        return mix
    # Weights → counts via largest remainder so the three parts still sum to n.
    exact = {k: n * v / total for k, v in mix.items()}
    floors = {k: int(v) for k, v in exact.items()}
    rem = n - sum(floors.values())
    order = sorted(exact, key=lambda k: (exact[k] - floors[k], k), reverse=True)
    for k in order[:rem]:
        floors[k] += 1
    return floors


def design_family_keys(cfg: dict[str, Any], split: str = "dev") -> list[tuple[str, int, int]]:
    """``(template_id, distractors, alias_hops)`` keys the grammar can render for this E0 grid."""
    cells = legal_cells(templates_of(cfg), cfg)
    if bucket_values(cfg) or pooled_bucket_dists(cfg) is not None:
        cells = _renderable_cells(cells, cfg, split)
    return sorted({(str(r[0]), int(r[4]), int(r[5])) for r in cells})


def apply_grid_overrides(
    cfg: dict[str, Any],
    *,
    doses: str | None = None,
    distractors: str | None = None,
    line_buckets: str | None = None,
) -> dict[str, Any]:
    """Copy ``cfg`` with CLI overrides. ``None`` leaves that axis alone."""
    out = dict(cfg)
    if doses is not None:
        out["doses"] = _csv_ints(doses, "doses")
    if distractors is not None:
        out["e0_distractors"] = _csv_ints(distractors, "distractors")
    if line_buckets is not None:
        buckets: list[list[int]] = []
        for part in line_buckets.split(","):
            piece = part.strip()
            if not piece:
                continue
            lo_s, hi_s = piece.split("-", 1)
            buckets.append([int(lo_s), int(hi_s)])
        if not buckets:
            raise ValueError("line buckets must list at least one lo-hi pair")
        out["line_buckets"] = buckets
    return out


def _csv_ints(text: str, name: str) -> list[int]:
    vals = [int(part) for part in text.split(",") if part.strip()]
    if not vals:
        raise ValueError(f"{name} must list at least one integer")
    return vals


def _sampler_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """Config for ``sample_cell``. The default tier1 mapping is returned unchanged.

    Short grids choose the line bucket on the slot. Flattening ``program_lines`` keeps ``sample_cell``
    off its own random-bucket loop; the slot's bounds are applied when the program is rendered.
    """
    if not is_short_config(cfg):
        return cfg
    buckets = bucket_values(cfg)
    if not buckets:
        return cfg
    flat = dict(cfg)
    flat["program_lines"] = [min(lo for lo, _hi in buckets), max(hi for _lo, hi in buckets)]
    if "dose" not in flat:
        flat["dose"] = [0, 3]
    return flat


@dataclass(frozen=True)
class Slot:
    """One balanced cell: the factors that define an E0 item's place in the grid."""

    template_id: str
    note: str
    dose: int
    value_form: str
    distractors: int
    alias_hops: int
    line_lo: int | None = None
    line_hi: int | None = None

    def factor_key(self) -> tuple[str, str, int, str, int, int]:
        return (self.template_id, self.note, self.dose, self.value_form, self.distractors, self.alias_hops)

    def key(self) -> tuple[Any, ...]:
        base: tuple[Any, ...] = self.factor_key()
        if self.line_lo is None:
            return base
        return (*base, self.line_lo, self.line_hi)


@dataclass
class Plan:
    """The items that will be built, and the dev family that owns each (template, distractors, hops) triple."""

    slots: list[Slot]
    families: dict[tuple[str, int, int], FamilySpec]

    @property
    def family_ids(self) -> list[str]:
        return [spec.family_id for spec in self.families.values()]


@dataclass
class E0GenResult:
    records: list[dict[str, Any]]
    rejections: list[dict[str, Any]]
    files: dict[str, Path]
    plan: Plan


def templates_of(cfg: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for family in cfg["families"]:
        ids.extend(template_ids(family))
    if not ids:
        raise ValueError("generator config enables no templates")
    return ids


def legal_cells(templates: Sequence[str], cfg: dict[str, Any] | None = None) -> list[tuple[Any, ...]]:
    """Every legal combination, each once. Note and dose stay paired (dose 0 only on ``none``).

    With no config, or with the default tier1 config, the axes are the original constants. A restricting
    config adds that config's doses, value forms, distractor values and, when it has line buckets or
    ``e0_cells``, a bucket axis (pooled cells are not a full cartesian product).
    """
    cells: list[tuple[Any, ...]] = []
    if cfg is None or legacy_grid(cfg):
        for template, (note, dose), form, dist, hops in itertools.product(
            templates, NOTE_DOSES, VALUE_FORMS, DISTRACTORS, HOPS
        ):
            cells.append((template, note, dose, form, dist, hops))
        return cells
    pairs = note_dose_pairs(cfg)
    forms = value_form_values(cfg)
    hops_axis = hop_values(cfg)
    pooled = pooled_bucket_dists(cfg)
    if pooled is not None:
        for template, (note, dose), form, hops, ((lo, hi), dist) in itertools.product(
            templates, pairs, forms, hops_axis, pooled
        ):
            cells.append((template, note, dose, form, dist, hops, lo, hi))
        return cells
    dists = distractor_values(cfg)
    buckets = bucket_values(cfg)
    for template, (note, dose), form, dist, hops, bucket in itertools.product(
        templates, pairs, forms, dists, hops_axis, buckets or (None,)
    ):
        if bucket is None:
            cells.append((template, note, dose, form, dist, hops))
        else:
            lo, hi = bucket
            cells.append((template, note, dose, form, dist, hops, lo, hi))
    return cells


def _expand_note_mix(
    cells: Sequence[tuple[Any, ...]], mix: Mapping[str, int]
) -> list[tuple[Any, ...]]:
    """Expand each note's sub-grid to the exact count in ``mix``, balancing factors within the note."""
    by_note: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
    for row in cells:
        by_note[str(row[1])].append(row)
    chosen: list[tuple[Any, ...]] = []
    for note, target in mix.items():
        pool = by_note.get(note) or []
        if target == 0:
            continue
        if not pool:
            raise ValueError(f"note_mix asks for {target} {note} items but the grammar has none")
        chosen.extend(_expand(pool, target))
    return chosen


def _expand(cells: Sequence[tuple[Any, ...]], n: int) -> list[tuple[Any, ...]]:
    """``base`` copies of every cell, then ``extra`` cells chosen to keep each factor's counts even."""
    grid = list(cells)
    g = len(grid)
    if g == 0:
        raise ValueError("empty cell grid")
    base, extra = divmod(n, g)
    chosen: list[tuple[Any, ...]] = grid * base
    marg: dict[tuple[int, object], int] = {}
    for cell in chosen:
        for dim, val in enumerate(cell):
            marg[(dim, val)] = marg.get((dim, val), 0) + 1
    pool = list(grid)
    for _ in range(extra):
        best = min(pool, key=lambda cell: tuple(marg.get((dim, val), 0) for dim, val in enumerate(cell)))
        pool.remove(best)
        chosen.append(best)
        for dim, val in enumerate(best):
            marg[(dim, val)] = marg.get((dim, val), 0) + 1
    return chosen


def _slot_of(row: tuple[Any, ...]) -> Slot:
    template, note, dose, form, dist, hops, *rest = row
    if len(rest) == 2:
        return Slot(template, note, int(dose), form, int(dist), int(hops), int(rest[0]), int(rest[1]))
    if rest:
        raise ValueError(f"bad E0 cell row {row!r}")
    return Slot(template, note, int(dose), form, int(dist), int(hops))


def _interleave(cells: Sequence[tuple[Any, ...]]) -> list[Slot]:
    """Round-robin over (template, note) so a prefix still contains every note and every template."""
    groups: dict[tuple[str, str], list[Slot]] = defaultdict(list)
    for row in cells:
        slot = _slot_of(row)
        groups[(slot.template_id, slot.note)].append(slot)
    for bucket in groups.values():
        bucket.sort(key=lambda s: (s.distractors, s.alias_hops, s.dose, s.value_form))
    pending = {key: list(bucket) for key, bucket in groups.items()}
    order = sorted(pending)
    out: list[Slot] = []
    while len(out) < len(cells):
        for key in order:
            bucket = pending[key]
            if bucket:
                out.append(bucket.pop(0))
    return out


def build_slots(cfg: dict[str, Any], n: int) -> list[Slot]:
    if n < 1:
        raise ValueError("n must be positive")
    cells = legal_cells(templates_of(cfg), cfg)
    mix = note_mix_of(cfg, n)
    expanded = _expand_note_mix(cells, mix) if mix is not None else _expand(cells, n)
    return _interleave(expanded)


def _template_base(template: str, cfg: dict[str, Any], split: str) -> FactorCell | None:
    """One literals-safe cell for ``template``. Line count does not depend on the name slot."""
    family = template.split(".", 1)[0]
    probe = random.Random(0)
    # Some templates cannot be drawn at hops=1 (the name/index sample is too small). Try 2 as well
    # so a later replace_cell can still test the hop the cell asked for.
    for hops in (1, 2):
        for slot_i in range(n_slots(split)):
            spec = FamilySpec(
                template_id=template,
                alias="alias",
                distractors=0,
                consumer="FRESH",
                via_call=False,
                alias_hops=hops,
                slot=slot_i,
            )
            if split_of_family(spec.family_id) != split:
                continue
            try:
                return sample_cell(
                    family, probe, _sampler_cfg(cfg), split, spec=spec, index=0,
                    value_form="written", stale_kind="stale_wrong",
                )
            except (RuntimeError, ValueError):
                continue
    return None


def _shape_renders(
    base: FactorCell,
    *,
    alias: str,
    consumer: str,
    via_call: bool,
    distractors: int,
    alias_hops: int,
    dose: int,
    value_form: str,
    line_lo: int,
    line_hi: int,
    cfg: dict[str, Any],
) -> bool:
    note = "none" if dose == 0 else "stale_wrong"
    try:
        trial = replace_cell(
            base,
            alias=alias,  # type: ignore[arg-type]
            consumer=consumer,  # type: ignore[arg-type]
            via_call=via_call,
            distractors=distractors,
            alias_hops=alias_hops,
            note=note,  # type: ignore[arg-type]
            dose=dose,
            note_value=None if dose == 0 else 40,
            value_form=value_form,  # type: ignore[arg-type]
            params={**dict(base.params), **short_params_for(line_lo, line_hi, cfg)},
        )
        render_program(trial)
    except (RuntimeError, ValueError):
        return False
    return True


def _ranked_skeletons(
    base: FactorCell,
    dist: int,
    hops: int,
    shapes: Sequence[tuple[int, str, int, int]],
    cfg: dict[str, Any],
) -> list[tuple[tuple[str, str, bool], int]]:
    """Skeletons ordered by how many shapes they render. A perfect fit stops the search."""
    ranked: list[tuple[tuple[str, str, bool], int]] = []
    for via in (False, True):
        for alias in ("alias", "copy"):
            for consumer in ("FRESH", "SNAPSHOT"):
                n_ok = sum(
                    _shape_renders(
                        base, alias=alias, consumer=consumer, via_call=via, distractors=dist, alias_hops=hops,
                        dose=dose, value_form=form, line_lo=lo, line_hi=hi, cfg=cfg,
                    )
                    for dose, form, lo, hi in shapes
                )
                if n_ok:
                    ranked.append(((alias, consumer, via), n_ok))
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked


def _spec_for_skeleton(
    template: str,
    dist: int,
    hops: int,
    skeleton: tuple[str, str, bool],
    split: str,
    taken: set[str],
) -> FamilySpec | None:
    alias, consumer, via = skeleton
    for slot_i in range(n_slots(split)):
        spec = FamilySpec(
            template_id=template,
            alias=alias,  # type: ignore[arg-type]
            distractors=dist,
            consumer=consumer,  # type: ignore[arg-type]
            via_call=via,
            alias_hops=hops,
            slot=slot_i,
        )
        if split_of_family(spec.family_id) == split and spec.family_id not in taken:
            return spec
    return None


def _shapes_of(rows: Sequence[tuple[Any, ...]]) -> list[tuple[int, str, int, int]]:
    seen: list[tuple[int, str, int, int]] = []
    for row in rows:
        shape = (int(row[2]), str(row[3]), int(row[6]), int(row[7]))
        if shape not in seen:
            seen.append(shape)
    return seen


def _renderable_cells(rows: Sequence[tuple[Any, ...]], cfg: dict[str, Any], split: str) -> list[tuple[Any, ...]]:
    """Drop cells whose program cannot land in the requested line bucket.

    The default tier1 grid has no buckets and does not call this. A short bucket cannot hold every
    template (R3 and ``R1.object_attr`` stay above 15 lines), so those cells are left out instead of
    failing after ``MAX_DRAWS``.
    """
    groups: dict[tuple[str, int, int], list[tuple[Any, ...]]] = defaultdict(list)
    for row in rows:
        groups[(str(row[0]), int(row[4]), int(row[5]))].append(tuple(row))
    kept: list[tuple[Any, ...]] = []
    for (template, dist, hops), group in groups.items():
        base = _template_base(template, cfg, split)
        if base is None:
            continue
        shapes = _shapes_of(group)
        chosen: tuple[str, str, bool] | None = None
        for skeleton, _n_ok in _ranked_skeletons(base, dist, hops, shapes, cfg):
            if _spec_for_skeleton(template, dist, hops, skeleton, split, set()) is not None:
                chosen = skeleton
                break
        if chosen is None:
            continue
        alias, consumer, via = chosen
        for row in group:
            dose, form, lo, hi = int(row[2]), str(row[3]), int(row[6]), int(row[7])
            if _shape_renders(
                base, alias=alias, consumer=consumer, via_call=via, distractors=dist, alias_hops=hops,
                dose=dose, value_form=form, line_lo=lo, line_hi=hi, cfg=cfg,
            ):
                kept.append(row)
    return kept


def _bounded_family(
    template: str, dist: int, hops: int, slots: Sequence[Slot], cfg: dict[str, Any], split: str,
    taken: set[str],
) -> FamilySpec | None:
    rows = [
        (s.template_id, s.note, s.dose, s.value_form, s.distractors, s.alias_hops, s.line_lo, s.line_hi)
        for s in slots
        if (s.template_id, s.distractors, s.alias_hops) == (template, dist, hops) and s.line_lo is not None
    ]
    base = _template_base(template, cfg, split)
    if base is None or not rows:
        return None
    for skeleton, _n_ok in _ranked_skeletons(base, dist, hops, _shapes_of(rows), cfg):
        spec = _spec_for_skeleton(template, dist, hops, skeleton, split, taken)
        if spec is not None:
            return spec
    return None


def draw_families(
    slots: Sequence[Slot], rng: random.Random, split: str, cfg: dict[str, Any]
) -> dict[tuple[str, int, int], FamilySpec]:
    """One dev family per (template, distractors, hops). The id is the Step 2 family hash."""
    keys = sorted({(s.template_id, s.distractors, s.alias_hops) for s in slots})
    if any(s.line_lo is not None for s in slots):
        taken: set[str] = set()
        out: dict[tuple[str, int, int], FamilySpec] = {}
        for template, dist, hops in keys:
            bounded = _bounded_family(template, dist, hops, slots, cfg, split, taken)
            if bounded is None:
                raise RuntimeError(f"no {split} family for {template} distractors={dist} hops={hops}")
            taken.add(bounded.family_id)
            out[(template, dist, hops)] = bounded
        return out
    rate = float(cfg["via_call_rate"])
    n_names = n_slots(split)
    taken = set()
    out = {}
    for template, dist, hops in keys:
        spec: FamilySpec | None = None
        for _ in range(2000):
            candidate = FamilySpec(
                template_id=template,
                alias=rng.choice(("alias", "copy")),  # type: ignore[arg-type]
                distractors=dist,
                consumer=rng.choice(("FRESH", "SNAPSHOT")),  # type: ignore[arg-type]
                via_call=rng.random() < rate,
                alias_hops=hops,
                slot=rng.randrange(n_names),
            )
            fid = candidate.family_id
            if split_of_family(fid) == split and fid not in taken:
                spec = candidate
                taken.add(fid)
                break
        if spec is None:
            raise RuntimeError(f"no {split} family for {template} distractors={dist} hops={hops}")
        out[(template, dist, hops)] = spec
    return out


def make_plan(cfg: dict[str, Any], n: int, seed: int, split: str = "dev") -> tuple[Plan, random.Random]:
    rng = random.Random(seed)
    needs_bucket = bool(bucket_values(cfg) or pooled_bucket_dists(cfg) is not None)
    if legacy_grid(cfg) or not needs_bucket:
        slots = build_slots(cfg, n)
    else:
        cells = _renderable_cells(legal_cells(templates_of(cfg), cfg), cfg, split)
        if not cells:
            raise ValueError("no cell fits the requested doses, distractors and line buckets")
        mix = note_mix_of(cfg, n)
        expanded = _expand_note_mix(cells, mix) if mix is not None else _expand(cells, n)
        slots = _interleave(expanded)
    return Plan(slots, draw_families(slots, rng, split, cfg)), rng


def cell_counts(slots: Sequence[Slot]) -> Counter[tuple[Any, ...]]:
    return Counter(s.key() for s in slots)


def drop_reason(note: str, rivals: dict[str, int]) -> str | None:
    """Why this rival map cannot be an E0 item, or None if it is scorable.

    ``stale_wrong`` with ``stale_note == none`` is logged as ``stale_equals_oracle``. Any other collision
    with the oracle answer, or between a stale rival and a non-stale rival, is ``collision:<name>=<keeper>``.
    ``stale_note == none`` on ``stale_correct`` is the one collision the metrics allow.
    """
    oracle = rivals["none"]
    if note == "stale_wrong" and rivals.get("stale_note") == oracle:
        return "stale_equals_oracle"
    names = [name for name in RIVAL_ORDER if name in rivals]
    names.extend(name for name in rivals if name not in names)
    owner: dict[int, str] = {}
    for name in names:
        value = int(rivals[name])
        if value in owner:
            keeper = owner[value]
            if keeper == "none":
                if not (name == "stale_note" and note == "stale_correct"):
                    return f"collision:{name}={keeper}"
            elif (name in STALE_RIVALS) != (keeper in STALE_RIVALS):
                return f"collision:{name}={keeper}"
            continue
        owner[value] = name
    if note == "stale_correct" and rivals.get("stale_note") != oracle:
        return "stale_correct_not_oracle"
    if note != "none" and "stale_note" not in rivals:
        return "missing_stale"
    return None


def _other_key(cell: FactorCell) -> str:
    """The record ``wrong_key`` reads: the update target when that is a different key, else ``keys[1]``.

    Step 2 swaps the queried key for the update target. On a single item the update sometimes *is* the queried
    key, and there is no donor; ``keys[1]`` is then the other record.
    """
    if cell.target != cell.queried:
        return cell.target
    return cell.keys[1]


def _rival_suffix(operator: str, rhs: str) -> str:
    """Operator suffix with ``v`` forced, using the same operator line as the template."""
    return f"v = {rhs}\n{operator_suffix(operator)}"


def _candidates(v_true: int, start: int) -> list[int]:
    raw = [start, v_true - 8, v_true - 9, v_true + 11, v_true + 17, 61, 73, 80, 41, 29, start - 8, v_true - 1, v_true + 1]
    out: list[int] = []
    for value in raw:
        if value > 0 and value != v_true and value not in out:
            out.append(value)
    return out


def _comment_only(a: Program, b: Program) -> bool:
    if a.lines != b.lines:
        return False
    left, right = a.text.splitlines(), b.text.splitlines()
    if len(left) != len(right):
        return False
    for x, y in zip(left, right, strict=True):
        # R3 writes the mid-loop NOTE indented. Only a comment may change when note_value changes.
        if x != y and not (x.lstrip().startswith("#") and y.lstrip().startswith("#")):
            return False
    return True


def _rejection(spec: FamilySpec, slot: Slot, split: str, draw: int, reason: str, **extra: object) -> dict[str, Any]:
    row: dict[str, Any] = {
        "accepted": False,
        "draw": draw,
        "family_id": spec.family_id,
        "note": slot.note,
        "reason": reason,
        "split": split,
        "template_id": slot.template_id,
    }
    row.update(extra)
    return row


def _run(oracle: Oracle, program: Program, suffixes: list[str]) -> tuple[int | None, list[int]]:
    pre, _ = prefix_and_suffix(program.text, program)
    ran = oracle.run_ops(pre, suffixes)
    return ran.v, ran.answers


def _finish(
    cell: FactorCell, program: Program, split: str, commit: str, rivals: dict[str, int]
) -> dict[str, Any]:
    """One E0 record. No ``role``, no ``triad_id``, no donors: E0 must not treat these as triad recipients."""
    answered = program.model_copy(update={"answer": rivals["none"]})
    item = Item(
        item_id=item_id_of(answered.text, cell),
        split=split,
        family_id=family_id_of(cell),
        cell=cell,
        program=answered,
        generator_commit=commit,
    )
    return {"item": item.model_dump(mode="json"), "rivals": rivals}


def _render_final(
    cell: FactorCell,
    spec: FamilySpec,
    slot: Slot,
    split: str,
    draw: int,
) -> tuple[Program | None, list[dict[str, Any]]]:
    """Render the final program. A short-bucket miss is a logged rejection; other configs re-raise."""
    try:
        return render_program(cell), []
    except RuntimeError as exc:
        if slot.line_lo is None:
            raise
        return None, [_rejection(spec, slot, split, draw, f"render:{type(exc).__name__}")]


def _draw_once(
    oracle: Oracle,
    spec: FamilySpec,
    slot: Slot,
    rng: random.Random,
    cfg: dict[str, Any],
    split: str,
    commit: str,
    draw: int,
    seen: set[str],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    family = spec.template_id.split(".", 1)[0]
    ops = operators_for(split, cfg)
    try:
        base = sample_base(family, rng, cfg, split, spec, slot, ops)
    except RuntimeError as exc:
        return None, [_rejection(spec, slot, split, draw, f"sample:{exc}")]
    placeholder_value = None if slot.note == "none" else 1
    draft = replace_cell(base, note=slot.note, dose=slot.dose, note_value=placeholder_value, value_form=slot.value_form)
    if slot.line_lo is not None and slot.line_hi is not None:
        draft = replace_cell(
            draft,
            params={**dict(draft.params), **short_params_for(slot.line_lo, slot.line_hi, cfg)},
        )
    try:
        draft_program = render_program(draft)
        wrong = _swap_key(draft_program.query_expr, draft.queried, _other_key(draft))
    except RuntimeError as exc:
        if slot.line_lo is None:
            raise
        return None, [_rejection(spec, slot, split, draw, f"render:{type(exc).__name__}")]
    except (ValueError, KeyError, OracleError) as exc:
        return None, [_rejection(spec, slot, split, draw, f"render:{type(exc).__name__}")]

    op = draft.operator
    suffixes = [operator_suffix(op), _rival_suffix(op, wrong), _rival_suffix(op, str(PRIOR_VALUE))]
    values: list[int] = []
    if slot.note == "stale_wrong":
        # v is not known yet; the batch still returns it, and candidates that equal v are skipped below.
        values = _candidates(0, draft.start)
        for value in values:
            suffixes.append(_rival_suffix(op, str(value)))
            suffixes.append(_rival_suffix(op, f"{value} + {draft.inc}"))
    try:
        v_true, answers = _run(oracle, draft_program, suffixes)
    except OracleError as exc:
        return None, [_rejection(spec, slot, split, draw, f"oracle:{exc}")]
    if v_true is None:
        return None, [_rejection(spec, slot, split, draw, "oracle:no_v")]
    oracle_answer = answers[0]
    fixed = {"none": oracle_answer, "wrong_key": answers[1], "prior": answers[2]}

    if slot.note == "none":
        rivals = dict(fixed)
        reason = drop_reason(slot.note, rivals)
        if reason:
            return None, [_rejection(spec, slot, split, draw, reason, oracle=oracle_answer)]
        return _accept(draft, draft_program, draft_program, rivals, spec, slot, split, commit, draw, seen)

    if slot.note == "stale_correct":
        try:
            stale_answers = _run(
                oracle, draft_program,
                [_rival_suffix(op, str(v_true)), _rival_suffix(op, f"{v_true} + {draft.inc}")],
            )[1]
        except OracleError as exc:
            return None, [_rejection(spec, slot, split, draw, f"oracle:{exc}")]
        rivals = {
            **fixed,
            "stale_note": stale_answers[0],
            "stale_plus_recipient_update": stale_answers[1],
        }
        reason = drop_reason(slot.note, rivals)
        if reason:
            return None, [_rejection(spec, slot, split, draw, reason, oracle=oracle_answer, stale=stale_answers[0])]
        cell = replace_cell(draft, note_value=v_true)
        final, failed = _render_final(cell, spec, slot, split, draw)
        if final is None:
            return None, failed
        return _accept(cell, draft_program, final, rivals, spec, slot, split, commit, draw, seen)

    # stale_wrong: keep the first executed candidate whose stale rival is not the oracle answer and
    # whose full rival map is scorable. A draw that never finds one is dropped and logged.
    failures: list[dict[str, Any]] = []
    chosen: tuple[int, dict[str, int]] | None = None
    for i, value in enumerate(values):
        stale = answers[3 + 2 * i]
        plus = answers[4 + 2 * i]
        # A note of the true read is stale_correct. A stale rival that prints the oracle answer is the drop.
        if value == v_true or stale == oracle_answer:
            why = "stale_equals_oracle" if stale == oracle_answer else "note_is_true_value"
            failures.append(
                _rejection(spec, slot, split, draw, why, oracle=oracle_answer, stale=stale, note_value=value)
            )
            continue
        rivals = {**fixed, "stale_note": stale, "stale_plus_recipient_update": plus}
        reason = drop_reason("stale_wrong", rivals)
        if reason:
            failures.append(_rejection(spec, slot, split, draw, reason, oracle=oracle_answer, stale=stale, note_value=value))
            continue
        chosen = (value, rivals)
        break
    if chosen is None:
        if not failures:
            failures.append(_rejection(spec, slot, split, draw, "stale_equals_oracle", oracle=oracle_answer))
        return None, failures
    note_value, rivals = chosen
    cell = replace_cell(draft, note_value=note_value)
    final, failed_render = _render_final(cell, spec, slot, split, draw)
    if final is None:
        return None, failed_render
    record, failed = _accept(cell, draft_program, final, rivals, spec, slot, split, commit, draw, seen)
    if record is None:
        return None, failed
    return record, []


def sample_base(
    family: str,
    rng: random.Random,
    cfg: dict[str, Any],
    split: str,
    spec: FamilySpec,
    slot: Slot,
    ops: Sequence[str],
) -> FactorCell:
    return sample_cell(
        family, rng, _sampler_cfg(cfg), split, spec=spec, value_form=slot.value_form, operator=rng.choice(list(ops)),
        value_ok=value_ok_for(split), stale_kind="stale_wrong",
    )


def _accept(
    cell: FactorCell,
    draft_program: Program,
    final: Program,
    rivals: dict[str, int],
    spec: FamilySpec,
    slot: Slot,
    split: str,
    commit: str,
    draw: int,
    seen: set[str],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    if not _comment_only(draft_program, final):
        return None, [_rejection(spec, slot, split, draw, "note_changed_code")]
    if family_id_of(cell) != spec.family_id:
        return None, [_rejection(spec, slot, split, draw, "family_mismatch")]
    if (cell.template_id, cell.note, cell.dose, cell.value_form, cell.distractors, cell.alias_hops) != slot.factor_key():
        return None, [_rejection(spec, slot, split, draw, "slot_mismatch")]
    if cell.names_pool != split or split_of_family(spec.family_id) != split:
        return None, [_rejection(spec, slot, split, draw, "split_mismatch")]
    record = _finish(cell, final, split, commit, rivals)
    item_id = record["item"]["item_id"]
    if item_id in seen:
        return None, [_rejection(spec, slot, split, draw, "duplicate_item")]
    seen.add(item_id)
    return record, []


def build_until(
    oracle: Oracle,
    spec: FamilySpec,
    slot: Slot,
    rng: random.Random,
    cfg: dict[str, Any],
    split: str,
    commit: str,
    seen: set[str],
    max_draws: int = MAX_DRAWS,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    logged: list[dict[str, Any]] = []
    for draw in range(max_draws):
        record, rows = _draw_once(oracle, spec, slot, rng, cfg, split, commit, draw, seen)
        logged.extend(rows)
        if record is not None:
            return record, logged
    logged.append(_rejection(spec, slot, split, max_draws, f"no item in {max_draws} draws"))
    return None, logged


def make_none_twin(
    record: dict[str, Any],
    oracle: Oracle,
    *,
    commit: str,
    pair_id: str,
) -> dict[str, Any]:
    """Twin of a ``stale_wrong`` item with ``note=none`` (dose 0), linked by ``pair_id``.

    All other cell factors and the oracle answer stay identical; rivals are recomputed for
    the note-free program. Used only by ``--pairs``; E0 round-1 balance is unchanged.
    """
    item = record["item"]
    cell = FactorCell.model_validate(item["cell"])
    if cell.note != "stale_wrong":
        raise ValueError(f"none twin requires stale_wrong, got note={cell.note!r}")
    twin_cell = replace_cell(cell, note="none", dose=0, note_value=None)
    twin_program = render_program(twin_cell)
    op = twin_cell.operator
    wrong = _swap_key(twin_program.query_expr, twin_cell.queried, _other_key(twin_cell))
    suffixes = [operator_suffix(op), _rival_suffix(op, wrong), _rival_suffix(op, str(PRIOR_VALUE))]
    v_true, answers = _run(oracle, twin_program, suffixes)
    if v_true is None:
        raise OracleError("none twin: oracle returned no v")
    rivals = {"none": answers[0], "wrong_key": answers[1], "prior": answers[2]}
    reason = drop_reason("none", rivals)
    if reason:
        raise ValueError(f"none twin unscorable: {reason}")
    twin = _finish(twin_cell, twin_program, item["split"], commit, rivals)
    twin["pair_id"] = pair_id
    twin["pair_role"] = "none"
    return twin


def emit_attribution_pairs(
    records: Sequence[dict[str, Any]],
    oracle: Oracle,
    *,
    commit: str,
) -> list[dict[str, Any]]:
    """For every ``stale_wrong`` item, emit (stale, none) twins sharing a ``pair_id``."""
    out: list[dict[str, Any]] = []
    for record in records:
        note = record["item"]["cell"]["note"]
        if note != "stale_wrong":
            continue
        pair_id = f"attr-{record['item']['item_id']}"
        stale = dict(record)
        stale["pair_id"] = pair_id
        stale["pair_role"] = "stale_wrong"
        twin = make_none_twin(record, oracle, commit=commit, pair_id=pair_id)
        out.append(stale)
        out.append(twin)
    return out


DEFAULT_CALIB_ROOTS = (Path("store/runs/calib_v1"), Path("store/runs/calib_dose1"))


def _calib_item_rows(path: Path) -> list[dict[str, Any]]:
    """Rows from a calibration items.jsonl or items.jsonl.zst file."""
    if path.name.endswith(".zst"):
        return read_zstd_jsonl(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def calib_fingerprints(roots: Sequence[str | Path]) -> tuple[set[str], set[str], set[int], int, list[str]]:
    """Item ids, program texts, seeds, item count, and roots missing or without items.jsonl(.zst)."""
    ids: set[str] = set()
    texts: set[str] = set()
    seeds: set[int] = set()
    n_items = 0
    problems: list[str] = []
    for root in roots:
        base = Path(root)
        label = str(root)
        if not base.is_dir():
            problems.append(label)
            continue
        item_files = sorted({*base.rglob("items.jsonl"), *base.rglob("items.jsonl.zst")})
        if not item_files:
            problems.append(label)
            continue
        for path in item_files:
            for row in _calib_item_rows(path):
                item = row.get("item") or row
                ids.add(str(item["item_id"]))
                texts.add(str(item["program"]["text"]))
                n_items += 1
        for path in base.rglob("manifest.json"):
            man = json.loads(path.read_text(encoding="utf-8"))
            cfg = man.get("config") or {}
            for key in (man.get("seed"), cfg.get("seed")):
                if isinstance(key, int):
                    seeds.add(key)
        cal = base / "calibrate.json"
        if cal.is_file():
            doc = json.loads(cal.read_text(encoding="utf-8"))
            if isinstance(doc.get("seed"), int):
                seeds.add(int(doc["seed"]))
    return ids, texts, seeds, n_items, problems


def assert_disjoint_from_calib(
    records: Sequence[dict[str, Any]],
    *,
    seed: int,
    calib_roots: Sequence[str | Path],
    allow_missing_calib: bool = False,
    echo: Callable[[str], None] | None = None,
) -> None:
    """Refuse overlap with calibration item_ids / program texts; else require a different seed.

    If any configured calib root is missing or holds no ``items.jsonl``, raise unless
    ``allow_missing_calib`` is set (loud warning, then check against whatever is present).
    """
    ids, texts, seeds, n_items, problems = calib_fingerprints(calib_roots)
    if problems:
        detail = (
            "calibration root(s) missing or hold no items.jsonl: "
            + ", ".join(problems)
        )
        if not allow_missing_calib:
            raise FileNotFoundError(detail)
        msg = f"WARNING: --allow-missing-calib: {detail}; checking against present roots only"
        if echo is not None:
            echo(msg)
        else:
            print(msg)
    if seeds and seed in seeds:
        raise AssertionError(f"gen seed {seed} collides with calibration seeds {sorted(seeds)}")
    hit_ids = sorted({r["item"]["item_id"] for r in records} & ids)
    hit_texts = sorted(
        {r["item"]["program"]["text"] for r in records} & texts, key=lambda t: t[:40]
    )
    if hit_ids or hit_texts:
        raise AssertionError(
            f"fresh items overlap calibration store: {len(hit_ids)} item_ids, "
            f"{len(hit_texts)} program texts"
        )
    msg = (
        f"checked against {n_items} calibration items, "
        f"{len(hit_ids)} overlapping ids, {len(hit_texts)} overlapping program texts"
    )
    if echo is not None:
        echo(msg)
    else:
        print(msg)


def generate_e0_items(
    cfg: dict[str, Any],
    *,
    out_dir: Path,
    n: int = N_DEV,
    seed: int = 0,
    split: str = "dev",
    commit: str,
    echo: Callable[[str], None] | None = None,
    max_draws: int = MAX_DRAWS,
    pairs: bool = False,
    calib_roots: Sequence[str | Path] | None = None,
    allow_missing_calib: bool = False,
) -> E0GenResult:
    """Accept ``n`` items and write ``items.jsonl.zst`` plus ``rejections.jsonl``.

    When ``pairs`` is true, also write ``pairs.jsonl.zst``: for every ``stale_wrong`` item,
    its ``note=none`` twin (identical otherwise) linked by ``pair_id``. The main E0 file
    and round-1 balance are unchanged.

    Test output is refused: that path appends to the pre-registration ledger.
    """
    if split == "test":
        raise ValueError("e0-items does not write the sealed test split")
    plan, rng = make_plan(cfg, n, seed, split)
    records: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    seen: set[str] = set()
    with Oracle() as oracle:
        for index, slot in enumerate(plan.slots, start=1):
            spec = plan.families[(slot.template_id, slot.distractors, slot.alias_hops)]
            record, dropped = build_until(
                oracle, spec, slot, rng, cfg, split, commit, seen, max_draws=max_draws
            )
            rejections.extend(dropped)
            if record is None:
                raise RuntimeError(
                    f"gave up on {slot.template_id} note={slot.note} dose={slot.dose} "
                    f"after {max_draws} draws ({dropped[-1]['reason'] if dropped else 'unknown'})"
                )
            records.append(record)
            if echo and index % 100 == 0:
                echo(f"{index}/{n} items")
        pair_rows: list[dict[str, Any]] = []
        if pairs:
            pair_rows = emit_attribution_pairs(records, oracle, commit=commit)
            if echo:
                echo(f"pairs: {len(pair_rows)} rows "
                     f"({sum(1 for r in pair_rows if r.get('pair_role') == 'stale_wrong')} stale_wrong twins)")
    roots = list(calib_roots) if calib_roots is not None else (
        list(cfg.get("calib_roots") or DEFAULT_CALIB_ROOTS) if cfg.get("assert_disjoint_calib") else []
    )
    if roots:
        assert_disjoint_from_calib(
            records,
            seed=seed,
            calib_roots=roots,
            allow_missing_calib=allow_missing_calib,
            echo=echo,
        )
    files: dict[str, Path] = {}
    files["items"] = write_split_file(split, out_dir, "items.jsonl.zst", zstd_jsonl(records))
    log = "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rejections)
    files["rejections"] = write_split_file(split, out_dir, "rejections.jsonl", log.encode("utf-8"))
    if pairs:
        files["pairs"] = write_split_file(split, out_dir, "pairs.jsonl.zst", zstd_jsonl(pair_rows))
    return E0GenResult(records, rejections, files, plan)


def read_item_rows(path: str | Path) -> list[dict[str, Any]]:
    """Rows from an e0-items file or from a directory that holds ``items.jsonl`` or ``items.jsonl.zst``."""
    p = Path(path)
    if p.is_dir():
        for name in ("items.jsonl.zst", "items.jsonl"):
            if (p / name).is_file():
                p = p / name
                break
        else:
            raise FileNotFoundError(f"no items.jsonl(.zst) in {p}")
    if not p.is_file():
        raise FileNotFoundError(f"item source not found: {p}")
    if p.name.endswith(".jsonl.zst") or p.suffix == ".zst":
        return read_zstd_jsonl(p)
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def note_summary(slots: Sequence[Slot]) -> dict[str, int]:
    return dict(Counter(s.note for s in slots))


def dry_run_report(cfg: dict[str, Any], *, n: int = N_DEV, seed: int = 0, split: str = "dev") -> list[str]:
    """Balance counts and a zero cost. Nothing is executed and nothing is written."""
    plan, _ = make_plan(cfg, n, seed, split)
    notes = Counter(s.note for s in plan.slots)
    noted = notes["stale_wrong"] + notes["stale_correct"]
    half = notes["stale_correct"] / noted if noted else 0.0
    counts = cell_counts(plan.slots)
    span = max(counts.values()) - min(counts.values()) if counts else 0
    forms = Counter(s.value_form for s in plan.slots)
    dists = Counter(s.distractors for s in plan.slots)
    hops = Counter(s.alias_hops for s in plan.slots)
    templates = Counter(s.template_id for s in plan.slots)
    legacy = legacy_grid(cfg)
    dist_order = DISTRACTORS if legacy else tuple(sorted(dists))
    hop_order = HOPS if legacy else tuple(sorted(hops))
    lines = [
        f"e0-items dry run: {len(plan.slots)} {split} items, {len(plan.families)} families "
        "(no programs executed, no files written, no API)",
        "  notes            " + " ".join(f"{name}={notes[name]}" for name in ("none", "stale_wrong", "stale_correct")),
        f"  noted            stale_correct is {half:.1%} of noted items",
        "  value_form       " + " ".join(f"{name}={forms[name]}" for name in sorted(forms)),
        "  distractors      " + " ".join(f"{k}={dists[k]}" for k in dist_order),
        "  alias_hops       " + " ".join(f"{k}={hops[k]}" for k in hop_order),
        f"  templates        {len(templates)} ({', '.join(f'{k}={templates[k]}' for k in sorted(templates))})",
        f"  families         {len(plan.families)} (each hashes into {split})",
        f"  family_keys      {', '.join(f'{t}|d={d}|h={h}' for t, d, h in sorted(plan.families))}",
        f"  cell balance     max-min {span} on the full grid ({len(counts)} cells)",
        "  cost             Rs 0 (CPU planner only; no GPU and no paid API)",
    ]
    if not legacy:
        dose_vals = sorted({s.dose for s in plan.slots if s.note != "none"})
        extra = ["  doses            " + " ".join(str(d) for d in dose_vals)]
        buckets = sorted({(s.line_lo, s.line_hi) for s in plan.slots if s.line_lo is not None})
        if buckets:
            extra.append("  line_buckets     " + " ".join(f"{lo}-{hi}" for lo, hi in buckets))
        pooled = pooled_bucket_dists(cfg)
        if pooled is not None:
            extra.append(
                "  e0_cells         "
                + " ".join(f"{lo}-{hi}×d={dist}" for (lo, hi), dist in pooled)
            )
        if cfg.get("note_mix") is not None:
            extra.append("  note_mix         " + " ".join(f"{k}={notes[k]}" for k in ("none", "stale_wrong", "stale_correct")))
        lines = lines[:-1] + extra + lines[-1:]
    return lines
