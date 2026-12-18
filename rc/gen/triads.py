"""Triad builder (runbook S2.5): recipient, donors D1 to D3, rivals, distinctness and token alignment.

``TriadBuilder.build`` draws up to 50 candidate triads for one family and returns the first that survives:

1. a recipient cell with ``target = B`` (a record other than the queried one) drawn inside the family and the split's
   value partition;
2. donors D1 (target A, start s1, inc k1), D2 (A, s2 + k2 = s1 + k1, k2 != k1), D3 (A, k1, start s3 != s1);
3. the oracle runs the recipient, the donors and every rival edit under every operator (``rc.gen.rivals``);
4. an operator is *usable* when distinctness and the signature rules hold for it (``rc.gen.distinct``); the triad
   needs at least one usable operator from the split's pool (held-out operators for dev and test, training operators
   for train) and is rendered with one of them, chosen at random;
5. the recipient and each donor must have equal per-line token counts (``rc.gen.align``).

Every rejected draw is recorded with its reason (``collision:<a>=<b>``, ``signature:<rule>``, ``align:<where>``), and
``RejectionStats`` turns the records into per-template rates. Stale notes are always ``stale_wrong``: a ``stale_correct``
note equals the recipient's true value, so the ``stale_note`` rival would equal ``none`` for every operator.
"""
from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from rc.gen.align import AlignResult, check_alignment, tokenizer_spec
from rc.gen.distinct import check_operator
from rc.gen.factors import sample_cell
from rc.gen.oracle import Oracle, Trace
from rc.gen.render import render_program
from rc.gen.rivals import DONORS, compute_rivals, donor_probe, screen_collides, screen_values
from rc.gen.schema import OPERATORS, FactorCell, FamilySpec, Item, Triad, family_id_of, item_id_of
from rc.gen.splits import value_ok_for
from rc.gen.templates import get_template
from rc.gen.templates.base import replace_cell
from rc.run.prompts import PROMPT_ID

MAX_DRAWS = 50
SCREEN_TRIES = 200
TRAIN_OPERATOR_REASON = "collision:value=donor_copy"
VALUE_FORMS = ("computed", "written")


def operators_for(split: str, cfg: dict[str, Any]) -> list[str]:
    return list(cfg["operators"]["train" if split == "train" else "heldout"])


def balanced_value_forms(n: int, rng: random.Random) -> list[str]:
    """Return ``n`` value forms with counts differing by at most one (E2 within-family balance).

    The first ``ceil(n/2)`` slots are one form and the rest the other, then the list is shuffled so
    consecutive builds do not always share a form. Used by ``generate_items`` for every split.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return []
    first = rng.choice(VALUE_FORMS)
    other = VALUE_FORMS[1 - VALUE_FORMS.index(first)]
    high = (n + 1) // 2
    forms = [first] * high + [other] * (n - high)
    rng.shuffle(forms)
    return forms


def value_form_counts(forms: list[str] | tuple[str, ...]) -> dict[str, int]:
    """Count written and computed; unknown forms are ignored."""
    c = Counter(f for f in forms if f in VALUE_FORMS)
    return {vf: int(c.get(vf, 0)) for vf in VALUE_FORMS}


def value_forms_balanced(forms: list[str] | tuple[str, ...]) -> bool:
    """True when written and computed counts differ by at most one (and both appear when n >= 2)."""
    counts = value_form_counts(forms)
    n = sum(counts.values())
    if n != len(forms):
        return False
    if n < 2:
        return True
    return abs(counts["written"] - counts["computed"]) <= 1 and min(counts.values()) >= 1


def tracked_names(cell: FactorCell) -> list[str]:
    """Globals the trace records: the store, every alias, the copy and its alias, and the snapshot."""
    from rc.gen.templates import is_tier2
    from rc.gen.templates.engine import RecordTemplate

    tpl = get_template(cell.template_id)
    if is_tier2(cell.template_id):
        # Tier 2: table, cache and alias handles (see emit_tail in a1_paths).
        from rc.gen.templates.a1_paths import A1_NAMES
        from rc.gen.templates.a1_paths import Names as Tier2Names
        from rc.gen.templates.a4_dp import A4_NAMES
        from rc.gen.templates.a8_vm import A8_NAMES

        t2: Tier2Names
        if cell.family == "A1":
            t2 = A1_NAMES[cell.names_pool]
        elif cell.family == "A4":
            t2 = A4_NAMES[cell.template_id][cell.names_pool]
        else:
            t2 = A8_NAMES[cell.names_pool]
        handles = [f"{t2.handle}{h}" for h in range(1, cell.alias_hops + 1)]
        return [t2.table, t2.data, t2.cache, *handles]
    assert isinstance(tpl, RecordTemplate)
    variant = tpl.variant_of(cell)
    t1 = tpl.names(variant)
    return [tpl.store(variant), *t1.handles[: cell.alias_hops], t1.snap, t1.snap_alias, t1.cur]


@dataclass(frozen=True)
class BuiltTriad:
    triad: Triad
    traces: tuple[Trace, ...] = ()


@dataclass(frozen=True)
class Draw:
    """The outcome of one candidate triad."""

    template_id: str
    family_id: str
    split: str
    accepted: bool
    reason: str | None
    stage: str  # "distinct", "align" or "accepted"
    operator: str | None
    op_reasons: dict[str, str]
    cell: dict[str, Any]

    def record(self, draw_index: int) -> dict[str, Any]:
        return {
            "split": self.split, "template_id": self.template_id, "family_id": self.family_id, "draw": draw_index,
            "accepted": self.accepted, "stage": self.stage, "reason": self.reason, "operator": self.operator,
            "operator_reasons": self.op_reasons, "recipient": self.cell,
        }


@dataclass
class RejectionStats:
    """Draw counts per template: attempts, accepted, rejected by stage and reason, and operator-combination drops."""

    attempts: Counter[str] = field(default_factory=Counter)
    accepted: Counter[str] = field(default_factory=Counter)
    reasons: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    combos: Counter[str] = field(default_factory=Counter)
    combos_rejected: Counter[str] = field(default_factory=Counter)
    failures: Counter[str] = field(default_factory=Counter)  # families that used all 50 draws without a triad
    families: Counter[str] = field(default_factory=Counter)

    def add(self, draw: Draw, n_operators: int) -> None:
        t = draw.template_id
        self.attempts[t] += 1
        self.combos[t] += n_operators
        self.combos_rejected[t] += len(draw.op_reasons)
        if draw.accepted:
            self.accepted[t] += 1
        else:
            self.reasons[t][_kind(draw.reason)] += 1

    def rate(self, template_id: str) -> float:
        n = self.attempts[template_id]
        return (n - self.accepted[template_id]) / n if n else 0.0

    def table(self) -> list[dict[str, Any]]:
        rows = []
        for t in sorted(self.attempts):
            rows.append(
                {
                    "template_id": t,
                    "draws": self.attempts[t],
                    "accepted": self.accepted[t],
                    "rejection_rate": round(self.rate(t), 4),
                    "collision": self.reasons[t]["collision"],
                    "signature": self.reasons[t]["signature"],
                    "align": self.reasons[t]["align"],
                    "operator_combo_rejection_rate": round(self.combos_rejected[t] / self.combos[t], 4) if self.combos[t] else 0.0,
                    "families_without_triad": self.failures[t],
                    "families": self.families[t],
                }
            )
        return rows


def _kind(reason: str | None) -> str:
    return (reason or "").split(":", 1)[0]


class TriadBuilder:
    def __init__(
        self,
        oracle: Oracle,
        tok: Any | None,
        cfg: dict[str, Any],
        generator_commit: str,
        *,
        trace: bool = False,
        tokenizer_revision: str | None = None,
    ) -> None:
        self.oracle = oracle
        self.tok = tok
        self.cfg = cfg
        self.commit = generator_commit
        self.trace = trace
        self.tokenizer_revision = tokenizer_revision or tokenizer_spec()[1]
        self.screen_redraws = 0

    # ---- numbers ----
    def sample_numbers(
        self,
        spec: FamilySpec,
        split: str,
        rng: random.Random,
        value_form: str | None = None,
    ) -> tuple[FactorCell, dict[str, FactorCell]]:
        """Draw a recipient and donors, redrawing until the screen (``rivals.screen_values``) finds no obvious coincidence.

        Screen redraws are not rejections: they cost microseconds and nothing was executed for them. They are counted
        in ``self.screen_redraws`` so the report can show how often the screen fired. After ``SCREEN_TRIES`` the last
        draw is handed to the oracle anyway, which is the authority.
        ``value_form`` forces written or computed when set (E2 within-family balance).
        Tier 2 resolves ``note_value`` by executing a NOTE-free probe (templates never invent it) and skips the
        linear screen (algorithm state is not start+inc).
        """
        if value_form is not None and value_form not in VALUE_FORMS:
            raise ValueError(f"value_form must be one of {VALUE_FORMS}, got {value_form!r}")
        from rc.gen.templates import is_tier2

        family = spec.template_id.split(".")[0]
        pool_ops = operators_for(split, self.cfg)
        value_ok = value_ok_for(split)
        tpl = get_template(spec.template_id)
        tier2 = is_tier2(spec.template_id)
        for attempt in range(SCREEN_TRIES):
            recipient = sample_cell(
                family, rng, self.cfg, split, spec=spec, recipient=True, operator=pool_ops[0], value_ok=value_ok,
                value_form=value_form,
            )
            if tier2:
                # Do not mutate structural fields (consumer is part of family_id). Tier 2 families are FRESH.
                # stale_correct collapses stale_note into none, so triads only use none or stale_wrong.
                if recipient.consumer != "FRESH":
                    continue
                if recipient.note not in ("none", "stale_wrong"):
                    recipient = recipient.model_copy(
                        update={"note": "stale_wrong", "dose": max(1, recipient.dose), "note_value": None}
                    )
                recipient = self._resolve_tier2_note(tpl, recipient)
            donors = tpl.donor_cells(recipient, rng, value_ok)  # type: ignore[call-arg]
            if tier2:
                return recipient, donors
            other, delta = donor_probe(self.oracle, recipient, donors)
            if not screen_collides(screen_values(recipient, donors, other, delta)):
                return recipient, donors
            self.screen_redraws += 1
        return recipient, donors

    def _resolve_tier2_note(self, tpl: Any, cell: FactorCell) -> FactorCell:
        """Fill note_value by running a NOTE-free probe of the cell (oracle is the authority)."""
        import contextlib
        import io

        from rc.gen.templates.a1_paths import note_value_for

        if cell.note == "none":
            return cell
        probe = cell.model_copy(update={"note": "none", "dose": 0, "note_value": None})
        program = tpl.render(probe)
        ns: dict[str, Any] = {"__name__": "__main__"}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(program.text, "<program>", "exec"), ns)  # noqa: S102  — generated program text
        cache_line = program.text.splitlines()[program.lines["cache"] - 1]
        cache_name, state_expr = cache_line.split(" = ", 1)
        stale = ns[cache_name]
        fresh = eval(state_expr, ns)  # noqa: S307  — expression from our own template
        value = note_value_for(cell.note, cell.consumer, int(stale), int(fresh))
        return cell.model_copy(update={"note_value": value})


    # ---- one candidate ----
    def draw(
        self,
        spec: FamilySpec,
        split: str,
        rng: random.Random,
        value_form: str | None = None,
    ) -> tuple[Draw, BuiltTriad | None]:
        cfg = self.cfg
        pool_ops = operators_for(split, cfg)
        recipient, donors = self.sample_numbers(spec, split, rng, value_form=value_form)
        runs = compute_rivals(self.oracle, recipient, donors, OPERATORS)
        # Prefer the family's declared id so Tier 2 depth/slot stay aligned with the split assignment.
        fid = spec.family_id
        if family_id_of(recipient) != fid:
            raise RuntimeError(
                f"cell family_id {family_id_of(recipient)} != spec family_id {fid} for {spec.template_id}"
            )

        op_reasons = {}
        for op in OPERATORS:
            reason = check_operator(runs.rivals[op])
            if reason is not None:
                op_reasons[op] = reason
        usable = [op for op in OPERATORS if op not in op_reasons]
        candidates = [op for op in pool_ops if op in usable]
        cell_json = recipient.model_dump(mode="json")

        def drawn(accepted: bool, reason: str | None, stage: str, operator: str | None) -> Draw:
            return Draw(spec.template_id, fid, split, accepted, reason, stage, operator, op_reasons, cell_json)

        if not candidates:
            # On the training operator donor_copy equals value by definition; that says nothing about this draw, so it
            # only names the rejection when it is the only reason there is.
            informative = [op_reasons[op] for op in pool_ops if op_reasons[op] != TRAIN_OPERATOR_REASON]
            reasons = Counter(informative or [op_reasons[op] for op in pool_ops])
            return drawn(False, reasons.most_common(1)[0][0], "distinct", None), None

        op = rng.choice(candidates)
        cells = {"R": replace_cell(recipient, operator=op), **{d: replace_cell(donors[d], operator=op) for d in DONORS}}
        programs = {name: render_program(c) for name, c in cells.items()}
        if self.tok is None:
            # Only for tests that exercise distinctness without a tokenizer; such triads say so (token_aligned=False).
            aligned = AlignResult(False, None, {})
        else:
            prompt_id = str(self.cfg.get("prompt_id", PROMPT_ID))
            aligned = check_alignment(
                self.tok, programs["R"], {d: programs[d] for d in DONORS}, prompt_id=prompt_id,
            )
            if not aligned.ok:
                return drawn(False, aligned.reason, "align", op), None

        answers = runs.answers[op]
        items: dict[str, Item] = {}
        traces: list[Trace] = []
        for name, cell in cells.items():
            program = programs[name].model_copy(update={"answer": answers[name]})
            item_id = item_id_of(program.text, cell)
            if self.trace:
                trace = self.oracle.run(program, item_id, track=tracked_names(cell))
                if trace.answer != answers[name]:
                    raise RuntimeError(f"traced run disagrees with the untraced run for {item_id}")
                traces.append(trace)
            items[name] = Item(
                item_id=item_id, split=split, family_id=fid, cell=cell, program=program,
                generator_commit=self.commit, trace_path="traces.parquet" if self.trace else None,
            )
        triad_id = hashlib.sha256("|".join(items[n].item_id for n in ("R", *DONORS)).encode()).hexdigest()[:16]
        triad = Triad(
            triad_id=triad_id, split=split, family_id=fid, operator=op,
            recipient=items["R"], donors={d: items[d] for d in DONORS},
            rivals={o: {r: dict(v) for r, v in runs.rivals[o].items()} for o in OPERATORS},
            valid_operators=usable, token_aligned=aligned.ok, tokenizer_revision=self.tokenizer_revision,
            positions=aligned.positions, generator_commit=self.commit,
        )
        return drawn(True, None, "accepted", op), BuiltTriad(triad, tuple(traces))

    # ---- one family ----
    def build(
        self,
        spec: FamilySpec,
        split: str,
        rng: random.Random,
        stats: RejectionStats | None = None,
        log: list[dict[str, Any]] | None = None,
        max_draws: int = MAX_DRAWS,
        value_form: str | None = None,
    ) -> BuiltTriad | None:
        """Up to ``max_draws`` candidates; the first accepted one is returned, or None after logging the failure.

        ``value_form`` forces written or computed on every candidate (used to balance E2 pools within a family).
        """
        n_ops = len(OPERATORS)
        if stats is not None:
            stats.families[spec.template_id] += 1
        for i in range(max_draws):
            draw, built = self.draw(spec, split, rng, value_form=value_form)
            if stats is not None:
                stats.add(draw, n_ops)
            if log is not None and not draw.accepted:
                log.append(draw.record(i))
            if built is not None:
                return built
        if stats is not None:
            stats.failures[spec.template_id] += 1
        if log is not None:
            log.append(
                {
                    "split": split, "template_id": spec.template_id, "family_id": spec.family_id,
                    "accepted": False, "stage": "failure", "reason": f"no triad in {max_draws} draws",
                    "value_form": value_form,
                }
            )
        return None
