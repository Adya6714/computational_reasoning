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

    units      S7.2  pick per_family triads per dev family, one unit each, under the operator the items were rendered with
    sweep      S7.3  every layer x {pos_update, pos_read, pos_pre_answer} x {resid, attn, mlp}, D1 to D3 patched
                     into R, teacher-forced margins only; shardable by layer (layer % n == i)
    localize   S7.3 to S7.5  top_k sweep sites plus DAS (rank 1, 4, 16 at the top das.top_sites (layer, position)
                     pairs, trained on training-operator units) with free generation, teacher-forced margins and
                     every control; applies the pre-specified site rule and proposes sites.yaml
    write-sites      S7.5  copy the proposal (and any DAS basis) into prereg/
    test       S7.7  the frozen site only, on the sealed test units opened through rc.analysis.sealed.open_test
    cmap             cross-model patch (Prakash et al. 2402.14811): base activations at one site patched into
                     the trained model, and the reverse; labels from rc.analysis.triad_rule
    estimate         dry-run pass, token and rupee count for every stage (also ``--dry-run`` on each stage)

Every command accepts ``--adapter``, an E4 LoRA directory loaded by ``rc.run.model.load_adapter``.
The site and the triad file do not depend on the adapter, so the same frozen site and the same triads
run on the base model and on every BIND, SHUF and NEUTRAL checkpoint.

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
import random
import re
import shutil
import time
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer
import yaml

from rc.analysis import triad_rule
from rc.analysis.stats import family_bootstrap, lofo_range
from rc.common.hashing import sha256_file
from rc.common.manifest import MANIFEST_NAME, ROOT, finish_manifest, write_manifest
from rc.gen.schema import Program, Triad
from rc.gen.triads import VALUE_FORMS, balanced_value_forms
from rc.run import hooks
from rc.run.generate import parse_int, stop_ids
from rc.run.prompts import PROMPT_ID, encode, render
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
CMAP_DIRECTIONS = ("base_into_trained", "trained_into_base")
E4_ARMS = ("BIND", "SHUF", "NEUTRAL")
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

# Only this experiment name may disable the recipient-correct filter (CPU/Pythia plumbing).
PREFLIGHT_EXPERIMENT = "e2_preflight_test"
_BYPASS_BANNER = (
    "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
    "WARNING: TEST-ONLY bypass of the recipient-correct filter is ENABLED.\n"
    "Pythia/CPU plumbing only — real campaigns MUST keep filter_recipients: true.\n"
    "Requires experiment: e2_preflight_test and test_only.bypass_recipient_filter: true.\n"
    "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
)

DEFAULTS: dict[str, Any] = {
    "seed": 0,
    "experiment": "e2",
    "filter_recipients": True,
    "test_only": {"bypass_recipient_filter": False},
    "positions": list(POSITIONS),
    "kinds": list(KINDS),
    "top_k": 10,
    "random_seeds": hooks.N_CONTROL_SEEDS,
    "non_candidate_lines": ["note_1", "snap"],
    "conditions": list(CONDITIONS),
    "prediction_controls": {
        "enabled": True,
        "conditions": list(PREDICTION_CONTROLS),
        "source": "derived",
    },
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
        "n_units": 120,
        "n_test_units": 120,
        "n_train_units": 180,
    },
}


def resolve_filter_recipients(cfg: dict[str, Any], log: Callable[[str], None] = print) -> bool:
    """Whether to keep only recipients that match the oracle under a clean forward.

    Disabling the filter requires ALL of:
      - ``experiment: e2_preflight_test``
      - ``filter_recipients: false``
      - ``test_only.bypass_recipient_filter: true``
    Any other combination that would skip filtering raises ``ValueError`` so non-test
    campaign YAMLs cannot silently opt out.
    """
    want_filter = bool(cfg.get("filter_recipients", True))
    test_only = cfg.get("test_only") or {}
    if not isinstance(test_only, dict):
        raise ValueError("test_only must be a mapping when present")
    bypass = bool(test_only.get("bypass_recipient_filter", False))
    experiment = str(cfg.get("experiment", "e2"))

    if want_filter and not bypass:
        return True
    if (
        not want_filter
        and bypass
        and experiment == PREFLIGHT_EXPERIMENT
    ):
        log(_BYPASS_BANNER)
        return False
    raise ValueError(
        "recipient-filter bypass refused: set experiment: e2_preflight_test, "
        "filter_recipients: false, and test_only.bypass_recipient_filter: true "
        f"(got experiment={experiment!r}, filter_recipients={want_filter}, bypass={bypass})"
    )


# ---------------------------------------------------------------------------------------------------------------
# Unit schema, distinctness, IO and the S7.2 selection
# ---------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Triad helpers – extract the fields that the E2 engine needs from a Triad.
# ---------------------------------------------------------------------------


def _all_predictions_for(triad: Triad, op: str) -> dict[str, list[int]]:
    """All rival predictions for *op* reshaped as ``{rival: [D1, D2, D3]}``."""
    rivals = triad.rivals[op]
    return {r: [rivals[r][d] for d in DONORS] for r in rivals}


def _predictions_for(triad: Triad, op: str) -> dict[str, list[int]]:
    """Standard rival predictions (value/instruction/binding/none) for *op*."""
    rivals = triad.rivals[op]
    return {r: [rivals[r][d] for d in DONORS] for r in RIVALS if r in rivals}


def _predictions(triad: Triad) -> dict[str, list[int]]:
    """Standard rival predictions for the triad's own operator."""
    return _predictions_for(triad, triad.operator)


def _triad_programs(triad: Triad) -> dict[str, Program]:
    """Recipient and donor programs."""
    d: dict[str, Program] = {"recipient": triad.recipient.program}
    d.update({k: item.program for k, item in triad.donors.items()})
    return d


def _triad_meta(t: Triad) -> dict[str, Any]:
    return dict(unit_id=make_unit_id(t.triad_id, t.operator), triad_id=t.triad_id,
                family_id=t.family_id, operator=t.operator,
                value_form=t.recipient.cell.value_form,
                template_id=t.recipient.cell.template_id)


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


def _item_from_row(row: dict[str, Any]):
    from rc.gen.schema import Item

    fields = ("item_id", "split", "family_id", "cell", "program", "generator_commit", "trace_path")
    return Item.model_validate({k: row[k] for k in fields if k in row})


def _sibling_items_names(triads_name: str) -> tuple[str, ...]:
    """Item filenames that sit beside a generated triads file, derived from that file's prefix.

    ``triads.jsonl.zst`` pairs with ``items.jsonl.zst`` / ``items.jsonl``. A sealed prefix such as
    ``short_v2_triads.jsonl.zst`` pairs only with ``short_v2_items.jsonl.zst`` / ``short_v2_items.jsonl``.
    An unprefixed items file is never a fallback for a prefixed triads file.
    """
    name = Path(triads_name).name
    if name.endswith(".jsonl.zst"):
        stem, suffixes = name[: -len(".jsonl.zst")], (".jsonl.zst", ".jsonl")
    elif name.endswith(".jsonl"):
        stem, suffixes = name[: -len(".jsonl")], (".jsonl", ".jsonl.zst")
    else:
        raise ValueError(f"{triads_name}: generated triads need a .jsonl or .jsonl.zst name")
    if "triads" not in stem:
        raise ValueError(f"{triads_name}: cannot derive the sibling items name from {stem!r}")
    items_stem = stem.replace("triads", "items")
    return tuple(f"{items_stem}{suffix}" for suffix in suffixes)


def _sibling_items_path(path: Path) -> Path:
    """Return the prefixed sibling items file, never an unprefixed items file as a fallback."""
    expected = _sibling_items_names(path.name)
    for name in expected:
        candidate = path.parent / name
        if candidate.is_file():
            return candidate
    raise ValueError(f"{path}: generated triads need {expected[0]} beside them")


def _triads_from_generated(path: Path, rows: list[dict[str, Any]]) -> list[Triad]:
    """Rebuild full Triads from ``rc gen items`` output (triad rows plus sibling items)."""
    items_path = _sibling_items_path(path)
    if items_path.suffix == ".zst":
        from rc.gen.splits import read_zstd_jsonl

        item_rows = read_zstd_jsonl(items_path)
    else:
        item_rows = [json.loads(line) for line in items_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id: dict[str, Any] = {}
    for row in item_rows:
        by_id[str(row["item_id"])] = _item_from_row(row)
    out = []
    for row in rows:
        tid = str(row["triad_id"])
        try:
            recipient = by_id[str(row["recipient_id"])]
            donors = {d: by_id[str(row["donor_ids"][d])] for d in DONORS}
        except KeyError as exc:
            raise ValueError(f"{path}: missing item for triad {tid}: {exc}") from exc
        out.append(Triad(
            triad_id=tid, split=row["split"], family_id=row["family_id"], operator=row["operator"],
            recipient=recipient, donors=donors, rivals=row["rivals"], valid_operators=row["valid_operators"],
            token_aligned=row["token_aligned"], tokenizer_revision=row["tokenizer_revision"],
            positions=row["positions"], generator_commit=row["generator_commit"],
        ))
    return out


def resolve_units_path(path: str | Path) -> Path:
    """Units path as given, or the same path under the repository root when the relative file is absent."""
    p = Path(path)
    if p.is_file():
        return p
    alt = ROOT / p
    return alt if alt.is_file() else p


def load_dev_units(cfg: dict[str, Any]) -> list[Triad]:
    """Every unit in ``cfg["dev_units"]``. ``cost.n_units`` is a dry-run default and never caps the pool."""
    return read_triads(resolve_units_path(cfg["dev_units"]))


def units_file_count(path: str | Path | None) -> int | None:
    """Number of units in a units file, or None when the path is unset or the file is absent."""
    if not path:
        return None
    resolved = resolve_units_path(path)
    if not resolved.is_file():
        return None
    return len(read_triads(resolved))


def read_triads(path: str | Path) -> list[Triad]:
    """Triads from a JSONL file, zstd-compressed when the name ends in .zst.

    Full E2 unit files store recipient and donors. ``rc gen items`` writes triad rows without them;
    those are rejoined with the sibling items file.
    """
    p = Path(path)
    raw = p.read_bytes()
    if p.suffix == ".zst":
        import zstandard

        raw = zstandard.ZstdDecompressor().decompress(raw, max_output_size=1 << 31)
    lines = [line for line in raw.decode("utf-8").splitlines() if line.strip()]
    parsed = [json.loads(line) for line in lines]
    if parsed and "recipient" not in parsed[0]:
        triads = _triads_from_generated(p, parsed)
    else:
        triads = [Triad.model_validate(row) for row in parsed]
    keys = [(t.triad_id, t.operator) for t in triads]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{p}: duplicate (triad_id, operator) pairs")
    return triads


def write_triads(triads: Iterable[Triad], path: str | Path) -> Path:
    """Write triads as JSONL (zstd when the name ends in .zst); refuses to overwrite."""
    p = Path(path)
    data = "".join(t.model_dump_json() + "\n" for t in triads).encode("utf-8")
    if p.suffix == ".zst":
        import zstandard

        data = zstandard.ZstdCompressor(level=10).compress(data)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "xb") as f:
        f.write(data)
    return p


def _rank(*parts: object) -> str:
    return hashlib.sha256(":".join(str(x) for x in parts).encode("utf-8")).hexdigest()


def resolve_unit_operators(spec: str) -> tuple[str, ...]:
    """``heldout`` (default), ``train``, or a comma-separated operator list."""
    key = spec.strip().lower()
    if key in ("heldout", "held-out", "held_out", ""):
        return HELDOUT_OPERATORS
    if key == "train":
        return TRAIN_OPERATORS
    parts = tuple(p.strip() for p in spec.split(",") if p.strip())
    known = set(TRAIN_OPERATORS) | set(HELDOUT_OPERATORS)
    unknown = [p for p in parts if p not in known]
    if not parts or unknown:
        raise ValueError(f"unknown --operators {spec!r}; use train, heldout, or known operator names")
    return parts


def units_output_name(name: str | None, operators: str) -> str:
    """Output filename under --out. Training-operator DAS units default to triads_e2_train.jsonl.zst."""
    chosen = name if name else ("triads_e2_train.jsonl.zst" if operators.strip().lower() == "train" else UNITS_NAME)
    if Path(chosen).name != chosen or chosen in (".", "..") or "/" in chosen or "\\" in chosen:
        raise ValueError(f"--name must be a plain filename, got {chosen!r}")
    return chosen


def rendered_operator(triad: Triad) -> str:
    """Operator the items were rendered with (the cell operator written into the program)."""
    return str(triad.recipient.cell.operator)


def select_triads(
    triads: Sequence[Triad], split: str = "dev", per_family: int = 3, pick: int = 1,
    operators: Sequence[str] = HELDOUT_OPERATORS, seed: int = 0,
) -> tuple[list[Triad], dict[str, Any]]:
    """S7.2: per family, ``per_family`` triads, one unit each, under the rendered operator.

    ``pick`` is accepted for callers and forced to 1: each triad keeps the operator its items were
    rendered with. Held-out selection keeps a triad only when that operator is in
    ``HELDOUT_OPERATORS`` and in ``operators``. DAS training units keep only triads rendered with a
    ``TRAIN_OPERATOR``. Distinctness is re-run on ``rivals`` of the rendered operator. Triads are
    ordered by sha256 of (seed, triad id, operator) so the draw is reproducible and blind to
    outcomes. Within each family the selected triads are balanced across ``value_form`` (written vs
    computed) whenever both forms are available.
    """
    del pick  # one unit per triad
    rejections: Counter[str] = Counter()
    train_mode = bool(operators) and all(op in TRAIN_OPERATORS for op in operators)
    allowed = set(TRAIN_OPERATORS if train_mode else HELDOUT_OPERATORS) & set(operators)
    # family -> candidate key -> triad. Keys include the rendered operator so fixture triads that
    # share a triad_id across renderings stay distinct programs.
    passing: dict[str, dict[tuple[str, str], Triad]] = {}
    for t in triads:
        if t.split != split:
            continue
        rendered = rendered_operator(t)
        if t.operator != rendered:
            rejections["operator_mismatch"] += 1
            continue
        if rendered not in allowed:
            rejections["rendered_operator"] += 1
            continue
        if rendered not in t.valid_operators:
            rejections["not_valid_operator"] += 1
            continue
        preds = _predictions_for(t, rendered)
        reason = rejection_reason(preds)
        if reason:
            rejections[reason] += 1
            continue
        answer = t.recipient.program.answer
        if answer is not None and int(answer) != int(preds["none"][0]):
            rejections["answer_mismatch"] += 1
            continue
        key = (t.triad_id, rendered)
        passing.setdefault(t.family_id, {})[key] = t
    chosen: list[Triad] = []
    short: list[str] = []
    units_per_family: dict[str, int] = {}
    for fam in sorted(passing):
        by_form: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for key in sorted(passing[fam], key=lambda k: _rank(seed, k[0], k[1])):
            form = str(passing[fam][key].recipient.cell.value_form)
            by_form[form].append(key)
        target = Counter(balanced_value_forms(per_family, random.Random(seed ^ zlib.crc32(fam.encode()))))
        taken_keys: list[tuple[str, str]] = []
        for form in VALUE_FORMS:
            taken_keys.extend(by_form.get(form, [])[: int(target.get(form, 0))])
        if len(taken_keys) < per_family:
            seen = set(taken_keys)
            rest = [key for form in VALUE_FORMS for key in by_form.get(form, []) if key not in seen]
            taken_keys.extend(rest[: per_family - len(taken_keys)])
        taken = taken_keys[:per_family]
        for key in taken:
            chosen.append(passing[fam][key])
        units_per_family[fam] = len(taken)
        if len(taken) < per_family:
            short.append(fam)
    report = dict(split=split, per_family=per_family, pick=1, operators=list(operators), seed=seed,
                  n_families=len({t.family_id for t in chosen}), n_units=len(chosen),
                  units_per_family=units_per_family, families_short=short, rejections=dict(rejections))
    return chosen, report


# ---------------------------------------------------------------------------------------------------------------
# Token positions and per-unit activations
# ---------------------------------------------------------------------------------------------------------------


def cfg_prompt_id(cfg: dict[str, Any] | None = None) -> str:
    """Campaign ``prompt_id`` (default P1 when unset)."""
    if cfg is None:
        return PROMPT_ID
    return str(cfg.get("prompt_id", PROMPT_ID))


def cfg_thresholds_path(cfg: dict[str, Any] | None = None) -> str | None:
    """Optional campaign ``thresholds_file`` (repo-relative). None keeps the frozen default."""
    if not cfg:
        return None
    path = cfg.get("thresholds_file")
    return str(path) if path else None


LEGACY_TEST_TRIADS = frozenset({"triads_e2.jsonl.zst", "triads.jsonl.zst"})
V2_TEST_TRIADS = "short_v2_triads.jsonl.zst"


def require_v2_test_file(cfg: dict[str, Any]) -> str:
    """E2 test must open the sealed G0-v2 triad file, never the old long-program names."""
    name = str(cfg.get("triads_file") or "")
    if name in LEGACY_TEST_TRIADS or name != V2_TEST_TRIADS:
        raise ValueError(
            f"e2 test refuses {name!r}; expected sealed v2 file {V2_TEST_TRIADS!r} "
            "(never the old long-program test triads)"
        )
    return name


def program_positions(
    tok, prog: Program, prompt_id: str = PROMPT_ID, chat_template: str | None = None,
) -> tuple[list[int], dict[str, int]]:
    """Prompt token ids for ``prog`` and the named token positions (see module docstring)."""
    if chat_template is None:
        text = render(tok, prog.text, prompt_id=prompt_id)
    else:
        text = render(tok, prog.text, prompt_id=prompt_id, chat_template=chat_template)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    if ids != encode(tok, text):
        raise RuntimeError("offset tokenisation disagrees with rc.run.prompts.encode")
    offsets = [tuple(o) for o in enc["offset_mapping"]]
    body = prog.text.rstrip("\n")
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

    pos = {f"pos_{name}": token_at(line_end(n)) for name, n in prog.lines.items()}
    if "read" in prog.lines:
        n = prog.lines["read"]
        k = lines[n - 1].rfind(prog.query_expr)
        if k < 0:
            raise ValueError(f"query_expr {prog.query_expr!r} not on the read line")
        pos["pos_read"] = token_at(line_start[n - 1] + k + len(prog.query_expr) - 1)
    pos["pos_pre_answer"] = len(ids) - 1
    return ids, pos


@dataclass
class Prepared:
    """Token ids, named positions and captured site activations [P, d] for every program of one triad."""

    triad: Triad
    ids: dict[str, list[int]]
    pos: dict[str, dict[str, int]]
    acts: dict[str, dict[tuple[str, int], Any]]
    order: dict[str, list[str]]
    control_predictions: dict[str, dict[str, list[int]]] = field(default_factory=dict)
    filter_clean_rows: list[dict[str, Any]] | None = None

    def vec(self, role: str, site: str, layer: int, position: str):
        return self.acts[role][(site, layer)][self.order[role].index(position)]

    def has(self, roles: Iterable[str], position: str) -> bool:
        return all(position in self.pos.get(r, {}) for r in roles)


def _replace_query(prog: Program, new_query: str) -> Program:
    lines = prog.text.splitlines(keepends=True)
    n = int(prog.lines["read"])
    line = lines[n - 1]
    if prog.query_expr not in line:
        raise ValueError(f"query_expr {prog.query_expr!r} not on the read line")
    lines[n - 1] = line.replace(prog.query_expr, new_query, 1)
    return prog.model_copy(update={"text": "".join(lines), "query_expr": new_query})


def _other_key(triad: Triad) -> str:
    cell = triad.recipient.cell
    queried = cell.queried
    if cell.target and cell.target != queried:
        return str(cell.target)
    for key in cell.keys:
        if key != queried:
            return str(key)
    return str(queried)


def _unrelated_query(query: str, queried: str, other: str) -> str:
    if f'"{queried}"' in query:
        return query.replace(f'"{queried}"', f'"{other}"')
    if f"'{queried}'" in query:
        return query.replace(f"'{queried}'", f"'{other}'")
    return re.sub(rf"\b{re.escape(queried)}\b", other, query)


def _snapshot_queries(prog: Program) -> list[str]:
    """Snapshot read, plus the inner-key form used when the snapshot copies a nested mapping."""
    primary = _snapshot_query(prog)
    out = [primary]
    match = re.match(r"([A-Za-z_]\w*)\[[^\]]+\](.*)", primary)
    if match is not None and match.group(2):
        out.append(match.group(1) + match.group(2))
    return out


def _snapshot_program(prog: Program) -> tuple[Program, int]:
    last: Exception | None = None
    for query in _snapshot_queries(prog):
        try:
            rewritten = _replace_query(prog, query)
            return rewritten, _exec_int(rewritten.text)
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise RuntimeError(f"snapshot rewrite failed: {last}")


def _snapshot_query(prog: Program) -> str:
    if "snap" not in prog.lines:
        raise ValueError("program has no snap line")
    lines = prog.text.splitlines()
    snap_line = lines[int(prog.lines["snap"]) - 1].strip()
    match = re.match(r"([A-Za-z_]\w*)\s*=\s*(.+)", snap_line)
    if match is None:
        raise ValueError(f"cannot read snapshot assignment from {snap_line!r}")
    name, rhs = match.group(1), match.group(2).strip()
    query = prog.query_expr
    if rhs == query or rhs.endswith(query):
        return name
    if '["people"]' in query:
        return name + query.split('["people"]', 1)[1]
    lead = re.match(r"[A-Za-z_]\w*(.*)", query)
    if lead is None:
        return name
    return name + lead.group(1)


def _exec_int(text: str) -> int:
    from rc.gen.render import run_program

    return int(run_program(text))


def _repeat(value: int, n: int) -> list[int]:
    return [int(value)] * n


def derive_prediction_controls(
    triad: Triad,
) -> tuple[dict[str, Program], dict[str, dict[str, list[int]]], list[str]]:
    """Build unrelated, snapshot and reverse controls from one triad.

    Unrelated replaces the queried key with the other key. Snapshot reads the pre-update
    snapshot. Reverse scores R patched into D1. Predictions come from executing the rewritten
    programs. A control whose rewrite or execution fails is omitted and named in the failure list.
    """
    programs: dict[str, Program] = {}
    predictions: dict[str, dict[str, list[int]]] = {}
    failures: list[str] = []
    rec = triad.recipient.program
    queried = str(triad.recipient.cell.queried)
    other = _other_key(triad)

    try:
        unrelated_q = _unrelated_query(rec.query_expr, queried, other)
        unrelated = _replace_query(rec, unrelated_q)
        none = _exec_int(unrelated.text)
        values = []
        for name in DONORS:
            donor = triad.donors[name].program
            dq = _unrelated_query(donor.query_expr, queried, other)
            values.append(_exec_int(_replace_query(donor, dq).text))
        programs["unrelated"] = unrelated
        predictions["unrelated"] = {
            "none": _repeat(none, 3),
            "value": values,
            "instruction": _repeat(none, 3),
            "binding": _repeat(none, 3),
        }
    except Exception as exc:  # noqa: BLE001
        failures.append(f"unrelated: {exc}")

    try:
        snapshot, none = _snapshot_program(rec)
        values = []
        for name in DONORS:
            values.append(_snapshot_program(triad.donors[name].program)[1])
        programs["snapshot"] = snapshot
        predictions["snapshot"] = {
            "none": _repeat(none, 3),
            "value": values,
            "instruction": _repeat(none, 3),
            "binding": _repeat(none, 3),
        }
    except Exception as exc:  # noqa: BLE001
        failures.append(f"snapshot: {exc}")

    try:
        d1 = _exec_int(triad.donors["D1"].program.text)
        recipient = _exec_int(rec.text)
        predictions["reverse"] = {
            "none": [d1],
            "value": [recipient],
            "instruction": [d1],
            "binding": [recipient],
        }
    except Exception as exc:  # noqa: BLE001
        failures.append(f"reverse: {exc}")
    return programs, predictions, failures


def _control_sidecar(out: Path) -> Path:
    return out / "control_predictions.json"


def write_control_predictions(out: Path, unit_id: str, predictions: dict[str, dict[str, list[int]]]) -> None:
    path = _control_sidecar(out)
    data: dict[str, Any] = {}
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
    data[unit_id] = predictions
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_control_predictions(out: Path) -> dict[str, dict[str, dict[str, list[int]]]]:
    path = _control_sidecar(out)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(
    loaded,
    triad: Triad,
    layers: Sequence[int],
    sites: Sequence[str] = KINDS,
    control_programs: dict[str, Program] | None = None,
    control_predictions: dict[str, dict[str, list[int]]] | None = None,
    prompt_id: str = PROMPT_ID,
    derive_controls: bool = False,
) -> Prepared:
    """One capture pass per program at every named position, for ``sites`` at ``layers``."""
    import torch

    programs = _triad_programs(triad)
    derived_roles: set[str] = set()
    if control_programs:
        programs.update(control_programs)
    elif derive_controls:
        derived, derived_preds, _failures = derive_prediction_controls(triad)
        programs.update(derived)
        derived_roles = set(derived)
        if control_predictions is None:
            control_predictions = derived_preds
    ids, pos, acts, order = {}, {}, {}, {}
    for role, prog in programs.items():
        try:
            ids[role], pos[role] = program_positions(loaded.tok, prog, prompt_id=prompt_id)
        except Exception:
            if role in derived_roles:
                if control_predictions and role in control_predictions:
                    control_predictions = dict(control_predictions)
                    control_predictions.pop(role, None)
                continue
            raise
        order[role] = list(pos[role])
        store: dict = {}
        if layers:
            idx = [pos[role][n] for n in order[role]]
            with torch.no_grad(), ExitStack() as stack:
                for s in sites:
                    stack.enter_context(hooks.capture(loaded, s, list(layers), store, idx))
                loaded.model(input_ids=torch.tensor([ids[role]], device=loaded.device))
        acts[role] = {k: v[0] for k, v in store.items()}
    return Prepared(triad=triad, ids=ids, pos=pos, acts=acts, order=order,
                    control_predictions=control_predictions or {})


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


def pattern_table(triad: Triad, d: int) -> dict[str, int]:
    """Rival answers for donor d: the four patterns plus extra rivals (prefixed ``x:``)."""
    rivals = triad.rivals[triad.operator]
    table = {k: int(rivals[k][DONORS[d]]) for k in RIVALS if k in rivals}
    for k in rivals:
        if k not in RIVALS:
            table[f"x:{k}"] = int(rivals[k][DONORS[d]])
    return table


def control_table(control_preds: dict[str, dict[str, list[int]]], condition: str, d: int) -> dict[str, int]:
    return {k: int(v[d]) for k, v in control_preds[condition].items()}


def _rows(t: Triad, iv_meta: dict, condition: str, results: list[list[Result]], donors: Sequence[str],
          seeds: Sequence[int], position: str) -> list[dict[str, Any]]:
    out = []
    for g, res in enumerate(results):
        for i, r in enumerate(res):
            out.append(dict(**_triad_meta(t), **iv_meta, condition=condition, seed=int(seeds[g]), donor=donors[i],
                            donor_idx=i, position_used=position, gen_text=r.text, gen_value=r.value,
                            tf_logp=json.dumps(r.logp, sort_keys=True), tf_value=r.pick))
    return out


CLEAN_META = dict(intervention="clean", kind="none", layer=-1, position="none", rank=-1)


def clean_rows(engine: Engine, prep: Prepared) -> list[dict[str, Any]]:
    """Unpatched recipient: free generation and teacher-forced scores against each donor's rival table."""
    t, rec = prep.triad, prep.ids["recipient"]
    reqs = [Request(None, pattern_table(t, i)) for i in range(3)]
    res = engine.run(rec, len(rec) - 1, reqs, lambda v, g0, ng: nullcontext())
    return _rows(t, CLEAN_META, "clean", res, DONORS, [-1], "none")


def clean_rows_for_run(engine: Engine, prep: Prepared) -> list[dict[str, Any]]:
    """Clean rows for a run: the filter's stored rows when present, otherwise a fresh clean generation."""
    if prep.filter_clean_rows is not None:
        return [dict(row) for row in prep.filter_clean_rows]
    return clean_rows(engine, prep)


def recipient_oracle_answer(triad: Triad) -> int:
    """Oracle printed answer for the recipient: ``program.answer`` when set, else the ``none`` prediction."""
    ans = triad.recipient.program.answer
    if ans is not None:
        return int(ans)
    return int(_predictions(triad)["none"][0])


def recipient_clean_reason(prep: Prepared, rows: Sequence[Mapping[str, Any]]) -> str | None:
    """Why the clean_rows answers fail the recipient check, or None when the unit may be kept.

    All three clean answers must equal ``program.answer`` and the shared ``none`` prediction, and the
    clean generation label of those rows must be ``none``.
    """
    triad = prep.triad
    none = [int(x) for x in _predictions(triad)["none"]]
    answer = triad.recipient.program.answer
    ordered = sorted(rows, key=lambda r: int(r["donor_idx"]))
    answers = [r["gen_value"] for r in ordered]
    if answer is None:
        return "missing_program_answer"
    if len(none) != 3 or none[0] != none[1] or none[1] != none[2]:
        return "none_predictions_unequal"
    if len(answers) != 3 or any(a is None for a in answers):
        return "clean_answer_unparsed"
    parsed = [int(a) for a in answers]
    if any(a != int(answer) for a in parsed):
        return "clean_answer_differs_from_program_answer"
    if any(a != none[0] for a in parsed):
        return "clean_answer_differs_from_none"
    uid = make_unit_id(triad.triad_id, triad.operator)
    try:
        labels = label_table(pd.DataFrame(list(rows)), {uid: triad})
    except (ValueError, KeyError):
        return "clean_label_error"
    if len(labels) == 0 or any(lab != "none" for lab in labels["gen_label"]):
        return "clean_gen_label_not_none"
    return None


def recipient_matches_oracle(engine: Engine, prep: Prepared) -> tuple[bool, int | None]:
    """Run the clean_rows path and keep the unit only when all three answers match the oracles."""
    rows = clean_rows(engine, prep)
    prep.filter_clean_rows = rows
    reason = recipient_clean_reason(prep, rows)
    values = [r["gen_value"] for r in sorted(rows, key=lambda r: int(r["donor_idx"]))]
    value = None if not values or values[0] is None else int(values[0])
    return reason is None, value


def _recipient_filter_applied(out: Path) -> bool:
    path = out / "recipient_filter.json"
    if not path.exists():
        return False
    filt = json.loads(path.read_text(encoding="utf-8"))
    return not bool(filt.get("skipped"))


def assert_clean_gen_labels_none(labels: Any) -> None:
    """Raise unless every clean row's ``gen_label`` is ``none``. Names the offending unit ids."""
    if labels is None or len(labels) == 0 or "condition" not in labels.columns:
        raise RuntimeError("clean gen_label check found no labelled rows")
    clean = labels[labels["condition"] == "clean"]
    if len(clean) == 0:
        raise RuntimeError("clean gen_label check found no clean rows")
    bad = sorted({str(uid) for uid, lab in zip(clean["unit_id"], clean["gen_label"], strict=True) if lab != "none"})
    if bad:
        raise RuntimeError("clean gen_label is not 'none' for units: " + ", ".join(bad))


def check_kept_clean_labels(kept: Sequence[Prepared]) -> None:
    """Require every kept unit's stored clean ``gen_label`` to be ``none``. Does not generate again."""
    if not kept:
        return
    rows: list[dict[str, Any]] = []
    by_id: dict[str, Triad] = {}
    missing: list[str] = []
    for prep in kept:
        t = prep.triad
        uid = make_unit_id(t.triad_id, t.operator)
        by_id[uid] = t
        if prep.filter_clean_rows is None:
            missing.append(uid)
            continue
        rows.extend(prep.filter_clean_rows)
    if missing:
        raise RuntimeError("clean gen_label check found no stored clean rows for units: " + ", ".join(sorted(missing)))
    assert_clean_gen_labels_none(label_table(pd.DataFrame(rows), by_id))


def filter_competent_recipients(
    engine: Engine,
    prepared: Sequence[Prepared],
    log: Callable[[str], None] = print,
) -> tuple[list[Prepared], dict[str, Any]]:
    """Keep triads whose clean_rows answers equal the oracle; report excluded counts, ids and reasons."""
    kept: list[Prepared] = []
    excluded_by_family: Counter[str] = Counter()
    total_by_family: Counter[str] = Counter()
    excluded: list[dict[str, Any]] = []
    for prep in prepared:
        fam = prep.triad.family_id
        total_by_family[fam] += 1
        uid = make_unit_id(prep.triad.triad_id, prep.triad.operator)
        rows = clean_rows(engine, prep)
        prep.filter_clean_rows = rows
        reason = recipient_clean_reason(prep, rows)
        if reason is None:
            kept.append(prep)
        else:
            prep.filter_clean_rows = None
            excluded_by_family[fam] += 1
            excluded.append({
                "unit_id": uid,
                "family_id": fam,
                "reason": reason,
                "answers": [r["gen_value"] for r in sorted(rows, key=lambda r: int(r["donor_idx"]))],
            })
    check_kept_clean_labels(kept)
    n_total = len(prepared)
    n_excl = n_total - len(kept)
    rate_by_family = {fam: excluded_by_family[fam] / total_by_family[fam] for fam in total_by_family}
    report: dict[str, Any] = {
        "n_total": n_total,
        "n_kept": len(kept),
        "n_excluded": n_excl,
        "exclude_rate": (n_excl / n_total) if n_total else 0.0,
        "excluded_by_family": dict(excluded_by_family),
        "exclude_rate_by_family": rate_by_family,
        "excluded": excluded,
        "excluded_unit_ids": [row["unit_id"] for row in excluded],
    }
    log(f"recipient filter: kept {report['n_kept']}/{n_total} "
        f"(excluded {n_excl}, rate {report['exclude_rate']:.1%})")
    for fam, rate in sorted(rate_by_family.items()):
        if excluded_by_family.get(fam):
            log(f"  family {fam}: excluded {excluded_by_family[fam]}/{total_by_family[fam]} ({rate:.1%})")
    for row in excluded:
        log(f"  excluded {row['unit_id']}: {row['reason']}")
    return kept, report


def run_conditions(
    engine: Engine, prep: Prepared, iv: Intervention, conditions: Sequence[str] = CONDITIONS,
    n_seeds: int = hooks.N_CONTROL_SEEDS, seed: int = 0, non_candidate_lines: Sequence[str] = ("note_1", "snap"),
    gen: bool = True,
) -> list[dict[str, Any]]:
    """Targeted patch and every control at one intervention; long rows, one per (condition, seed, donor)."""
    L, t, meta = engine.loaded, prep.triad, iv.meta()
    if not prep.has(REQUIRED_ROLES, iv.position):
        return []
    rec = prep.ids["recipient"]
    p = prep.pos["recipient"][iv.position]
    tables = [pattern_table(t, i) for i in range(3)]
    donor_vecs = [prep.vec(d, iv.site, iv.layer, iv.position) for d in DONORS]
    own = prep.vec("recipient", iv.site, iv.layer, iv.position)
    rows: list[dict[str, Any]] = []

    def patch_with(this: Intervention) -> MakeCM:
        return lambda v, g0, ng: this.patch(L, [0], v)

    def go(cond, ids, pos, reqs, make_cm, groups=1, donors=DONORS, seeds=(-1,), position=iv.position):
        res = engine.run(ids, pos, reqs, make_cm, groups=groups, gen=gen)
        rows.extend(_rows(t, meta, cond, res, donors, seeds, position))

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
    cpreds = prep.control_predictions
    for cond in ("unrelated", "snapshot"):
        if cond in conditions and cond in cpreds and prep.has([cond], iv.position):
            reqs = [Request(donor_vecs[i], control_table(cpreds, cond, i)) for i in range(3)]
            go(cond, prep.ids[cond], prep.pos[cond][iv.position], reqs, patch_with(iv))
    if "reverse" in conditions and "reverse" in cpreds:
        role = "reverse" if "reverse" in prep.ids else "D1"
        if prep.has([role], iv.position):
            go("reverse", prep.ids[role], prep.pos[role][iv.position],
               [Request(own, control_table(cpreds, "reverse", 0))], patch_with(iv), donors=("R",))
    return rows


def sweep_unit(
    engine: Engine, prep: Prepared, layers: Sequence[int], positions: Sequence[str] = POSITIONS,
    kinds: Sequence[str] = KINDS,
) -> list[dict[str, Any]]:
    """S7.3 sweep: D1 to D3 patched into R at every site, teacher-forced rival scores only."""
    t, rec = prep.triad, prep.ids["recipient"]
    tables = [pattern_table(t, i) for i in range(3)]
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
                    rows.append(dict(**_triad_meta(t), **iv.meta(), donor=DONORS[i], donor_idx=i,
                                     **{f"lp_{k}": r.logp[k] for k in RIVALS}, tf_value=r.pick))
    return rows


# ---------------------------------------------------------------------------------------------------------------
# Labels, win shares and the site rule
# ---------------------------------------------------------------------------------------------------------------


def _answers(values: Iterable[Any]) -> list[int | None]:
    return [None if v is None or (isinstance(v, float) and math.isnan(v)) else int(v) for v in values]


def sweep_labels(sweep: pd.DataFrame, triads: dict[str, Triad]) -> pd.DataFrame:
    """Teacher-forced triad label and mean pattern-versus-none margin per (unit, site)."""
    out = []
    keys = ["unit_id", "layer", "position", "kind"]
    for key, g in sweep.sort_values("donor_idx").groupby(keys, sort=False):
        t = triads[key[0]]
        preds = _predictions(t)
        row = dict(zip(keys, key), family_id=t.family_id, value_form=t.recipient.cell.value_form,
                   tf_label=triad_rule.label_triad(_answers(g["tf_value"]), preds))
        for k in PATTERNS:
            row[f"margin_{k}"] = float((g[f"lp_{k}"] - g["lp_none"]).mean())
        out.append(row)
    return pd.DataFrame(out)


def label_table(rows: pd.DataFrame, triads: dict[str, Triad],
                control_predictions: dict[str, dict[str, dict[str, list[int]]]] | None = None) -> pd.DataFrame:
    """One row per (unit, intervention, condition, seed): free-generation and teacher-forced labels.

    Targeted, clean and null-control triads get triad_rule labels against the triad's predictions plus mean
    margins of each pattern versus none. Prediction controls get, per key, whether all answers equal that
    key's prediction (from *control_predictions* keyed by unit_id)."""
    cpreds = control_predictions or {}
    out = []
    keys = ["unit_id", "intervention", "condition", "seed"]
    for key, g in rows.sort_values("donor_idx").groupby(keys, sort=False):
        t = triads[key[0]]
        preds = _predictions(t)
        first = g.iloc[0]
        row = dict(zip(keys, key), family_id=t.family_id,
                   value_form=t.recipient.cell.value_form, operator=t.operator,
                   kind=first["kind"], layer=int(first["layer"]), position=first["position"],
                   rank=int(first["rank"]))
        gen, tf = _answers(g["gen_value"]), _answers(g["tf_value"])
        if key[2] in PREDICTION_CONTROLS:
            uid = key[0]
            table = cpreds.get(uid, {}).get(key[2], {})
            row["gen_matches"] = json.dumps({k: gen == list(v) for k, v in table.items()}, sort_keys=True)
            row["tf_matches"] = json.dumps({k: tf == list(v) for k, v in table.items()}, sort_keys=True)
        else:
            row["gen_label"] = triad_rule.label_triad(gen, preds)
            row["tf_label"] = triad_rule.label_triad(tf, preds)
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


def das_examples(tok, triads: Sequence[Triad], position: str, prompt_id: str = PROMPT_ID) -> list:
    """Training-operator examples: base R, source each donor, target the donor's value-transfer answer."""
    from rc.run.das import DASExample

    out = []
    for t in triads:
        if t.operator not in TRAIN_OPERATORS:
            continue
        rec_ids, rec_pos = program_positions(tok, t.recipient.program, prompt_id=prompt_id)
        if position not in rec_pos:
            continue
        preds = _predictions(t)
        for i, d in enumerate(DONORS):
            d_ids, d_pos = program_positions(tok, t.donors[d].program, prompt_id=prompt_id)
            if position in d_pos:
                out.append(DASExample(base_ids=rec_ids, source_ids=d_ids, base_positions=[rec_pos[position]],
                                      source_positions=[d_pos[position]], target=int(preds["value"][i])))
    return out


def das_epochs(cfg: dict[str, Any], n_examples: int) -> int:
    if cfg.get("epochs"):
        return int(cfg["epochs"])
    return max(1, math.ceil(int(cfg["steps"]) * int(cfg["batch_size"]) / max(1, n_examples)))


DAS_META_NAME = "fit_meta.json"


def das_config_record(cfg: dict[str, Any]) -> dict[str, Any]:
    """DAS settings that must match before a later localize may reuse fitted bases."""
    das = dict(cfg.get("das") or {})
    return {
        "top_sites": int(das.get("top_sites", 5)),
        "ranks": [int(r) for r in das.get("ranks", [1, 4, 16])],
        "lr": float(das.get("lr", 1e-3)),
        "batch_size": int(das.get("batch_size", 32)),
        "steps": int(das.get("steps", 200)),
        "epochs": None if das.get("epochs") is None else int(das["epochs"]),
        "seed": int(cfg.get("seed", 0)),
        "prompt_id": cfg_prompt_id(cfg),
    }


def das_candidate_sites(pairs: Sequence[tuple[int, str]], ranks: Sequence[int]) -> list[dict[str, Any]]:
    return [{"layer": int(layer), "position": str(position), "ranks": [int(r) for r in ranks]}
            for layer, position in pairs]


def train_units_sha256(cfg: dict[str, Any]) -> str:
    if not cfg.get("train_units"):
        raise ValueError("train units file is missing: train_units is unset")
    path = resolve_units_path(cfg["train_units"])
    if not path.is_file():
        raise ValueError(f"train units file is missing: {cfg['train_units']}")
    return sha256_file(path)


def model_revision_of(loaded, cfg: dict[str, Any]) -> str:
    rev = getattr(getattr(loaded, "cfg", None), "revision", None)
    if rev:
        return str(rev)
    from rc.run.model import load_cfg

    return str(load_cfg(cfg["model"]).revision)


def resolve_das_dir(path: str | Path) -> Path:
    """Accept either a localize directory or its ``das`` folder."""
    p = Path(path)
    if (p / "das").is_dir() and not list(p.glob("*.npy")):
        return p / "das"
    return p


def write_das_fit_meta(
    das_dir: Path, cfg: dict[str, Any], revision: str, pairs: Sequence[tuple[int, str]],
) -> dict[str, Any]:
    files = {p.name: sha256_file(p) for p in sorted(das_dir.glob("*.npy"))}
    try:
        train_hash = train_units_sha256(cfg)
    except ValueError:
        train_hash = None
    meta = {
        "train_units_sha256": train_hash,
        "model_revision": revision,
        "das_config": das_config_record(cfg),
        "candidate_sites": das_candidate_sites(pairs, cfg["das"]["ranks"]),
        "files": files,
    }
    (das_dir / DAS_META_NAME).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


META_REBUILT = "meta rebuilt from manifest"


def localize_dir_of(source: str | Path) -> Path:
    """Localize output directory for a localize path or its ``das`` folder."""
    p = Path(source)
    if p.name == "das":
        return p.parent
    return p


def pairs_from_plan(plan: dict[str, Any], top_sites: int) -> list[tuple[int, str]]:
    """Fitted DAS pairs: first ``top_sites`` distinct (layer, position) entries in plan order."""
    sites = plan.get("top_sites") or []
    pairs = list(dict.fromkeys((int(s["layer"]), str(s["position"])) for s in sites))
    return pairs[: int(top_sites)]


def source_model_revision(manifest: dict[str, Any], src_cfg: dict[str, Any]) -> str:
    """Model revision recorded on the source manifest, or the pin of the model it named."""
    if manifest.get("revision"):
        return str(manifest["revision"])
    model = src_cfg.get("model")
    if isinstance(model, dict) and model.get("revision"):
        return str(model["revision"])
    name = model if isinstance(model, str) else (model or {}).get("name") if isinstance(model, dict) else None
    if not name:
        raise ValueError("DAS reuse refused: model revision cannot be rebuilt from the manifest")
    from rc.run.model import load_cfg

    try:
        return str(load_cfg(str(name)).revision)
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError(f"DAS reuse refused: model revision cannot be rebuilt from the manifest ({exc})") from exc


def source_train_units_sha256(src_cfg: dict[str, Any]) -> str:
    """sha256 of the train-units file named by the source manifest."""
    path = src_cfg.get("train_units")
    if not path:
        raise ValueError("DAS reuse refused: manifest config has no train_units")
    resolved = resolve_units_path(path)
    if not resolved.is_file():
        raise ValueError(f"DAS reuse refused: source train units file is missing: {path}")
    return sha256_file(resolved)


def check_das_sums(loc: Path, hashes: dict[str, str]) -> None:
    """Refuse when SHA256SUMS records a different digest for a DAS fit."""
    sums = loc / SUMS_NAME
    if not sums.is_file():
        return
    recorded: dict[str, str] = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        recorded[name.strip()] = digest
    for name, digest in hashes.items():
        key = f"das/{name}"
        if key in recorded and recorded[key] != digest:
            raise ValueError(f"DAS reuse refused: {name} sha256 does not match SHA256SUMS")


def rebuild_das_fit_meta(
    source: str | Path, cfg: dict[str, Any], revision: str, pairs: Sequence[tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Rebuild fit metadata from a localize manifest and plan, refusing any mismatch with ``cfg``."""
    das_dir = resolve_das_dir(source)
    loc = localize_dir_of(das_dir if das_dir.name == "das" else source)
    if not (loc / MANIFEST_NAME).is_file():
        loc = localize_dir_of(source)
    manifest_path = loc / MANIFEST_NAME
    plan_path = loc / "plan.yaml"
    if not manifest_path.is_file() or not plan_path.is_file():
        raise ValueError(
            f"DAS reuse refused: {das_dir / DAS_META_NAME} is missing and "
            f"{manifest_path.name} or {plan_path.name} is missing"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8")) or {}
    src_cfg = dict(manifest.get("config") or {})
    src_record = das_config_record(src_cfg)
    want_record = das_config_record(cfg)
    if src_record != want_record:
        raise ValueError(f"DAS reuse refused: das_config does not match ({src_record!r} != {want_record!r})")
    src_rev = source_model_revision(manifest, src_cfg)
    if src_rev != revision:
        raise ValueError(f"DAS reuse refused: model_revision does not match ({src_rev!r} != {revision!r})")
    src_hash = source_train_units_sha256(src_cfg)
    cur_hash = train_units_sha256(cfg)
    if src_hash != cur_hash:
        raise ValueError(f"DAS reuse refused: train_units_sha256 does not match ({src_hash!r} != {cur_hash!r})")
    src_pairs = pairs_from_plan(plan, src_record["top_sites"])
    sites = das_candidate_sites(src_pairs, src_record["ranks"])
    if pairs is not None:
        want_sites = das_candidate_sites(pairs, cfg["das"]["ranks"])
        if sites != want_sites:
            raise ValueError(f"DAS reuse refused: candidate_sites do not match ({sites!r} != {want_sites!r})")
    elif int(src_record["top_sites"]) != int(want_record["top_sites"]):
        raise ValueError("DAS reuse refused: candidate_sites do not match the current DAS top_sites")
    files: dict[str, str] = {}
    for site in sites:
        for rank in site["ranks"]:
            name = f"L{site['layer']}.{site['position']}.das{rank}.npy"
            path = das_dir / name
            if not path.is_file():
                raise ValueError(f"DAS reuse refused: missing fit {name}")
            files[name] = sha256_file(path)
    check_das_sums(loc, files)
    meta = {
        "train_units_sha256": src_hash,
        "model_revision": src_rev,
        "das_config": src_record,
        "candidate_sites": sites,
        "files": files,
        "meta_source": META_REBUILT,
    }
    meta_path = das_dir / DAS_META_NAME
    try:
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except OSError:
        pass
    return meta


def load_reusable_das(
    source: str | Path, cfg: dict[str, Any], revision: str, pairs: Sequence[tuple[int, str]],
) -> dict[str, Any]:
    """Return reusable DAS files when train units, model revision, DAS config and candidate sites match."""
    das_dir = resolve_das_dir(source)
    meta_path = das_dir / DAS_META_NAME
    rebuilt = False
    if not meta_path.is_file():
        meta = rebuild_das_fit_meta(source, cfg, revision, pairs)
        rebuilt = True
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rebuilt = meta.get("meta_source") == META_REBUILT
    want_sites = das_candidate_sites(pairs, cfg["das"]["ranks"])
    checks = {
        "train_units_sha256": train_units_sha256(cfg),
        "model_revision": revision,
        "das_config": das_config_record(cfg),
        "candidate_sites": want_sites,
    }
    for key, want in checks.items():
        got = meta.get(key)
        if got != want:
            raise ValueError(f"DAS reuse refused: {key} does not match ({got!r} != {want!r})")
    files: dict[str, Path] = {}
    hashes: dict[str, str] = {}
    recorded = meta.get("files") or {}
    for site in want_sites:
        for rank in site["ranks"]:
            name = f"L{site['layer']}.{site['position']}.das{rank}.npy"
            path = das_dir / name
            if not path.is_file():
                raise ValueError(f"DAS reuse refused: missing fit {name}")
            digest = sha256_file(path)
            if name in recorded and recorded[name] != digest:
                raise ValueError(f"DAS reuse refused: {name} sha256 does not match the recorded hash")
            files[name] = path
            hashes[name] = digest
    return {
        "source": Path(source).as_posix(),
        "train_units_sha256": checks["train_units_sha256"],
        "model_revision": revision,
        "das_config": checks["das_config"],
        "candidate_sites": want_sites,
        "files": files,
        "hashes": hashes,
        "meta_rebuilt": rebuilt,
        "meta_source": META_REBUILT if rebuilt else meta.get("meta_source"),
    }


def record_manifest_fields(out: Path, **fields: Any) -> None:
    """Add fields to this run's manifest without changing earlier provenance."""
    path = out / MANIFEST_NAME
    if not path.is_file():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest.update(fields)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def train_das(loaded, train_units: Sequence[Triad], layer: int, position: str, rank: int, cfg: dict[str, Any],
              seed: int = 0):
    from rc.run import das

    examples = das_examples(loaded.tok, train_units, position, prompt_id=cfg_prompt_id(cfg))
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


def token_stats(
    tok, triads: Sequence[Triad], positions: Sequence[str] = POSITIONS, prompt_id: str = PROMPT_ID,
) -> dict[str, Any]:
    """Mean prompt length, suffix length per position (tokens from the position to the end) and answer length."""
    lengths: list[int] = []
    answers: list[int] = []
    suffix: dict[str, list[int]] = {p: [] for p in positions}
    for t in triads:
        ids, pos = program_positions(tok, t.recipient.program, prompt_id=prompt_id)
        lengths.append(len(ids))
        for p in positions:
            if p in pos:
                suffix[p].append(len(ids) - pos[p])
        preds = _predictions(t)
        answers.extend(len(v) for v in rival_ids(tok, {str(x): x for x in set(preds["value"])}).values())
    return dict(prompt_tokens=float(np.mean(lengths)), suffix={p: float(np.mean(v)) for p, v in suffix.items() if v},
                answer_tokens=float(np.mean(answers)), n_units=len(triads))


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


def estimate_cmap(cfg: dict[str, Any], stats: dict[str, Any] | None = None, n_units: int | None = None) -> dict[str, Any]:
    """GPU-equivalent cost of one adapter: two directions, donor capture on the source, patched suffix on the target.

    Multiply ``gpu_hours`` by the number of E4 checkpoints. A CPU smoke test does not spend this."""
    c = cfg["cost"]
    T = int(round(stats["prompt_tokens"])) if stats else int(c["prompt_tokens"])
    suffix = {p: max(1, int(round(T * float(frac)))) for p, frac in c["suffix_fraction"].items()}
    if stats:
        suffix.update({p: max(1, int(round(s))) for p, s in stats["suffix"].items()})
    s = suffix.get("pos_read", max(1, T // 4))
    A = int(round(stats["answer_tokens"])) if stats else int(c["answer_tokens"])
    G = int(c["gen_steps"])
    U = int(n_units if n_units is not None else c["n_test_units"])
    mr = int(cfg["max_rows"])
    rivals = len(RIVALS)
    tally = Tally()
    for _ in range(2):
        tally.passes += U * 4
        tally.tokens += U * 4 * T
        for _ in range(U):
            tally.run(3, s, rivals, A, G, mr)
    rate = float(c["rupees_per_gpu_hour"])
    gst = 1 + float(c["gst"])
    setup = float(c["setup_hours_per_instance"])
    hours = tally.seconds(c) / 3600
    stages = dict(cmap=dict(
        passes=tally.passes, token_rows=tally.tokens, gpu_hours=round(hours, 3), wall_hours=round(hours, 3),
        instances=1, rupees_before_gst=round(hours * rate, 1),
    ))
    total = (hours + setup) * rate
    return dict(
        assumptions=dict(prompt_tokens=T, suffix_tokens=s, answer_tokens=A, gen_steps=G, n_units=U,
                         n_directions=2, source_forwards_per_unit=4, one_checkpoint=True,
                         **{k: c[k] for k in ("pass_overhead_s", "tokens_per_second", "rupees_per_gpu_hour")}),
        stages=stages, setup_hours=setup, gpu_hours=round(hours, 2),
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


def prediction_controls_enabled(cfg: dict[str, Any] | None) -> bool:
    """Prediction controls run unless the config sets prediction_controls to false."""
    if not cfg:
        return True
    flag = cfg.get("prediction_controls", True)
    if flag is False:
        return False
    if isinstance(flag, dict) and flag.get("enabled") is False:
        return False
    return True


def merge_config(cfg: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(DEFAULTS)
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    # Validate filter policy at load time so bad YAMLs fail before any GPU work.
    resolve_filter_recipients(out, log=lambda _s: None)
    if not prediction_controls_enabled(out):
        out["conditions"] = [c for c in out["conditions"] if c not in PREDICTION_CONTROLS]
        out["prediction_controls"] = {"enabled": False, "conditions": [], "source": "disabled"}
    else:
        for cond in PREDICTION_CONTROLS:
            if cond not in out["conditions"]:
                out["conditions"].append(cond)
        out["prediction_controls"] = {
            "enabled": True,
            "conditions": [c for c in PREDICTION_CONTROLS if c in out["conditions"]],
            "source": "derived",
        }
    return out


def load_model(cfg: dict[str, Any]):
    """Pinned base model, or that base plus an E4 LoRA adapter when ``cfg["adapter"]`` is set."""
    from rc.run import model

    overrides: dict[str, Any] = {}
    if cfg.get("device"):
        overrides["device"] = "cuda" if cfg["device"] == "gpu" else cfg["device"]
    loaded_cfg = model.load_cfg(cfg["model"], **overrides)
    local = bool(cfg.get("local_files_only"))
    adapter = cfg.get("adapter")
    if adapter:
        return model.load_adapter(loaded_cfg, adapter, local_files_only=local)
    return model.load(loaded_cfg, local_files_only=local)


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


def run_sweep(loaded, cfg: dict[str, Any], triads: Sequence[Triad], out: Path, shard: tuple[int, int] = (0, 1),
              log: Callable[[str], None] = print) -> list[Path]:
    """S7.3 sweep for this shard's layers; one parquet per unit, finished units are skipped on resume."""
    i, n = shard
    layers = [L for L in range(loaded.n_layers) if L % n == i]
    engine = Engine(loaded, int(cfg["max_new_tokens"]), int(cfg["max_rows"]))
    d = out / "sweep"
    d.mkdir(parents=True, exist_ok=True)
    pid = cfg_prompt_id(cfg)
    preps = [prepare(loaded, t, layers, prompt_id=pid) for t in triads]
    if resolve_filter_recipients(cfg, log=log):
        kept, filt = filter_competent_recipients(engine, preps, log=log)
    else:
        kept, filt = list(preps), {"n_total": len(preps), "n_kept": len(preps), "n_excluded": 0,
                                   "exclude_rate": 0.0, "excluded_by_family": {}, "exclude_rate_by_family": {},
                                   "skipped": True, "test_only_bypass": True}
    (out / "recipient_filter.json").write_text(json.dumps(filt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    written = []
    t0 = time.time()
    for k, prep in enumerate(kept):
        t = prep.triad
        uid = make_unit_id(t.triad_id, t.operator)
        path = d / f"{uid}.s{i}of{n}.parquet"
        if not path.exists():
            pd.DataFrame(sweep_unit(engine, prep, layers, cfg["positions"], cfg["kinds"])).to_parquet(path)
            engine.reset()
        written.append(path)
        rate = (k + 1) / max(time.time() - t0, 1e-9) * 60
        log(f"sweep {k + 1}/{len(kept)} units, {rate:.1f}/min, eta {(len(kept) - k - 1) / max(rate, 1e-9):.1f} min")
    if not filt.get("skipped"):
        check_kept_clean_labels(kept)
    return written


def _thresholds(path: str | Path | None = None) -> dict[str, Any]:
    thresholds_path = Path(path) if path else ROOT / "prereg" / "thresholds.yaml"
    if not thresholds_path.is_absolute():
        thresholds_path = ROOT / thresholds_path
    data = yaml.safe_load(thresholds_path.read_text(encoding="utf-8")) if thresholds_path.exists() else {}
    stats = (data or {}).get("stats") or {}
    rule = (data or {}).get("triad_rule") or {}
    return dict(n_boot=int(stats.get("n_boot", 10000)), alpha=float(stats.get("alpha", 0.05)),
                min_families=int(stats.get("min_families", 5)), min_margin=float(rule.get("min_margin") or 0.0))


def run_localize(
    loaded, cfg: dict[str, Any], triads: Sequence[Triad], train_triads: Sequence[Triad],
    sweep_dirs: Sequence[Path], out: Path, log: Callable[[str], None] = print,
    das_from: str | Path | None = None,
) -> dict[str, Any]:
    """S7.3 (top sites with every control), S7.4 (DAS) and S7.5 (site rule) on dev units."""
    import torch

    by_id = {make_unit_id(t.triad_id, t.operator): t for t in triads}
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
    revision = model_revision_of(loaded, cfg)
    reused = None
    if das_from is not None:
        reused = load_reusable_das(das_from, cfg, revision, pairs)
        log(f"DAS reuse from {reused['source']}: {len(reused['files'])} fits")
    das_log: list[dict[str, Any]] = []
    reused_fits: list[dict[str, Any]] = []
    for layer, position in pairs:
        for rank in das_cfg["ranks"]:
            iv = Intervention("das", layer, position, int(rank))
            path = das_dir / f"{iv.id}.npy"
            if reused is not None:
                src = reused["files"][path.name]
                if path.exists():
                    if sha256_file(path) != reused["hashes"][path.name]:
                        raise ValueError(f"DAS reuse refused: existing {path.name} differs from the source fit")
                else:
                    shutil.copyfile(src, path)
                if sha256_file(path) != reused["hashes"][path.name]:
                    raise ValueError(f"DAS reuse refused: copied {path.name} does not match the source hash")
                R = np.load(path)
                reused_fits.append(dict(file=path.name, sha256=reused["hashes"][path.name],
                                        source=src.as_posix(), source_sha256=reused["hashes"][path.name]))
            elif path.exists():
                R = np.load(path)
            else:
                log(f"DAS {iv.id}")
                res = train_das(loaded, train_triads, layer, position, int(rank), das_cfg, int(cfg["seed"]))
                R = res.R.numpy()
                np.save(path, R)
                das_log.append(dict(intervention=iv.id, losses=res.losses))
            ivs.append(replace(iv, R=torch.from_numpy(np.asarray(R, dtype=np.float32))))
    write_das_fit_meta(das_dir, cfg, revision, pairs)
    record_manifest_fields(
        out,
        n_dev_units=len(triads),
        das_reuse=None if reused is None else {
            "source": reused["source"],
            "train_units_sha256": reused["train_units_sha256"],
            "model_revision": reused["model_revision"],
            "das_config": reused["das_config"],
            "candidate_sites": reused["candidate_sites"],
            "fits": reused_fits,
            "hashes": reused["hashes"],
            **({
                "meta_rebuilt": True,
                "meta_note": META_REBUILT,
            } if reused.get("meta_rebuilt") else {}),
        },
    )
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
    pid = cfg_prompt_id(cfg)
    derive = prediction_controls_enabled(cfg)
    preps = [prepare(loaded, t, layers, prompt_id=pid, derive_controls=derive) for t in triads]
    if resolve_filter_recipients(cfg, log=log):
        kept, filt = filter_competent_recipients(engine, preps, log=log)
    else:
        kept, filt = list(preps), {"n_total": len(preps), "n_kept": len(preps), "n_excluded": 0,
                                   "exclude_rate": 0.0, "excluded_by_family": {}, "exclude_rate_by_family": {},
                                   "skipped": True, "test_only_bypass": True}
    (out / "recipient_filter.json").write_text(json.dumps(filt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    kept_ids = {make_unit_id(p.triad.triad_id, p.triad.operator): p.triad for p in kept}
    for prep in kept:
        write_control_predictions(out, make_unit_id(prep.triad.triad_id, prep.triad.operator), prep.control_predictions)
    record_manifest_fields(out, prediction_controls=cfg.get("prediction_controls"))
    t0 = time.time()
    for k, prep in enumerate(kept):
        t = prep.triad
        uid = make_unit_id(t.triad_id, t.operator)
        path = rows_dir / f"{uid}.parquet"
        if not path.exists():
            rows = clean_rows_for_run(engine, prep)
            for iv in ivs:
                rows += run_conditions(engine, prep, iv, cfg["conditions"], int(cfg["random_seeds"]),
                                       int(cfg["seed"]), cfg["non_candidate_lines"])
            pd.DataFrame(rows).to_parquet(path)
            engine.reset()
        rate = (k + 1) / max(time.time() - t0, 1e-9) * 60
        log(f"localize {k + 1}/{len(kept)} units, {rate:.1f}/min")
    return summarize_localize(out, cfg, kept_ids, loaded.cfg)


def summarize_localize(out: Path, cfg: dict[str, Any], by_id: dict[str, Triad], model_cfg: Any) -> dict[str, Any]:
    """Labels, evaluations and the S7.5 proposal from a localize directory (offline, deterministic)."""
    rows = _concat(sorted((out / "rows").glob("*.parquet")))
    labels = label_table(rows, by_id, load_control_predictions(out))
    if _recipient_filter_applied(out):
        assert_clean_gen_labels_none(labels)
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

        if not p.get("das_basis"):
            raise RuntimeError("frozen DAS site has no das_basis; refusing to refit on test data")
        f = root / p["das_basis"]["file"]
        if not Path(f).is_file():
            raise RuntimeError(f"frozen DAS basis is missing: {f}")
        if sha256_file(f) != p["das_basis"]["sha256"]:
            raise RuntimeError(f"{f} does not match the sha256 in sites.yaml")
        R = torch.from_numpy(np.load(f).astype(np.float32))
    return Intervention(p["kind"], int(p["layer"]), p["position"], p.get("rank"), R)


def pinned_model_revision(cfg: dict[str, Any]) -> str:
    """Revision pin of the campaign model, without loading weights."""
    from rc.run.model import load_cfg

    return str(load_cfg(cfg["model"]).revision)


def verify_test_das_from(
    das_from: str | Path | None,
    cfg: dict[str, Any],
    sites: dict[str, Any],
    iv: Intervention,
    root: Path = ROOT,
) -> dict[str, Any] | None:
    """Require the frozen DAS basis to be the dev localize fit. Never refits.

    A non-DAS frozen site does not use DAS directions. A DAS site requires ``--das-from``
    pointing at the dev localize directory or its ``das`` folder, then applies the same
    train-units, model-revision, DAS-config and file-hash checks as ``--das-from`` reuse.
    """
    if iv.kind != "das":
        return None
    if das_from is None:
        raise ValueError(
            "e2 test refuses to refit DAS on test data: pass --das-from <dev localize das dir>"
        )
    primary = sites.get("primary") or {}
    basis = primary.get("das_basis") or {}
    if not basis.get("file") or not basis.get("sha256"):
        raise ValueError("e2 test refuses to refit DAS: frozen site has no das_basis hash")
    revision = pinned_model_revision(cfg)
    das_dir = resolve_das_dir(das_from)
    meta_path = das_dir / DAS_META_NAME
    rebuilt = False
    if not meta_path.is_file():
        meta = rebuild_das_fit_meta(das_from, cfg, revision, pairs=None)
        rebuilt = True
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rebuilt = meta.get("meta_source") == META_REBUILT
    checks = {
        "train_units_sha256": train_units_sha256(cfg),
        "model_revision": revision,
        "das_config": das_config_record(cfg),
    }
    for key, want in checks.items():
        got = meta.get(key)
        if got != want:
            raise ValueError(f"DAS reuse refused: {key} does not match ({got!r} != {want!r})")
    name = f"{primary['intervention']}.npy"
    src = das_dir / name
    if not src.is_file():
        raise ValueError(f"DAS reuse refused: missing fit {name}")
    digest = sha256_file(src)
    recorded = meta.get("files") or {}
    if name in recorded and recorded[name] != digest:
        raise ValueError(f"DAS reuse refused: {name} sha256 does not match the recorded hash")
    loc = localize_dir_of(das_dir if das_dir.name == "das" else das_from)
    check_das_sums(loc, {name: digest})
    if digest != basis["sha256"]:
        raise ValueError(
            f"DAS reuse refused: frozen basis sha256 {basis['sha256']} does not match dev fit {digest}"
        )
    frozen_path = Path(root) / basis["file"]
    if not frozen_path.is_file():
        raise ValueError(f"DAS reuse refused: frozen basis is missing: {basis['file']}")
    if sha256_file(frozen_path) != digest:
        raise ValueError(f"DAS reuse refused: {basis['file']} does not match the dev localize fit")
    fitted = {str(site.get("layer")) + "." + str(site.get("position")) for site in (meta.get("candidate_sites") or [])}
    if fitted and f"{int(primary['layer'])}.{primary['position']}" not in fitted:
        raise ValueError("DAS reuse refused: frozen site is not among the dev localize candidate sites")
    return {
        "source": Path(das_from).as_posix(),
        "file": name,
        "sha256": digest,
        "train_units_sha256": checks["train_units_sha256"],
        "model_revision": revision,
        "das_config": checks["das_config"],
        "meta_rebuilt": rebuilt,
        "refit": False,
    }


def run_test(loaded, cfg: dict[str, Any], triads: Sequence[Triad], iv: Intervention, out: Path,
             log: Callable[[str], None] = print) -> dict[str, Any]:
    """S7.7 at the frozen site: targeted patch, every control, both directions, generation and margins."""
    engine = Engine(loaded, int(cfg["max_new_tokens"]), int(cfg["max_rows"]))
    rows_dir = out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    pid = cfg_prompt_id(cfg)
    derive = prediction_controls_enabled(cfg)
    preps = [prepare(loaded, t, [iv.layer], [iv.site], prompt_id=pid, derive_controls=derive) for t in triads]
    if resolve_filter_recipients(cfg, log=log):
        kept, filt = filter_competent_recipients(engine, preps, log=log)
    else:
        kept, filt = list(preps), {"n_total": len(preps), "n_kept": len(preps), "n_excluded": 0,
                                   "exclude_rate": 0.0, "excluded_by_family": {}, "exclude_rate_by_family": {},
                                   "skipped": True, "test_only_bypass": True}
    (out / "recipient_filter.json").write_text(json.dumps(filt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    by_id = {make_unit_id(p.triad.triad_id, p.triad.operator): p.triad for p in kept}
    for prep in kept:
        write_control_predictions(out, make_unit_id(prep.triad.triad_id, prep.triad.operator), prep.control_predictions)
    record_manifest_fields(out, prediction_controls=cfg.get("prediction_controls"))
    for k, prep in enumerate(kept):
        t = prep.triad
        uid = make_unit_id(t.triad_id, t.operator)
        path = rows_dir / f"{uid}.parquet"
        if not path.exists():
            rows = clean_rows_for_run(engine, prep) + run_conditions(
                engine, prep, iv, cfg["conditions"], int(cfg["random_seeds"]), int(cfg["seed"]),
                cfg["non_candidate_lines"])
            pd.DataFrame(rows).to_parquet(path)
            engine.reset()
        log(f"test {k + 1}/{len(kept)} units")
    return summarize_test(out, cfg, by_id)


def summarize_test(out: Path, cfg: dict[str, Any], by_id: dict[str, Triad]) -> dict[str, Any]:
    """Tables for the G1 analysis (S7.8 applies the frozen verdict): shares, controls, splits, agreement."""
    rows = _concat(sorted((out / "rows").glob("*.parquet")))
    labels = label_table(rows, by_id, load_control_predictions(out))
    if _recipient_filter_applied(out):
        assert_clean_gen_labels_none(labels)
    labels.to_parquet(out / "labels.parquet")
    th = _thresholds(cfg_thresholds_path(cfg))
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
        tpath = cfg_thresholds_path(cfg)
        thresholds = triad_rule.load_thresholds(path=tpath) if tpath else triad_rule.load_thresholds()
        summary["thresholds_file"] = tpath or "prereg/thresholds.yaml"
    except ValueError as e:
        summary["decide"] = f"not applied: {e}"
    else:
        summary["decide"] = triad_rule.decide(tgt["gen_label"].tolist(), tgt["family_id"].tolist(), thresholds,
                                              teacher_forced=tgt["tf_label"].tolist())
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------------------------------------------
# Cross-model activation patching (CMAP)
# ---------------------------------------------------------------------------------------------------------------


def _cmap_record(
    triad: Triad, iv: Intervention, direction: str, *, aligned: bool, gen: Sequence[Any], tf: Sequence[Any],
    arm: str, seed: int | None, adapter: str,
) -> dict[str, Any]:
    """One triad in one direction. Labels come from the executed predictions, including when unaligned."""
    preds = _predictions(triad)
    gen_answers = _answers(gen) if aligned else [None, None, None]
    tf_answers = _answers(tf) if aligned else [None, None, None]
    return dict(
        **_triad_meta(triad), **iv.meta(), direction=direction, aligned=aligned, arm=arm, seed=seed,
        adapter=adapter, site=iv.id, label=triad_rule.label_triad(gen_answers, preds),
        tf_label=triad_rule.label_triad(tf_answers, preds), gen_values=gen_answers, tf_values=tf_answers,
        model=(f"{arm}-s{seed}" if arm else "trained"),
    )


def patch_across(
    source, target, engine: Engine, triad: Triad, iv: Intervention, prompt_id: str = PROMPT_ID,
) -> tuple[bool, list[Any], list[Any]]:
    """Patch ``source`` donor activations at ``iv`` into ``target``'s recipient.

    Returns ``(aligned, gen_values, tf_values)``. Misaligned prompts are not patched.
    """
    src = prepare(source, triad, [iv.layer], [iv.site], prompt_id=prompt_id)
    tgt_ids, tgt_pos = program_positions(target.tok, triad.recipient.program, prompt_id=prompt_id)
    src_pos = src.pos.get("recipient", {})
    aligned = (
        src.ids.get("recipient") == list(tgt_ids)
        and iv.position in src_pos and iv.position in tgt_pos
        and src_pos[iv.position] == tgt_pos[iv.position]
        and src.has(DONORS, iv.position)
    )
    if not aligned:
        return False, [None, None, None], [None, None, None]
    p = tgt_pos[iv.position]
    tables = [pattern_table(triad, i) for i in range(3)]
    reqs = [Request(src.vec(d, iv.site, iv.layer, iv.position), tables[i]) for i, d in enumerate(DONORS)]
    res = engine.run(tgt_ids, p, reqs, lambda v, g0, ng: iv.patch(target, [0], v))[0]
    return True, [r.value for r in res], [r.pick for r in res]


def run_cmap(
    base, trained, triads: Sequence[Triad], iv: Intervention, out: Path, *, arm: str = "",
    seed: int | None = None, adapter: str = "", max_new_tokens: int = 8, max_rows: int = 64,
    prompt_id: str = PROMPT_ID, log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Patch base site activations into the trained model and the reverse. Label with the triad rule.

    ``arm`` is BIND, SHUF or NEUTRAL when these rows will be compared in ``rc.analysis.post_training``.
    The same ``iv`` and the same ``triads`` are the frozen site and the test triads used for every checkpoint.
    """
    from rc.run.hooks import assert_no_hooks

    if arm and arm not in E4_ARMS:
        raise ValueError(f"arm must be one of {E4_ARMS}")
    if arm and seed is None:
        raise ValueError("--seed is required with --arm")
    if base.d_model != trained.d_model or base.n_layers != trained.n_layers:
        raise ValueError("CMAP needs the trained adapter on the same base architecture")
    engines = {
        "base": Engine(base, max_new_tokens, max_rows),
        "trained": Engine(trained, max_new_tokens, max_rows),
    }
    models = {"base": base, "trained": trained}
    pairs = (("base_into_trained", "base", "trained"), ("trained_into_base", "trained", "base"))
    records: list[dict[str, Any]] = []
    out.mkdir(parents=True, exist_ok=True)
    for k, triad in enumerate(triads):
        for direction, source_name, target_name in pairs:
            aligned, gen, tf = patch_across(
                models[source_name], models[target_name], engines[target_name], triad, iv,
                prompt_id=prompt_id,
            )
            records.append(_cmap_record(
                triad, iv, direction, aligned=aligned, gen=gen, tf=tf, arm=arm,
                seed=seed if arm else None, adapter=adapter,
            ))
        for engine in engines.values():
            engine.reset()
        log(f"cmap {k + 1}/{len(triads)} units")
    assert_no_hooks(base.model)
    assert_no_hooks(trained.model)
    path = out / "labels.jsonl"
    if arm:
        from rc.analysis.post_training import dump_records

        # CMAP rows carry the trained arm; base-into-trained is not the base model's own label.
        dump_records(path, [{**r, "arm": arm, "seed": seed} for r in records])
    else:
        if path.exists():
            raise FileExistsError(path)
        path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records), encoding="utf-8")
    summary: dict[str, Any] = dict(
        status="exploratory", site=iv.id, adapter=adapter or None, arm=arm or None, seed=seed,
        n_units=len(triads), directions={},
    )
    for direction in CMAP_DIRECTIONS:
        rows = [r for r in records if r["direction"] == direction]
        summary["directions"][direction] = dict(
            n_aligned=sum(bool(r["aligned"]) for r in rows),
            win_shares=triad_rule.win_shares([r["label"] for r in rows], [r["family_id"] for r in rows]),
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default) + "\n", encoding="utf-8")
    return summary


def write_within_labels(labels_path: Path, dest: Path, arm: str, seed: int) -> Path:
    """Tag an E2 targeted-label table as within-model post-training records."""
    from rc.analysis.post_training import dump_records, from_e2_rows

    rows = pd.read_parquet(labels_path).to_dict("records")
    return dump_records(dest, from_e2_rows(rows, arm=arm, seed=seed, direction="within"))


# ---------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------

app = typer.Typer(no_args_is_help=True, help="Experiment E2: interchange interventions on donor triads.")

from rc.exp.e2_flow import register as _register_flow  # noqa: E402

_register_flow(app)

from rc.exp.e2_conflict import register as _register_conflict  # noqa: E402

_register_conflict(app)
ConfigOpt = Annotated[Path, typer.Option("--config", exists=True, dir_okay=False, help="Campaign YAML.")]
OutOpt = Annotated[Path, typer.Option("--out", file_okay=False, help="Output directory (manifest.json goes here).")]
DryOpt = Annotated[bool, typer.Option("--dry-run", help="Print the cost estimate and exit without loading a model.")]
AdapterOpt = Annotated[
    Path | None,
    typer.Option(
        "--adapter", exists=True, file_okay=False,
        help="E4 LoRA adapter directory (rc.run.model.load_adapter). Site and triads stay those of the config or freeze.",
    ),
]
ArmOpt = Annotated[str, typer.Option(help="E4 arm written onto the label file: BIND, SHUF or NEUTRAL.")]
SeedOpt = Annotated[int | None, typer.Option(help="E4 seed written onto the label file.")]


def _with_adapter(cfg: dict[str, Any], adapter: Path | None) -> dict[str, Any]:
    if adapter is None:
        return cfg
    return {**cfg, "adapter": str(adapter)}


def _check_arm(arm: str, seed: int | None) -> None:
    if not arm:
        return
    if arm not in E4_ARMS:
        raise typer.BadParameter(f"arm must be one of {E4_ARMS}")
    if seed is None:
        raise typer.BadParameter("--seed is required with --arm")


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


def _dry_run(cfg: dict[str, Any], only: str, das_from: Path | None = None) -> None:
    if cfg.get("adapter"):
        typer.echo(f"adapter: {cfg['adapter']} (one E4 checkpoint; site and triads are unchanged; "
                   "multiply gpu_hours by the number of checkpoints)")
    n_units = units_file_count(cfg.get("dev_units"))
    n_train = units_file_count(cfg.get("train_units"))
    if n_units is None:
        typer.echo(f"dev units: file absent; dry-run default cost.n_units={int(cfg['cost']['n_units'])}")
    else:
        typer.echo(f"dev units: {n_units} from {cfg.get('dev_units')}")
    if n_train is not None:
        typer.echo(f"train units: {n_train} from {cfg.get('train_units')}")
    if das_from is not None:
        typer.echo(f"das-from: {das_from} (reuse is checked when localize runs; dry-run loads no model)")
    if only == "test" and "per_family" in cfg:
        per_family = int(cfg["per_family"])
        n_families = int(cfg.get("test_families", 100))
        n_test = int(cfg["cost"]["n_test_units"])
        planned = n_families * per_family
        typer.echo(
            f"test units: select_triads split=test per_family={per_family} pick=1 "
            f"operators=heldout seed={int(cfg.get('seed', 0))}; "
            f"{n_families} families x {per_family} = {planned}; "
            f"cost.n_test_units={n_test}; recipient filter runs at score time"
        )
        if das_from is not None:
            typer.echo(f"das-from: {das_from} (frozen DAS basis is checked against this dev fit; test never refits)")
        else:
            typer.echo("das-from: omitted (required only when the frozen G1 site is DAS; test never refits)")
    _print_estimate(estimate(cfg, _model_layers(cfg), n_units=n_units, n_train_units=n_train), only)


def _frozen_test_inputs(
    cfg: dict[str, Any], freeze: str, purpose: str, das_from: str | Path | None = None,
    require_das_from: bool = True,
) -> tuple[list[Triad], Intervention, dict[str, Any] | None]:
    """Sealed triads and the frozen primary site. Opens the sealed split once."""
    from rc.analysis.sealed import find_freeze, open_test, tag_exists

    entry = find_freeze(freeze)
    if entry is None or PREREG_SITES.as_posix() not in (entry.get("files") or {}):
        raise typer.BadParameter(f"freeze {freeze!r} must exist and cover {PREREG_SITES}")
    if not tag_exists(f"freeze-{freeze}"):
        raise typer.BadParameter(f"git tag freeze-{freeze} not found")
    sites_path = ROOT / PREREG_SITES
    if not sites_path.is_file():
        raise typer.BadParameter(f"{PREREG_SITES} is missing; copy the dev localize proposal with rc e2 write-sites")
    sites = yaml.safe_load(sites_path.read_text(encoding="utf-8"))
    try:
        iv = frozen_intervention(sites)
        das_check = None
        if require_das_from or das_from is not None:
            das_check = verify_test_das_from(das_from, cfg, sites, iv)
    except (RuntimeError, ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from None
    want = require_v2_test_file(cfg)
    paths = [p for p in open_test(freeze, purpose=purpose) if p.name == want]
    if len(paths) != 1:
        raise typer.BadParameter(
            f"expected one {want} in the sealed split, found {len(paths)}; "
            "refusing to fall back to the old long-program test file"
        )
    units, _report = select_test_units(read_triads(paths[0]), cfg)
    return units, iv, das_check


def select_test_units(triads: Sequence[Triad], cfg: dict[str, Any]) -> tuple[list[Triad], dict[str, Any]]:
    """Select sealed test units the same way ``rc e2 units`` selects dev units."""
    return select_triads(
        triads,
        split="test",
        per_family=int(cfg["per_family"]),
        pick=int(cfg["pick"]),
        operators=HELDOUT_OPERATORS,
        seed=int(cfg.get("seed", 0)),
    )


@app.command("units")
def units_cmd(
    triads: Annotated[Path, typer.Option("--triads", exists=True, dir_okay=False, help="Candidate units (JSONL).")],
    out: OutOpt,
    split: Annotated[str, typer.Option(help="Split to draw from.")] = "dev",
    per_family: Annotated[int, typer.Option(help="Triads per family.")] = 3,
    pick: Annotated[int, typer.Option(help="Ignored; each triad keeps its rendered operator.")] = 1,
    seed: Annotated[int, typer.Option(help="Seed for the reproducible draw.")] = 0,
    operators: Annotated[str, typer.Option("--operators", help="heldout (default) or train for DAS units.")] = "heldout",
    name: Annotated[str | None, typer.Option("--name", help="Output filename under --out.")] = None,
    adapter: AdapterOpt = None,
) -> None:
    """S7.2: select units (per_family triads, one unit each, under the rendered operator)."""
    try:
        ops = resolve_unit_operators(operators)
        out_name = units_output_name(name, operators)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    cfg = dict(experiment="e2", stage="units", triads=str(triads), split=split, per_family=per_family, pick=pick,
               seed=seed, operators=operators, name=out_name, adapter=str(adapter) if adapter else None)
    manifest = write_manifest(out, cfg)
    chosen, report = select_triads(read_triads(triads), split, per_family, pick, ops, seed)
    path = write_triads(chosen, out / out_name)
    (out / "selection.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    typer.echo(f"wrote {path}: {report['n_units']} units over {report['n_families']} families; "
               f"short families {len(report['families_short'])}; rejections {report['rejections']}")
    finish_manifest(manifest)


@app.command("sweep")
def sweep_cmd(config: ConfigOpt, out: OutOpt,
              shard: Annotated[str, typer.Option(help="Layer shard i/n (layers with layer % n == i).")] = "0/1",
              dry_run: DryOpt = False, adapter: AdapterOpt = None) -> None:
    """S7.3 sweep: every layer x position x kind, teacher-forced margins only."""
    cfg = _with_adapter(_load_cfg(config), adapter)
    if dry_run:
        return _dry_run(cfg, "sweep")
    t0 = time.time()
    manifest = _start(out, {**cfg, "stage": "sweep", "shard": shard})
    loaded = load_model(cfg)
    triads = load_dev_units(cfg)
    record_manifest_fields(out, n_dev_units=len(triads))
    run_sweep(loaded, cfg, triads, out, parse_shard(shard), log=typer.echo)
    _finish(manifest, cfg, t0)
    typer.echo(f"wrote {write_sums(out)}")


@app.command("localize")
def localize_cmd(
    config: ConfigOpt, out: OutOpt,
    sweep: Annotated[list[Path], typer.Option("--sweep", exists=True, file_okay=False, help="Sweep output dirs.")],
    dry_run: DryOpt = False, adapter: AdapterOpt = None,
    das_from: Annotated[
        Path | None,
        typer.Option("--das-from", exists=True, file_okay=False,
                     help="Reuse DAS fits from an earlier localize directory or its das folder."),
    ] = None,
) -> None:
    """S7.3 to S7.5: top sites and DAS with every control, then the pre-specified site rule (proposal)."""
    cfg = _with_adapter(_load_cfg(config), adapter)
    if dry_run:
        return _dry_run(cfg, "", das_from=das_from)
    t0 = time.time()
    manifest = _start(out, {**cfg, "stage": "localize", "sweep": [str(s) for s in sweep],
                            "das_from": None if das_from is None else str(das_from)})
    loaded = load_model(cfg)
    try:
        sites = run_localize(
            loaded, cfg, load_dev_units(cfg), read_triads(resolve_units_path(cfg["train_units"])), sweep, out,
            log=typer.echo, das_from=das_from,
        )
    except ValueError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(code=1) from None
    _finish(manifest, cfg, t0)
    typer.echo(yaml.safe_dump({"outcome": sites["outcome"], "primary": sites["primary"]}, sort_keys=False))
    typer.echo(f"wrote {out / SITES_NAME} and {write_sums(out)}")


@app.command("das-meta")
def das_meta_cmd(
    source: Annotated[Path, typer.Option("--from", exists=True, file_okay=False,
                                         help="Localize directory or its das folder.")],
    config: Annotated[
        Path,
        typer.Option("--config", exists=True, dir_okay=False, help="Campaign YAML used to verify the source run."),
    ] = Path("configs/campaigns/e2_dev_sweep.yaml"),
) -> None:
    """Write das/fit_meta.json for a localize that did not record it, after the reuse checks."""
    cfg = _load_cfg(config if config.is_file() else ROOT / config)
    from rc.run.model import load_cfg

    revision = str(load_cfg(cfg["model"]).revision)
    try:
        meta = rebuild_das_fit_meta(source, cfg, revision)
    except ValueError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(code=1) from None
    das_dir = resolve_das_dir(source)
    path = das_dir / DAS_META_NAME
    if not path.is_file():
        path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    typer.echo(f"wrote {path}: {META_REBUILT}; {len(meta['files'])} fits")


@app.command("write-sites")
def write_sites_cmd(
    run: Annotated[Path, typer.Option("--run", exists=True, file_okay=False, help="Localize output dir.")],
    adapter: AdapterOpt = None,
) -> None:
    """S7.5: copy the localize proposal into prereg/sites.yaml (refused once sites.yaml is frozen)."""
    if adapter is not None:
        typer.echo(f"adapter {adapter} ignored; write-sites copies the localize proposal unchanged")
    typer.echo(f"wrote {write_prereg_sites(run)}")


@app.command("test")
def test_cmd(
    config: ConfigOpt, out: OutOpt,
    freeze: Annotated[str, typer.Option(help="Freeze name that covers prereg/sites.yaml (G1).")] = "G1",
    dry_run: DryOpt = False, adapter: AdapterOpt = None, arm: ArmOpt = "", seed: SeedOpt = None,
    das_from: Annotated[
        Path | None,
        typer.Option("--das-from", exists=True, file_okay=False,
                     help="Dev localize directory or its das folder. Required when the frozen site is DAS."),
    ] = None,
) -> None:
    """S7.7: the frozen site on the sealed test units, every control, both directions."""
    _check_arm(arm, seed)
    cfg = _with_adapter(_load_cfg(config), adapter)
    if dry_run:
        return _dry_run(cfg, "test", das_from=das_from)
    # Manifest first: open_test appends a sealed_access line, which would otherwise dirty the tree
    # before the GPU dirty-tree guard runs.
    t0 = time.time()
    manifest = _start(out, {**cfg, "stage": "test", "freeze": freeze, "arm": arm or None,
                            "seed": seed, "das_from": None if das_from is None else str(das_from)})
    units, iv, das_check = _frozen_test_inputs(cfg, freeze, "E2 test run (runbook S7.7)", das_from=das_from)
    record_manifest_fields(out, site=iv.id, das_from_check=das_check, das_refit=False)
    loaded = load_model(cfg)
    summary = run_test(loaded, cfg, units, iv, out, log=typer.echo)
    if arm:
        assert seed is not None
        write_within_labels(out / "labels.parquet", out / "post_training.jsonl", arm, seed)
    _finish(manifest, cfg, t0)
    typer.echo(f"{summary['n_units']} units, {summary['n_families']} families; wrote {write_sums(out)}")


def _cmap_site(kind: str, layer: int, position: str) -> Intervention:
    if kind not in ("resid", "attn", "mlp"):
        raise typer.BadParameter("kind must be resid, attn or mlp")
    if not position.startswith("pos_"):
        raise typer.BadParameter("position must be a named position such as pos_read")
    return Intervention(kind, layer, position)


@app.command("cmap")
def cmap_cmd(
    config: ConfigOpt, out: OutOpt,
    adapter: Annotated[Path, typer.Option("--adapter", exists=True, file_okay=False,
                                           help="E4 LoRA adapter. Base activations are patched into this model and the reverse.")],
    dry_run: DryOpt = False,
    arm: ArmOpt = "",
    seed: SeedOpt = None,
    freeze: Annotated[str, typer.Option(help="Freeze covering prereg/sites.yaml. Uses that site and the sealed triads.")] = "",
    triads: Annotated[Path | None, typer.Option("--triads", exists=True, dir_okay=False,
                                                 help="Triad file for a CPU smoke run. Mutually exclusive with --freeze.")] = None,
    layer: Annotated[int | None, typer.Option(help="Site layer for a smoke run.")] = None,
    position: Annotated[str, typer.Option(help="Site position for a smoke run, for example pos_read.")] = "",
    kind: Annotated[str, typer.Option(help="Site kind for a smoke run: resid, attn or mlp.")] = "",
) -> None:
    """Cross-model patch at one site: base into the trained model, and the trained model into base."""
    _check_arm(arm, seed)
    cfg = _with_adapter(_load_cfg(config), adapter)
    if dry_run:
        typer.echo(f"adapter: {adapter} (one E4 checkpoint; two directions; "
                   "multiply gpu_hours by the number of checkpoints)")
        _print_estimate(estimate_cmap(cfg), None)
        return
    if bool(freeze) == (triads is not None):
        raise typer.BadParameter("pass exactly one of --freeze or --triads")
    if freeze:
        units, iv, _das = _frozen_test_inputs(
            cfg, freeze, "E2 cross-model patch (CMAP)", require_das_from=False,
        )
    else:
        if triads is None or layer is None or not position or not kind:
            raise typer.BadParameter("without --freeze, pass --triads, --layer, --position and --kind")
        units, iv = read_triads(triads), _cmap_site(kind, layer, position)
    t0 = time.time()
    manifest = _start(out, {**cfg, "stage": "cmap", "freeze": freeze or None, "site": iv.id,
                            "arm": arm or None, "seed": seed})
    base = load_model({k: v for k, v in cfg.items() if k != "adapter"})
    trained = load_model(cfg)
    summary = run_cmap(base, trained, units, iv, out, arm=arm, seed=seed, adapter=str(adapter),
                       max_new_tokens=int(cfg["max_new_tokens"]), max_rows=int(cfg["max_rows"]), log=typer.echo)
    _finish(manifest, cfg, t0)
    typer.echo(f"site {summary['site']}; wrote {out / 'labels.jsonl'} and {write_sums(out)}")


@app.command("estimate")
def estimate_cmd(
    config: ConfigOpt,
    out: Annotated[Path | None, typer.Option("--out", file_okay=False, help="Write estimate.json here.")] = None,
    from_units: Annotated[bool, typer.Option(help="Measure prompt and suffix lengths on cfg.dev_units.")] = False,
    measure: Annotated[bool, typer.Option(help="Load the model and time passes on this machine.")] = False,
    adapter: AdapterOpt = None,
) -> None:
    """Dry-run cost estimate for every stage (passes, token-rows, GPU hours, rupees)."""
    cfg = _with_adapter(_load_cfg(config), adapter)
    if cfg.get("adapter"):
        typer.echo(f"adapter: {cfg['adapter']} (one E4 checkpoint; site and triads are unchanged; "
                   "multiply gpu_hours by the number of checkpoints)")
    stats, n_units, n_train = None, None, None
    n_layers = _model_layers(cfg)
    if from_units or measure:
        units = load_dev_units(cfg)
        train = read_triads(resolve_units_path(cfg["train_units"])) if cfg.get("train_units") else []
        n_units, n_train = len(units), len(train)
        if measure:
            loaded = load_model(cfg)
            tok, n_layers = loaded.tok, loaded.n_layers
            pid = cfg_prompt_id(cfg)
            ids, _ = program_positions(tok, units[0].recipient.program, prompt_id=pid)
            cfg["cost"].update(measure_speed(loaded, ids))
        else:
            from transformers import AutoTokenizer

            from rc.run.model import load_cfg

            mc = load_cfg(cfg["model"])
            tok = AutoTokenizer.from_pretrained(mc.hf_id, revision=mc.tokenizer_revision,
                                                local_files_only=bool(cfg.get("local_files_only")))
        stats = token_stats(tok, units, cfg["positions"], prompt_id=cfg_prompt_id(cfg))
    est = estimate(cfg, n_layers, stats, n_units=n_units, n_test_units=n_units, n_train_units=n_train)
    _print_estimate(est)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "estimate.json").write_text(json.dumps(est, indent=2) + "\n", encoding="utf-8")
