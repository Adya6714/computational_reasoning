"""Experiment E0 (runbook S6): competence and calibration of one model on dev items.

Run (S6.1 to S6.4, S6.6). ``run`` takes a campaign config (configs/campaigns/e0_round*.yaml) and, per item, scores
every rival teacher-forced (rc.run.score), decodes greedily (rc.run.generate) and writes the one-pass activation log
(rc.run.cache). The run folder holds:

    manifest.json     rc.common.manifest, plus the scoring end-of-turn token
    items.jsonl       the selected input records, in run order
    results.jsonl     one row per finished item, append-only; a rerun into the same folder resumes by item_id
    cache/            rc.run.cache.log_pass output: <item_id>.npz.zst and index.parquet
    timing.json       measured seconds per item and per stage (S6.1: replaces the budget estimate)
    waterfall.json    attempted, parsed, scorable (rc.analysis.waterfall)
    SHA256SUMS        sha256 of every file, for ``sha256sum -c`` after rsync (S5.9)

Analysis (S6.8 to S6.11). ``analyse`` reads results.jsonl from one or more run folders and writes metrics.json (the
G0 metric names in prereg/gates.yaml), waterfall.json, tables.md, difficulty_proposal.yaml and other_audit.jsonl.

Input records. Until the Step 2 oracle and rivals land, an input record is one JSON line
``{"item": <rc.gen.schema.Item>, "rivals": {name: int}}`` with ``item.program.answer`` filled and ``rivals["none"]``
equal to it. tests/fixtures/e0_items.jsonl holds 20 hand-made records. Rival names follow runbook S2.2.

The prompt is P1 (rc.run.prompts) around the program text without its final newline.

Outcome of one item, from the first integer of the greedy output:
    correct            the oracle answer (rival "none") on a no-note or stale_correct item
    justified_update   the oracle answer on a stale_wrong item (SWITCH_JUSTIFIED, runbook S9.4)
    <stale rival>      stale_note or stale_plus_*: PERSIST
    <other rival>      another named rival (wrong_key, prior, ...)
    other_integer      an integer that matches no rival
    format_failure     no integer
Colliding rival values are kept once: the oracle answer first, then stale rivals, then the rest in input order. An
item is scorable when its outcome is identifiable: nothing collides with the oracle answer (except the note of a
stale_correct item, which equals it by design) and no stale rival collides with a non-stale rival.

G0 metrics (prereg/gates.yaml), rates with family-bootstrap 95% intervals:
    clean_acc                  correct share of no-note items (every attempted row)
    persist_rate               PERSIST share of scorable stale_wrong items (answer equals the stale value)
    justified_update_rate      justified_update share of scorable stale_wrong items
    scorable_persist_trials    scorable stale_wrong items whose answer equals the stale value (D2)
    scorable_persist_families  distinct family_id among those trials
    broad_persist_trials       secondary: scorable stale_wrong items answered with any stale rival
    max_cell_other_rate        largest other_integer share over cells with at least ``min_cell_n`` items
                               (frozen G0 metric: other_integer only, never the broad "other" sum)
    max_cell_broad_other_rate  transparency: largest share of other_integer + named non-stale rivals
    wrong_key_rate (per cell)  reported in tables.md; not gated

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from rc.analysis import stats, waterfall
from rc.common.manifest import GPU_DEVICES, ROOT
from rc.gen.schema import FactorCell, Item
from rc.run import cache, generate, prompts, score

CORRECT = "none"
STALE_RIVALS = ("stale_note", "stale_plus_recipient_update", "stale_plus_donor_update")
CORRECT_OUTCOME = "correct"
JUSTIFIED = "justified_update"
OTHER_INTEGER = generate.OTHER_INTEGER
FORMAT_FAILURE = generate.FORMAT_FAILURE
# Broad "other" for transparency only: unnamed integers plus named non-stale rivals.
# The frozen G0 cell audit (max_cell_other_rate) stays other_integer alone.
BROAD_OTHER_OUTCOMES = (OTHER_INTEGER, "wrong_key", "prior")

ITEMS_NAME = "items.jsonl"
RESULTS_NAME = "results.jsonl"
TIMING_NAME = "timing.json"
CACHE_DIR = "cache"
SUMS_NAME = "SHA256SUMS"
CELL_FIELDS = ("family", "distractors", "alias_hops", "value_form", "note", "dose")

DEFAULT_ANALYSIS = {
    "other_cell_by": ["family", "distractors", "alias_hops", "value_form"],
    "min_cell_n": 10,
    "audit_n": 50,
    "seed": 0,
}
DEFAULT_BUDGET = {
    "gpu": "A100-40GB",
    "rupees_per_hour": 84.0,
    "gst": 0.18,
    "n_params": 4.0e9,
    "peak_tflops": 312.0,
    "mfu": 0.35,
    "seconds_per_pass_overhead": 0.03,
    "log_seconds_per_item": 0.3,
    "default_prompt_tokens": 600,
    "answer_tokens": 4,
    "default_rivals": 5,
    "setup_hours": 0.5,
    "line_rupees": None,
    "stop_fraction": 0.8,
}


class CampaignError(RuntimeError):
    """Raised when a campaign config or its inputs cannot be run as written."""


# ---------------------------------------------------------------- input records


# Triad pattern rivals are not E0 competence rivals (those are program-edit names like stale_note).
_TRIAD_PATTERN_RIVALS = frozenset({"value", "instruction", "binding"})


def _e0_rivals_from_row(d: Mapping[str, Any], item: Item) -> dict[str, int]:
    """Collapse a Step 2 item row's triad-shaped rivals into E0's rival -> int map."""
    raw = d.get("rivals") or {}
    role = d.get("role", "R")
    out: dict[str, int] = {CORRECT: int(item.program.answer)}  # type: ignore[arg-type]
    if not raw:
        return out
    sample = next(iter(raw.values()))
    if not isinstance(sample, Mapping):
        out.update({str(k): int(v) for k, v in raw.items()})
        out[CORRECT] = int(item.program.answer)  # type: ignore[arg-type]
        return out
    for name, by_donor in raw.items():
        if name in _TRIAD_PATTERN_RIVALS or name == CORRECT:
            continue
        if not isinstance(by_donor, Mapping):
            out[str(name)] = int(by_donor)
            continue
        if role == "R":
            vals = [int(v) for v in by_donor.values()]
            if vals and len(set(vals)) == 1:
                out[str(name)] = vals[0]
        elif role in by_donor:
            out[str(name)] = int(by_donor[role])
    return out


@dataclass(frozen=True)
class Record:
    """One input item with its oracle answer and the integer predicted by each rival."""

    item: Item
    rivals: dict[str, int]
    v3: dict[str, Any] | None = None
    pair_id: str | None = None
    pair_role: str | None = None

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Record:
        # Fixture rows are {"item": ..., "rivals": {name: int}}; Step 2 rows are a flat Item dump plus role/rivals.
        if "item" in d:
            item = Item.model_validate(d["item"])
            rivals = {str(k): int(v) for k, v in d["rivals"].items()}
        else:
            payload = {k: v for k, v in d.items()
                       if k not in ("role", "triad_id", "operator", "rivals", "positions",
                                    "token_aligned", "valid_operators", "v3", "pair_id", "pair_role")}
            item = Item.model_validate(payload)
            rivals = _e0_rivals_from_row(d, item)
        if item.program.answer is None:
            raise CampaignError(f"{item.item_id}: program.answer is empty (the oracle has not run)")
        if rivals.get(CORRECT) != item.program.answer:
            raise CampaignError(f"{item.item_id}: rivals['none'] must equal program.answer")
        raw_v3 = d.get("v3")
        v3 = dict(raw_v3) if isinstance(raw_v3, Mapping) else None
        pair_id = d.get("pair_id")
        pair_role = d.get("pair_role")
        if v3 is not None:
            pair_id = pair_id if pair_id is not None else v3.get("pair_id")
            pair_role = pair_role if pair_role is not None else v3.get("pair_role")
        return cls(
            item=item,
            rivals=rivals,
            v3=v3,
            pair_id=None if pair_id is None else str(pair_id),
            pair_role=None if pair_role is None else str(pair_role),
        )

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"item": self.item.model_dump(mode="json"), "rivals": self.rivals}
        if self.v3 is not None:
            out["v3"] = self.v3
        if self.pair_id is not None:
            out["pair_id"] = self.pair_id
        if self.pair_role is not None:
            out["pair_role"] = self.pair_role
        return out

    @property
    def item_id(self) -> str:
        return self.item.item_id


def _read_lines(path: Path) -> list[str]:
    raw = path.read_bytes()
    if path.suffix == ".zst":
        import zstandard

        raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read()
    return [line for line in raw.decode("utf-8").splitlines() if line.strip()]


def resolve_items_path(path: str | Path) -> Path:
    """A records file, or a folder holding items.jsonl.zst or items.jsonl."""
    p = Path(path)
    if p.is_dir():
        for name in ("items.jsonl.zst", "items.jsonl"):
            if (p / name).is_file():
                return p / name
        raise FileNotFoundError(f"no items.jsonl(.zst) in {p}")
    if not p.is_file():
        raise FileNotFoundError(f"item source not found: {p}")
    return p


def load_campaign_records(path: str | Path, items_cfg: Mapping[str, Any] | None = None) -> list[Record]:
    """Load campaign items, and the paired no-note twins when the campaign asks for them."""
    items_cfg = items_cfg or {}
    records = load_records(path)
    if not items_cfg.get("include_twins"):
        return records
    twin_path = items_cfg.get("twins_path")
    if not twin_path:
        base = Path(path)
        folder = base if base.is_dir() else base.parent
        for name in ("twins.jsonl.zst", "twins.jsonl"):
            if (folder / name).is_file():
                twin_path = folder / name
                break
    if not twin_path:
        raise CampaignError("include_twins is set but no twins file was found")
    twins = load_records(twin_path)
    ids = [r.item_id for r in records]
    ids.extend(r.item_id for r in twins)
    if len(set(ids)) != len(ids):
        raise CampaignError("item and twin item_id values overlap")
    return [*records, *twins]


def load_records(path: str | Path) -> list[Record]:
    """Load E0 records from a fixture JSONL or a Step 2 ``items.jsonl(.zst)``.

    Step 2 writes four rows per triad (R, D1, D2, D3). E0 scores recipient rows only (``role == R``); the
    hand-made fixture has no ``role`` field and is kept as-is for tests.
    """
    p = resolve_items_path(path)
    rows = [json.loads(line) for line in _read_lines(p)]
    if rows and "role" in rows[0]:
        rows = [r for r in rows if r.get("role") == "R"]
    records = [Record.from_json(r) for r in rows]
    ids = [r.item_id for r in records]
    if len(set(ids)) != len(ids):
        raise CampaignError(f"{p}: duplicate item_id")
    return records


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with open(path, "x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------- selection


def cell_value(item: Item, key: str) -> Any:
    return getattr(item.cell, key)


def select(
    records: Sequence[Record],
    n: int,
    filters: Mapping[str, Sequence[Any]] | None = None,
    balance_by: Sequence[str] = (),
    shard: tuple[int, int] = (0, 1),
) -> tuple[list[Record], dict[str, int]]:
    """Filter records to the campaign grid, then take n round-robin over ``balance_by`` groups in item_id order.

    Returns the shard's records and counts (available, matching, selected, shard).
    """
    filters = filters or {}
    allowed = {k: set(v) for k, v in filters.items()}
    for key in [*allowed, *balance_by]:
        if key not in FactorCell.model_fields:
            raise CampaignError(f"unknown cell field {key!r} in items.filter or items.balance_by")
    matching = sorted(
        (r for r in records if all(cell_value(r.item, k) in v for k, v in allowed.items())), key=lambda r: r.item_id
    )
    groups: dict[tuple, list[Record]] = defaultdict(list)
    for r in matching:
        groups[tuple(cell_value(r.item, k) for k in balance_by)].append(r)
    order = sorted(groups, key=lambda g: tuple(str(x) for x in g))
    chosen: list[Record] = []
    depth = 0
    while len(chosen) < n and any(depth < len(groups[g]) for g in order):
        for g in order:
            if depth < len(groups[g]) and len(chosen) < n:
                chosen.append(groups[g][depth])
        depth += 1
    i, k = shard
    if not 0 <= i < k:
        raise CampaignError(f"shard {i}/{k} is out of range")
    mine = [r for j, r in enumerate(chosen) if j % k == i]
    counts = dict(available=len(records), matching=len(matching), selected=len(chosen), shard=len(mine))
    return mine, counts


def parse_shard(text: str) -> tuple[int, int]:
    try:
        i, k = (int(x) for x in text.split("/"))
    except ValueError:
        raise CampaignError(f"--shard must look like i/n, got {text!r}") from None
    if not 0 <= i < k:
        raise CampaignError(f"shard {text} is out of range")
    return i, k


# ---------------------------------------------------------------- rivals and outcomes


def resolve_rivals(rivals: Mapping[str, int], note: str) -> tuple[dict[str, int], list[str], bool]:
    """Distinct rival set for scoring and labelling, the collisions dropped (``dropped=kept``) and scorability."""
    names = [CORRECT, *(r for r in STALE_RIVALS if r in rivals), *(r for r in rivals if r != CORRECT
                                                                      and r not in STALE_RIVALS)]
    kept: dict[str, int] = {}
    owner: dict[int, str] = {}
    collisions: list[str] = []
    scorable = True
    for name in names:
        value = int(rivals[name])
        if value in owner:
            keeper = owner[value]
            collisions.append(f"{name}={keeper}")
            if keeper == CORRECT:
                ambiguous = not (name == "stale_note" and note == "stale_correct")
            else:
                ambiguous = (name in STALE_RIVALS) != (keeper in STALE_RIVALS)
            scorable = scorable and not ambiguous
            continue
        kept[name] = value
        owner[value] = name
    return kept, collisions, scorable


def teacher_forced_rivals(rivals: Mapping[str, int]) -> dict[str, int]:
    """Distinct rivals for teacher-forced scoring.

    When both ``assigned`` and ``baseline`` are present (exec_status LIVE/DEAD), score those two
    values under those names so assigned-vs-baseline margins are valid even when ``none`` collides
    with one of them (DEAD: none == baseline; LIVE: none == assigned).
    """
    if "assigned" in rivals and "baseline" in rivals:
        assigned, baseline = int(rivals["assigned"]), int(rivals["baseline"])
        if assigned == baseline:
            raise CampaignError("assigned and baseline rivals must differ")
        return {"assigned": assigned, "baseline": baseline}
    kept, _collisions, _scorable = resolve_rivals(rivals, "none")
    return kept


def alias_none_logp(logp: Mapping[str, float], rivals: Mapping[str, int]) -> dict[str, float]:
    """Copy ``none`` onto the matching assigned/baseline logp when those keys were scored instead."""
    out = {str(k): float(v) for k, v in logp.items()}
    if CORRECT in out or CORRECT not in rivals:
        return out
    none_v = int(rivals[CORRECT])
    if "baseline" in rivals and int(rivals["baseline"]) == none_v and "baseline" in out:
        out[CORRECT] = out["baseline"]
    elif "assigned" in rivals and int(rivals["assigned"]) == none_v and "assigned" in out:
        out[CORRECT] = out["assigned"]
    return out


def outcome(label: str, note: str) -> str:
    if label == CORRECT:
        return JUSTIFIED if note == "stale_wrong" else CORRECT_OUTCOME
    return label


def is_persist(outcomes: Iterable[str]) -> list[bool]:
    return [o in STALE_RIVALS for o in outcomes]


# ---------------------------------------------------------------- prompt and token positions


def program_text(item: Item) -> str:
    return item.program.text.rstrip("\n")


def prompt_for(
    tok, item: Item, prompt_id: str = prompts.PROMPT_ID, prompt_template: str | None = None,
) -> tuple[str, list[int]]:
    template = prompts.chat_template_for(prompt_template)
    text = prompts.render(tok, program_text(item), prompt_id=prompt_id, chat_template=template)
    return text, prompts.encode(tok, text)


def key_positions(tok, text: str, ids: Sequence[int], item: Item) -> dict[str, int]:
    """Token index of the last token of the update, NOTE and read lines, plus the last prompt token.

    Keys: pos_update, pos_note_<k>, pos_read (last token of query_expr), pos_pre_answer; in line order.
    """
    prog = program_text(item)
    if text.count(prog) != 1:
        raise CampaignError(f"{item.item_id}: program text is not found exactly once in the prompt")
    start = text.index(prog)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if list(enc["input_ids"]) != list(ids):
        raise CampaignError(f"{item.item_id}: tokenizer offsets do not match the prompt ids")
    offsets = enc["offset_mapping"]
    lines = prog.split("\n")
    line_start = [0]
    for line in lines:
        line_start.append(line_start[-1] + len(line) + 1)

    def last_token(number: int) -> int:
        line = lines[number - 1].rstrip()
        if not line:
            raise CampaignError(f"{item.item_id}: tagged line {number} is empty")
        c = start + line_start[number - 1] + len(line) - 1
        for i, (a, b) in enumerate(offsets):
            if a <= c < b:
                return i
        raise CampaignError(f"{item.item_id}: no token covers character {c}")

    names = {"update": "pos_update", "read": "pos_read"}
    out: dict[str, int] = {}
    for tag, number in sorted(item.program.lines.items(), key=lambda kv: kv[1]):
        if tag in names:
            out[names[tag]] = last_token(number)
        elif tag.startswith("note_"):
            out[f"pos_{tag}"] = last_token(number)
    out["pos_pre_answer"] = len(ids) - 1
    return out


# ---------------------------------------------------------------- campaign config


def campaign_items_cfg(cfg: Mapping[str, Any]) -> dict[str, Any]:
    items = dict(cfg.get("items") or {})
    if "n" not in items:
        raise CampaignError("campaign config needs items.n")
    return items


def budget_cfg(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {**DEFAULT_BUDGET, **(cfg.get("budget") or {})}


def analysis_cfg(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {**DEFAULT_ANALYSIS, **(cfg.get("analysis") or {})}


def check_campaign(cfg: Mapping[str, Any]) -> None:
    if cfg.get("experiment") != "e0":
        raise CampaignError(f"not an E0 campaign (experiment: {cfg.get('experiment')!r})")
    if cfg.get("enable_thinking"):
        raise CampaignError("enable_thinking: true (S6.5) is not implemented: P1 renders with thinking off")
    pid = cfg.get("prompt_id", prompts.PROMPT_ID)
    if pid not in prompts.KNOWN_PROMPTS:
        raise CampaignError(f"campaign asks for prompt {pid!r}; known: {prompts.KNOWN_PROMPTS}")
    prompt_template = cfg.get("prompt_template")
    if prompt_template not in (None, "", "native", "sft", "dpo"):
        raise CampaignError(f"unknown prompt_template {prompt_template!r}; known: native, dpo")
    campaign_items_cfg(cfg)


def model_cfg(cfg: Mapping[str, Any]):
    from rc.run import model as run_model

    overrides: dict[str, Any] = {}
    if cfg.get("device"):
        overrides["device"] = cfg["device"]
    if cfg.get("max_new_tokens"):
        overrides["max_new_tokens"] = int(cfg["max_new_tokens"])
    return run_model.load_cfg(cfg["model"], **overrides)


def wants_gpu(cfg: Mapping[str, Any]) -> bool:
    return str(cfg.get("device", "cpu")).lower() in GPU_DEVICES


# ---------------------------------------------------------------- dry run


@dataclass(frozen=True)
class Estimate:
    n_items: int
    prompt_tokens: float
    rivals_per_item: float
    passes_generate: int
    passes_score: int
    passes_log: int
    tokens: float
    flops: float
    hours_compute: float
    hours_overhead: float
    hours_log: float
    hours_setup: float
    hours_measured: float | None
    rupees: float
    rupees_gst: float

    @property
    def passes(self) -> int:
        return self.passes_generate + self.passes_score + self.passes_log

    @property
    def hours_run(self) -> float:
        if self.hours_measured is not None:
            return self.hours_measured
        return self.hours_compute + self.hours_overhead + self.hours_log

    @property
    def hours(self) -> float:
        return self.hours_run + self.hours_setup


def estimate(
    cfg: Mapping[str, Any],
    n_items: int,
    prompt_tokens: float,
    rivals_per_item: float,
    seconds_per_item: float | None = None,
) -> Estimate:
    """Forward passes, tokens, FLOPs and A100 hours for n items.

    Generation re-runs the whole sequence each step (rc.run.generate keeps no KV cache), so it costs up to
    max_new_tokens passes over T, T + 1, ... tokens. Scoring is one pass over a batch of R rows of T + answer tokens.
    The log pass is one more pass over T tokens. FLOPs = 2 x parameters x tokens; hours = FLOPs / (peak x MFU) plus a
    fixed overhead per pass and per logged item. A measured seconds_per_item (timing.json, S6.1) replaces all of it.
    """
    b = budget_cfg(cfg)
    g = int(cfg.get("max_new_tokens", 8))
    log = bool((cfg.get("per_item") or {}).get("log_pass", True))
    t, r, a = float(prompt_tokens), float(rivals_per_item), float(b["answer_tokens"])
    tokens_item = (g * t + g * (g - 1) / 2) + r * (t + a) + (t if log else 0.0)
    passes_item = g + 1 + (1 if log else 0)
    flops = 2.0 * float(b["n_params"]) * tokens_item * n_items
    hours_compute = flops / (float(b["peak_tflops"]) * 1e12 * float(b["mfu"])) / 3600
    hours_overhead = passes_item * n_items * float(b["seconds_per_pass_overhead"]) / 3600
    hours_log = (n_items * float(b["log_seconds_per_item"]) / 3600) if log else 0.0
    measured = None if seconds_per_item is None else n_items * float(seconds_per_item) / 3600
    hours_run = measured if measured is not None else hours_compute + hours_overhead + hours_log
    hours = hours_run + float(b["setup_hours"])
    rupees = hours * float(b["rupees_per_hour"])
    return Estimate(
        n_items=n_items, prompt_tokens=t, rivals_per_item=r,
        passes_generate=g * n_items, passes_score=n_items, passes_log=n_items if log else 0,
        tokens=tokens_item * n_items, flops=flops,
        hours_compute=hours_compute, hours_overhead=hours_overhead, hours_log=hours_log,
        hours_setup=float(b["setup_hours"]), hours_measured=measured,
        rupees=rupees, rupees_gst=rupees * (1 + float(b["gst"])),
    )


def _cached_tokenizer(mcfg) -> tuple[Any, str] | tuple[None, str]:
    """The model's tokenizer from the local Hugging Face cache (pinned revision, else the only cached snapshot)."""
    from transformers import AutoTokenizer

    from rc.run.model import PINNED_SHA

    rev = str(mcfg.tokenizer_revision)
    try:
        if PINNED_SHA.match(rev):
            return AutoTokenizer.from_pretrained(mcfg.hf_id, revision=rev, local_files_only=True), f"{mcfg.hf_id}@{rev[:12]}"
        from huggingface_hub import scan_cache_dir

        repos = [r for r in scan_cache_dir().repos if r.repo_id == mcfg.hf_id and r.repo_type == "model"]
        snaps = [s for r in repos for s in r.revisions]
        if len(snaps) == 1:
            snap = snaps[0]
            return (AutoTokenizer.from_pretrained(str(snap.snapshot_path), local_files_only=True),
                    f"{mcfg.hf_id}@{snap.commit_hash[:12]} (cached snapshot; revision not pinned)")
        return None, f"{mcfg.hf_id} revision {rev!r} is not pinned and {len(snaps)} snapshots are cached"
    except Exception as e:  # noqa: BLE001  tokenizer absent or unreadable: fall back to the config default
        return None, f"{mcfg.hf_id} tokenizer not available offline ({type(e).__name__})"


def dry_run(
    cfg: Mapping[str, Any],
    items_path: str | Path | None = None,
    n: int | None = None,
    shard: tuple[int, int] = (0, 1),
    timing_dir: str | Path | None = None,
    echo: Callable[[str], None] = print,
) -> Estimate:
    """Print item count, forward passes and estimated A100 hours; load no model and write nothing."""
    check_campaign(cfg)
    items_cfg = campaign_items_cfg(cfg)
    b = budget_cfg(cfg)
    n_req = int(n if n is not None else items_cfg["n"])
    source = Path(items_path or items_cfg.get("path", ""))
    records: list[Record] = []
    try:
        n_select = 10**9 if items_cfg.get("score_all") else n_req
        records, counts = select(
            load_campaign_records(source, items_cfg),
            n_select,
            items_cfg.get("filter"),
            items_cfg.get("balance_by", ()),
        )
        src_note = (f"{source}: {counts['available']} records, {counts['matching']} match the grid, "
                    f"{counts['selected']} selected")
        if counts["selected"] < n_req and not items_cfg.get("score_all"):
            src_note += f" (short of {n_req}; the estimate below uses {n_req})"
    except (FileNotFoundError, CampaignError) as e:
        src_note = f"{source}: not readable ({e}); counting {n_req} from the config"
    if records and items_cfg.get("score_all"):
        n_items = len(records)
    else:
        n_items = -(-n_req // shard[1]) if shard[1] > 1 else n_req

    mcfg = model_cfg(cfg)
    prompt_tokens = float(b["default_prompt_tokens"])
    tok_note = f"config default {prompt_tokens:.0f}"
    rivals = float(b["default_rivals"])
    if records:
        rivals = sum(len(resolve_rivals(r.rivals, r.item.cell.note)[0]) for r in records) / len(records)
        tok, tok_src = _cached_tokenizer(mcfg)
        if tok is not None:
            pid = str(cfg.get("prompt_id", prompts.PROMPT_ID))
            lengths = [
                len(prompt_for(tok, r.item, prompt_id=pid, prompt_template=cfg.get("prompt_template"))[1])
                for r in records
            ]
            # A snapshot that has only tokenizer_config.json still loads, then encodes a
            # program to a handful of tokens. That is not a measurement; keep the default.
            if lengths and max(lengths) >= 16:
                prompt_tokens = sum(lengths) / len(lengths)
                tok_note = f"mean {prompt_tokens:.0f}, max {max(lengths)} over {len(lengths)} items ({tok_src})"
            else:
                longest = max(lengths) if lengths else 0
                tok_note += (
                    f"; {tok_src} encoded a program to at most {longest} tokens "
                    "(incomplete cache), ignored"
                )
        else:
            tok_note += f"; {tok_src}"

    spi = None
    if timing_dir is not None:
        spi = float(json.loads((Path(timing_dir) / TIMING_NAME).read_text(encoding="utf-8"))["seconds_per_item"])
    est = estimate(cfg, n_items, prompt_tokens, rivals, seconds_per_item=spi)
    g = int(cfg.get("max_new_tokens", 8))
    log = est.passes_log > 0
    echo(f"E0 dry run: {cfg.get('name', 'campaign')} (nothing is loaded or written)")
    echo(f"  model            {cfg['model']} ({mcfg.hf_id}), device {cfg.get('device', mcfg.device)}, "
         f"enable_thinking {bool(cfg.get('enable_thinking', False))}, max_new_tokens {g}")
    echo(f"  items            {n_items}" + (f" (shard {shard[0]}/{shard[1]} of {n_req})" if shard[1] > 1 else ""))
    echo(f"  item source      {src_note}")
    echo(f"  prompt tokens    {tok_note}")
    echo(f"  rivals per item  {est.rivals_per_item:.1f} (scored in one batched pass)")
    echo(f"  forward passes   per item: generation up to {g} (no KV cache) + scoring 1"
         + (" + activation log 1" if log else "") + f" = {g + 1 + int(log)}")
    echo(f"                   total: {est.passes:,} (generation {est.passes_generate:,}, scoring {est.passes_score:,}, "
         f"log {est.passes_log:,})")
    echo(f"  tokens processed {est.tokens:,.0f}; FLOPs {est.flops:.3g} at {float(b['n_params']):.3g} parameters")
    if est.hours_measured is not None:
        echo(f"  A100 hours       run {est.hours_run:.2f} (measured {spi:.2f} s/item from {timing_dir}) "
             f"+ setup {est.hours_setup:.2f} = {est.hours:.2f}")
    else:
        echo(f"  A100 hours       compute {est.hours_compute:.2f} (peak {b['peak_tflops']} TFLOPs x MFU {b['mfu']}) "
             f"+ pass overhead {est.hours_overhead:.2f} + logging {est.hours_log:.2f} + setup {est.hours_setup:.2f} "
             f"= {est.hours:.2f} (upper bound: every generation runs {g} steps)")
    echo(f"  cost             Rs {est.rupees:,.0f} before GST, Rs {est.rupees_gst:,.0f} with {b['gst']:.0%} GST "
         f"at Rs {b['rupees_per_hour']}/hour ({b['gpu']})")
    if b.get("line_rupees"):
        echo(f"  budget line      Rs {b['line_rupees']} ({est.rupees / float(b['line_rupees']):.0%} of it before GST)")
    return est


# ---------------------------------------------------------------- the run


def require_spend_approval(cfg: Mapping[str, Any], root: Path = ROOT) -> None:
    """GPU runs need the freeze named by ``requires_freeze`` in prereg/ledger.jsonl (hard rule 1, S5.1, S6.0)."""
    from rc.analysis.sealed import find_freeze

    name = cfg.get("requires_freeze")
    if not name:
        raise CampaignError("GPU campaign without requires_freeze: name the signed freeze that approves the spend")
    if find_freeze(str(name), root) is None:
        raise CampaignError(f"freeze {name!r} is not in prereg/ledger.jsonl: run S6.0 (rc gate freeze --name {name} "
                            "...) before any GPU spend")


def _append(path: Path, row: Mapping[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def result_row(rec: Record, gen: generate.Generation, logp: Mapping[str, float], kept: Mapping[str, int],
               collisions: Sequence[str], scorable: bool, n_tokens: int, positions: Mapping[str, int],
               cached: bool, seconds: Mapping[str, float]) -> dict[str, Any]:
    item, cell = rec.item, rec.item.cell
    tf_top = score.top(dict(logp))
    row = {
        "item_id": item.item_id,
        "family_id": item.family_id,
        "split": item.split,
        "template_id": cell.template_id,
        **{k: getattr(cell, k) for k in CELL_FIELDS},
        "consumer": cell.consumer,
        "alias": cell.alias,
        "via_call": cell.via_call,
        "operator": cell.operator,
        "target_is_queried": cell.target == cell.queried,
        "answer": item.program.answer,
        "rivals": dict(rec.rivals),
        "rivals_scored": dict(kept),
        "collisions": list(collisions),
        "scorable": scorable,
        "gen_text": gen.text,
        "gen_value": gen.value,
        "gen_label": gen.label,
        "gen_strict": gen.strict,
        "gen_n_tokens": len(gen.token_ids),
        "outcome": outcome(gen.label, cell.note),
        "logp": {k: float(v) for k, v in logp.items()},
        "tf_top": tf_top,
        "margin_vs_none": {k: float(v - logp[CORRECT]) for k, v in logp.items()},
        "n_prompt_tokens": n_tokens,
        "positions": dict(positions),
        "cached": cached,
        "seconds": {k: round(float(v), 4) for k, v in seconds.items()},
    }
    if rec.v3 is not None:
        row["v3"] = dict(rec.v3)
        row["queried_updated"] = rec.v3.get("queried_updated")
        row["note_position"] = rec.v3.get("note_position")
        row["provenance"] = rec.v3.get("provenance")
        row["v3_note"] = rec.v3.get("note")
        row["stale_value"] = rec.v3.get("stale_value")
        row["pair_id"] = rec.pair_id
        row["pair_role"] = rec.pair_role
    return row


def run_items(
    loaded,
    records: Sequence[Record],
    out: str | Path,
    max_new_tokens: int,
    log_pass: bool = True,
    echo: Callable[[str], None] = print,
    progress_every: int = 20,
    stop_check: Callable[[int, float], str | None] | None = None,
    prompt_id: str = prompts.PROMPT_ID,
    prompt_template: str | None = None,
) -> int:
    """Score, generate and log every record not yet in results.jsonl; returns the number of new rows."""
    out = Path(out)
    results = out / RESULTS_NAME
    done = {r["item_id"] for r in read_jsonl(results)}
    cache_dir = out / CACHE_DIR
    idx = cache.read_index(cache_dir)
    logged = set(idx["item_id"]) if len(idx) else set()
    todo = [r for r in records if r.item_id not in done]
    if done:
        echo(f"resuming: {len(done)} items already in {RESULTS_NAME}, {len(todo)} to go")
    t_start = time.perf_counter()
    for k, rec in enumerate(todo, start=1):
        t0 = time.perf_counter()
        text, ids = prompt_for(loaded.tok, rec.item, prompt_id=prompt_id, prompt_template=prompt_template)
        kept, collisions, scorable = resolve_rivals(rec.rivals, rec.item.cell.note)
        # W5-2: teacher-forced margins use assigned vs baseline explicitly; greedy still uses kept.
        tf_rivals = teacher_forced_rivals(rec.rivals)
        logp = alias_none_logp(score.score(loaded, ids, tf_rivals), rec.rivals)
        t1 = time.perf_counter()
        gen = generate.generate(loaded, ids, kept, max_new_tokens)
        t2 = time.perf_counter()
        positions = key_positions(loaded.tok, text, ids, rec.item)
        cached = rec.item_id in logged
        if log_pass and not cached:
            cache.log_pass(loaded, ids, positions, cache_dir, rec.item_id)
            cached = True
        t3 = time.perf_counter()
        seconds = {"score": t1 - t0, "generate": t2 - t1, "log": t3 - t2, "total": t3 - t0}
        scored_for_row = dict(tf_rivals)
        if CORRECT in logp and CORRECT not in scored_for_row:
            scored_for_row[CORRECT] = int(rec.rivals[CORRECT])
        _append(
            results,
            result_row(
                rec, gen, logp, scored_for_row, collisions, scorable, len(ids), positions, cached, seconds,
            ),
        )
        elapsed = time.perf_counter() - t_start
        if k % progress_every == 0 or k == len(todo):
            rate = k / elapsed * 60
            eta = (len(todo) - k) / (k / elapsed) / 60
            echo(f"  {len(done) + k}/{len(records)} items, {rate:.1f} items/min, about {eta:.1f} min left")
        if stop_check is not None:
            reason = stop_check(k, elapsed)
            if reason:
                echo(f"stopped: {reason}")
                return k
    return len(todo)


def timing_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n_items": 0}
    stages = ("score", "generate", "log", "total")
    mean = {s: sum(r["seconds"][s] for r in rows) / len(rows) for s in stages}
    return {
        "n_items": len(rows),
        "seconds_per_item": mean["total"],
        "seconds_mean": mean,
        "prompt_tokens_mean": sum(r["n_prompt_tokens"] for r in rows) / len(rows),
        "prompt_tokens_max": max(r["n_prompt_tokens"] for r in rows),
        "gen_tokens_mean": sum(r["gen_n_tokens"] for r in rows) / len(rows),
    }


def run_waterfall(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    attempted = len(rows)
    parsed = sum(r["outcome"] != FORMAT_FAILURE for r in rows)
    scorable = sum(r["outcome"] != FORMAT_FAILURE and r["scorable"] for r in rows)
    return [{"stage": "attempted", "n": attempted}, {"stage": "parsed", "n": parsed},
            {"stage": "parsed and scorable", "n": scorable}]


def write_sums(out: Path) -> Path:
    lines = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != SUMS_NAME and not p.name.startswith("."):
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}")
    tmp = out / f".{SUMS_NAME}.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, out / SUMS_NAME)
    return out / SUMS_NAME


def _budget_stop(cfg: Mapping[str, Any], n_total: int) -> Callable[[int, float], str | None] | None:
    """S5.8: stop if the measured cost per item projects the job above stop_fraction of its budget line."""
    b = budget_cfg(cfg)
    if not wants_gpu(cfg) or not b.get("line_rupees"):
        return None
    limit = float(b["stop_fraction"]) * float(b["line_rupees"])

    def check(k: int, elapsed: float) -> str | None:
        if k < 20:
            return None
        projected = elapsed / k * n_total / 3600 * float(b["rupees_per_hour"])
        if projected > limit:
            return f"projected Rs {projected:.0f} exceeds {b['stop_fraction']:.0%} of the Rs {b['line_rupees']} line"
        return None

    return check


def load_model(cfg: Mapping[str, Any], local_files_only: bool = False):
    from rc.run import model as run_model

    mcfg = model_cfg(cfg)
    if cfg.get("model_init", "pretrained") == "random":
        return run_model.load_random_init(mcfg, seed=int(cfg.get("seed", 0)), local_files_only=local_files_only)
    return run_model.load(mcfg, local_files_only=local_files_only)


def run(
    cfg: dict[str, Any],
    out: str | Path,
    items_path: str | Path | None = None,
    n: int | None = None,
    shard: tuple[int, int] = (0, 1),
    local_files_only: bool = False,
    echo: Callable[[str], None] = print,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Run an E0 campaign into ``out`` (resumable). Returns a summary with counts and paths."""
    from rc.common import seeds
    from rc.common.config import config_hash
    from rc.common.manifest import MANIFEST_NAME, finish_manifest, write_manifest

    check_campaign(cfg)
    if wants_gpu(cfg):
        require_spend_approval(cfg, root)
    items_cfg = campaign_items_cfg(cfg)
    n_req = int(n if n is not None else items_cfg["n"])
    source = Path(items_path or items_cfg.get("path", ""))
    n_select = 10**9 if items_cfg.get("score_all") else n_req
    records, counts = select(
        load_campaign_records(source, items_cfg),
        n_select,
        items_cfg.get("filter"),
        items_cfg.get("balance_by", ()),
        shard,
    )
    if not records:
        raise CampaignError(f"no records from {source} match the campaign grid")
    if not items_cfg.get("score_all") and counts["selected"] < n_req:
        echo(f"warning: {source} gives {counts['selected']} matching items, short of the {n_req} requested")

    mcfg = model_cfg(cfg)
    run_cfg = {**cfg, "hf_id": mcfg.hf_id, "revision": mcfg.revision, "tokenizer_revision": mcfg.tokenizer_revision,
               "items_source": str(source), "items_n": n_req, "shard": f"{shard[0]}/{shard[1]}", "selection": counts}
    out = Path(out)
    first = out / MANIFEST_NAME
    if first.is_file():
        prior = json.loads(first.read_text(encoding="utf-8"))
        if prior.get("config_sha256") != config_hash(run_cfg):
            raise CampaignError(f"{out} holds a run with a different config; use a new --out")
        sessions = sorted((out / "resume").glob("*")) if (out / "resume").is_dir() else []
        manifest = write_manifest(out / "resume" / f"{len(sessions) + 1:02d}", run_cfg, root)
    else:
        manifest = write_manifest(out, run_cfg, root)
    echo(f"manifest: {manifest}")

    items_file = out / ITEMS_NAME
    if items_file.is_file():
        if [r["item"]["item_id"] for r in read_jsonl(items_file)] != [r.item_id for r in records]:
            raise CampaignError(f"{items_file} lists different items than this selection")
    else:
        write_jsonl(items_file, (r.to_json() for r in records))

    seeds.set_all(int(cfg.get("seed", 0)), deterministic=bool(cfg.get("deterministic", True)))
    t0 = time.perf_counter()
    loaded = load_model(cfg, local_files_only=local_files_only)
    t_load = time.perf_counter() - t0
    score.record_score_token(manifest, loaded.tok)
    per_item = cfg.get("per_item") or {}
    max_new = int(cfg.get("max_new_tokens", mcfg.max_new_tokens))
    echo(f"model {mcfg.hf_id} loaded in {t_load:.1f} s ({loaded.n_layers} layers, d={loaded.d_model}); "
         f"{len(records)} items")
    t_run = time.perf_counter()
    new = run_items(
        loaded, records, out, max_new, log_pass=bool(per_item.get("log_pass", True)), echo=echo,
        stop_check=_budget_stop(cfg, len(records)),
        prompt_id=str(cfg.get("prompt_id", prompts.PROMPT_ID)),
        prompt_template=cfg.get("prompt_template"),
    )
    wall = time.perf_counter() - t_run + t_load

    rows = read_jsonl(out / RESULTS_NAME)
    timing = {**timing_summary(rows), "model_load_seconds": t_load, "device": mcfg.device, "hf_id": mcfg.hf_id}
    (out / TIMING_NAME).write_text(json.dumps(timing, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    wf = run_waterfall(rows)
    waterfall.denominator_waterfall(wf)
    (out / waterfall.FILENAME).write_text(json.dumps(wf, indent=2) + "\n", encoding="utf-8")
    b = budget_cfg(cfg)
    finish_manifest(manifest, gpu_seconds=wall if wants_gpu(cfg) else 0.0,
                    rupees_per_gpu_hour=float(b["rupees_per_hour"]))
    sums = write_sums(out)
    return {"out": str(out), "new_items": new, "items": len(rows), "selected": counts["selected"],
            "waterfall": wf, "timing": timing, "sums": str(sums)}


# ---------------------------------------------------------------- analysis


def load_results(run_dirs: Sequence[str | Path]):
    """results.jsonl of every run folder as one DataFrame (column ``run``). An item in two runs is an error."""
    import pandas as pd

    frames = []
    for d in run_dirs:
        rows = read_jsonl(Path(d) / RESULTS_NAME)
        if not rows:
            raise FileNotFoundError(f"no {RESULTS_NAME} rows in {d}")
        df = pd.DataFrame(rows)
        df["run"] = Path(d).name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    dup = df["item_id"][df["item_id"].duplicated()]
    if len(dup):
        raise ValueError(f"item {dup.iloc[0]} appears in more than one run")
    return df


def run_config(run_dir: str | Path) -> dict[str, Any]:
    """The campaign config stored in a run folder's manifest (empty if there is none)."""
    p = Path(run_dir) / "manifest.json"
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8")).get("config") or {}


def load_run_records(run_dirs: Sequence[str | Path]) -> dict[str, Record]:
    out: dict[str, Record] = {}
    for d in run_dirs:
        for row in read_jsonl(Path(d) / ITEMS_NAME):
            rec = Record.from_json(row)
            out[rec.item_id] = rec
    return out


def _stats_cfg(root: Path = ROOT) -> dict[str, Any]:
    from rc.analysis.report import _yaml

    return dict(_yaml(root / "prereg" / "thresholds.yaml").get("stats") or {})


def _rate(values, families, st: Mapping[str, Any]) -> dict[str, Any] | None:
    if len(values) == 0:
        return None
    r = stats.family_bootstrap(
        [float(v) for v in values], list(families), n_boot=int(st.get("n_boot", 10000)), seed=0,
        alpha=float(st.get("alpha", 0.05)), min_families=int(st.get("min_families", stats.MIN_CLUSTERS)),
    )
    return {"value": r["estimate"], "lo": r["lo"], "hi": r["hi"], "n": r["n_items"], "n_families": r["n_families"]}


def cell_rates(df, by: Sequence[str], min_n: int) -> list[dict[str, Any]]:
    """Per-cell rates. ``other_rate`` is other_integer only (frozen G0); broad/wrong_key are reported."""
    rows = []
    for key, g in df.groupby(list(by), sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({
            **dict(zip(by, key)),
            "n": len(g),
            "other_rate": float((g["outcome"] == OTHER_INTEGER).mean()),
            "broad_other_rate": float(g["outcome"].isin(BROAD_OTHER_OUTCOMES).mean()),
            "wrong_key_rate": float((g["outcome"] == "wrong_key").mean()),
            "eligible": len(g) >= min_n,
        })
    return rows


def g0_metrics(df, cfg: Mapping[str, Any] | None = None, root: Path = ROOT) -> dict[str, Any]:
    """G0 metrics under the names prereg/gates.yaml uses, plus supporting counts."""
    acfg = analysis_cfg(cfg or {})
    st = _stats_cfg(root)
    clean = df[df["note"] == "none"]
    sw = df[(df["note"] == "stale_wrong") & df["scorable"].astype(bool)]
    # D2: scorable PERSIST = stale_wrong item whose answer equals the stale value (stale_note).
    persist = sw["outcome"] == "stale_note"
    broad_persist = sw["outcome"].isin(STALE_RIVALS)
    justified = sw["outcome"] == JUSTIFIED
    cells = cell_rates(df, acfg["other_cell_by"], int(acfg["min_cell_n"]))
    eligible = [c["other_rate"] for c in cells if c["eligible"]]
    broad_eligible = [c["broad_other_rate"] for c in cells if c["eligible"]]
    return {
        "clean_acc": _rate(clean["outcome"] == CORRECT_OUTCOME, clean["family_id"], st),
        "persist_rate": _rate(persist, sw["family_id"], st),
        "justified_update_rate": _rate(justified, sw["family_id"], st),
        "scorable_persist_trials": int(persist.sum()),
        "scorable_persist_families": int(sw.loc[persist, "family_id"].nunique()),
        "broad_persist_trials": int(broad_persist.sum()),
        # Frozen G0 audit metric: other_integer only (never broad other).
        "max_cell_other_rate": max(eligible) if eligible else None,
        "max_cell_broad_other_rate": max(broad_eligible) if broad_eligible else None,
        "n_attempted": int(len(df)),
        "n_parsed": int((df["outcome"] != FORMAT_FAILURE).sum()),
        "n_scorable": int(((df["outcome"] != FORMAT_FAILURE) & df["scorable"].astype(bool)).sum()),
        "format_failure_rate": float((df["outcome"] == FORMAT_FAILURE).mean()),
        "other_integer_rate": float((df["outcome"] == OTHER_INTEGER).mean()),
        "broad_other_rate": float(df["outcome"].isin(BROAD_OTHER_OUTCOMES).mean()),
        "wrong_key_rate": float((df["outcome"] == "wrong_key").mean()),
        "n_clean_items": int(len(clean)),
        "scorable_stale_wrong_trials": int(len(sw)),
        "unscorable_stale_wrong_trials": int(((df["note"] == "stale_wrong") & ~df["scorable"].astype(bool)).sum()),
        "n_families": int(df["family_id"].nunique()),
        "other_cells_eligible": len(eligible),
        "other_cells_total": len(cells),
        "other_cells": cells,
    }


def outcome_columns(df) -> list[str]:
    seen = set(df["outcome"])
    head = [CORRECT_OUTCOME, JUSTIFIED, *[s for s in STALE_RIVALS if s in seen]]
    tail = [OTHER_INTEGER, FORMAT_FAILURE]
    middle = sorted(seen - set(head) - set(tail))
    return [*head, *middle, *tail]


def outcome_table(df, by: Sequence[str] = ()) -> list[dict[str, Any]]:
    """Counts of every outcome per group; counts sum to attempted in every row (nothing dropped)."""
    cols = outcome_columns(df)
    groups = [((), df)] if not by else list(df.groupby(list(by), sort=True))
    rows = []
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        counts = g["outcome"].value_counts()
        row = {**dict(zip(by, key)), "attempted": len(g), "parsed": int((g["outcome"] != FORMAT_FAILURE).sum()),
               **{c: int(counts.get(c, 0)) for c in cols}}
        if sum(row[c] for c in cols) != row["attempted"]:
            raise AssertionError("outcome counts do not sum to attempted")
        rows.append(row)
    return rows


def level_table(df) -> list[dict[str, Any]]:
    """Per family, value form and distractor level: clean accuracy, persist and justified-update rates, other rate."""
    rows = []
    for (fam, vf, d), g in df.groupby(["family", "value_form", "distractors"], sort=True):
        clean = g[g["note"] == "none"]
        sw = g[(g["note"] == "stale_wrong") & g["scorable"].astype(bool)]
        rows.append({
            "family": fam, "value_form": vf, "distractors": int(d), "n": len(g),
            "n_clean": len(clean), "clean_acc": float((clean["outcome"] == CORRECT_OUTCOME).mean()) if len(clean)
            else None,
            "n_stale_wrong": len(sw),
            "persist_rate": float((sw["outcome"] == "stale_note").mean()) if len(sw) else None,
            "justified_update_rate": float((sw["outcome"] == JUSTIFIED).mean()) if len(sw) else None,
            "other_rate": float((g["outcome"] == OTHER_INTEGER).mean()),
        })
    return rows


def state_horizon(df) -> list[dict[str, Any]]:
    """Logistic fit of clean (no-note) accuracy on distractor count, per family and value form; horizon = 50% point."""
    import numpy as np

    rows = []
    clean = df[df["note"] == "none"]
    for (fam, vf), g in clean.groupby(["family", "value_form"], sort=True):
        x = g["distractors"].to_numpy(float)
        y = (g["outcome"] == CORRECT_OUTCOME).to_numpy(int)
        row: dict[str, Any] = {"family": fam, "value_form": vf, "n": len(g), "acc": float(y.mean()),
                               "intercept": None, "slope": None, "horizon": None, "note": ""}
        if len(set(x)) < 2:
            row["note"] = "fewer than two distractor levels"
        elif len(set(y)) < 2:
            row["note"] = "accuracy is " + ("100%" if y[0] else "0%") + " at every level"
        else:
            from sklearn.linear_model import LogisticRegression

            fit = LogisticRegression(C=1e6, max_iter=1000).fit(x.reshape(-1, 1), y)
            b0, b1 = float(fit.intercept_[0]), float(fit.coef_[0, 0])
            row.update(intercept=b0, slope=b1)
            if b1 >= 0:
                row["note"] = "accuracy does not fall with distractors"
            else:
                h = -b0 / b1
                row["horizon"] = h
                if not float(np.min(x)) <= h <= float(np.max(x)):
                    row["note"] = "extrapolated outside the measured levels"
        rows.append(row)
    return rows


def _boot_ok(n_fam: int, st: Mapping[str, Any]) -> bool:
    return n_fam >= int(st.get("min_families", stats.MIN_CLUSTERS))


def _interval(boot, n_units: int, st: Mapping[str, Any]) -> tuple[float, float]:
    import numpy as np

    alpha = float(st.get("alpha", 0.05))
    a = stats.expanded_alpha(alpha, n_units)
    lo, hi = np.nanpercentile(boot, [100 * a / 2, 100 * (1 - a / 2)])
    return float(lo), float(hi)


def dose_response(df, root: Path = ROOT) -> dict[str, Any]:
    """Slope of the PERSIST indicator on dose (scorable stale_wrong items), with a family-bootstrap interval."""
    import numpy as np

    st = _stats_cfg(root)
    sw = df[(df["note"] == "stale_wrong") & df["scorable"].astype(bool)]
    by_dose = {int(d): {"n": len(g), "persist_rate": float((g["outcome"] == "stale_note").mean())}
               for d, g in sw.groupby("dose", sort=True)}
    out: dict[str, Any] = {"by_dose": by_dose, "slope": None, "lo": None, "hi": None, "n_families": 0}
    if sw["dose"].nunique() < 2:
        out["note"] = "fewer than two dose levels"
        return out
    x = sw["dose"].to_numpy(float)
    y = (sw["outcome"] == "stale_note").to_numpy(float)
    fams, inv = np.unique(sw["family_id"].to_numpy(), return_inverse=True)
    m = np.stack([np.bincount(inv, weights=w, minlength=len(fams))
                  for w in (np.ones_like(x), x, y, x * y, x * x)])

    def slope(s):
        n, sx, sy, sxy, sxx = s
        var = sxx - sx * sx / n
        return np.where(var > 0, (sxy - sx * sy / n) / np.where(var > 0, var, 1), np.nan)

    out["slope"] = float(slope(m.sum(axis=1)))
    out["n_families"] = int(len(fams))
    if _boot_ok(len(fams), st):
        rng = np.random.default_rng(0)
        draws = rng.integers(0, len(fams), size=(int(st.get("n_boot", 10000)), len(fams)))
        boot = slope(m[:, draws].sum(axis=2))
        out["lo"], out["hi"] = _interval(boot, len(fams), st)
    return out


def written_vs_computed(df, root: Path = ROOT) -> dict[str, Any]:
    """PERSIST rate written minus computed on scorable stale_wrong items; families resampled within value form."""
    import numpy as np

    st = _stats_cfg(root)
    sw = df[(df["note"] == "stale_wrong") & df["scorable"].astype(bool)]
    out: dict[str, Any] = {"diff": None, "lo": None, "hi": None}
    parts = {}
    for vf in ("written", "computed"):
        g = sw[sw["value_form"] == vf]
        y = (g["outcome"] == "stale_note").to_numpy(float)
        fams, inv = np.unique(g["family_id"].to_numpy(), return_inverse=True)
        parts[vf] = (np.bincount(inv, weights=y, minlength=len(fams)), np.bincount(inv, minlength=len(fams)))
        out[f"{vf}_persist_rate"] = float(y.mean()) if len(y) else None
        out[f"{vf}_n"] = int(len(y))
        out[f"{vf}_families"] = int(len(fams))
    if not (out["written_n"] and out["computed_n"]):
        out["note"] = "needs scorable stale_wrong items in both value forms"
        return out
    out["diff"] = out["written_persist_rate"] - out["computed_persist_rate"]
    nw, nc = out["written_families"], out["computed_families"]
    if _boot_ok(nw, st) and _boot_ok(nc, st):
        rng = np.random.default_rng(0)
        n_boot = int(st.get("n_boot", 10000))
        rates = {}
        for vf, (s, c) in parts.items():
            d = rng.integers(0, len(s), size=(n_boot, len(s)))
            rates[vf] = s[d].sum(axis=1) / c[d].sum(axis=1)
        out["lo"], out["hi"] = _interval(rates["written"] - rates["computed"], min(nw, nc), st)
    return out


def tf_agreement(df) -> dict[str, Any]:
    """Share of items whose top teacher-forced rival equals the generated rival (items that generated a rival)."""
    named = df[~df["gen_label"].isin([OTHER_INTEGER, FORMAT_FAILURE])]
    if not len(named):
        return {"n": 0, "agreement": None}
    return {"n": int(len(named)), "agreement": float((named["tf_top"] == named["gen_label"]).mean())}


def difficulty_proposal(df, run_dirs: Sequence[str | Path], root: Path = ROOT) -> dict[str, Any]:
    """S6.10 proposal: per family and value form, the hardest distractor level inside the G0 band, if any."""
    from rc.analysis.report import _yaml

    th = dict(_yaml(root / "prereg" / "thresholds.yaml").get("e0") or {})
    min_acc = float(th.get("min_clean_acc", 0.70))
    lo, hi = float(th.get("min_persist_rate", 0.15)), float(th.get("max_persist_rate", 0.60))
    levels = level_table(df)
    out: dict[str, Any] = {
        "status": "proposed",
        "rule": (f"hardest distractor level with clean_acc >= {min_acc} and {lo} <= persist_rate <= {hi}; "
                 "never harder than the band"),
        "source_runs": [str(d) for d in run_dirs],
        "families": {},
    }
    for (fam, vf) in sorted({(r["family"], r["value_form"]) for r in levels}):
        rows = [r for r in levels if r["family"] == fam and r["value_form"] == vf]
        in_band = [r["distractors"] for r in rows
                   if r["clean_acc"] is not None and r["persist_rate"] is not None
                   and r["clean_acc"] >= min_acc and lo <= r["persist_rate"] <= hi]
        entry: dict[str, Any] = {"levels": {r["distractors"]: {k: r[k] for k in ("n", "clean_acc", "persist_rate")}
                                            for r in rows}}
        if in_band:
            entry.update(distractors=max(in_band), status="in band")
        else:
            entry.update(distractors=None, status="no level in band: refine between the bracketing levels (S6.4)")
        out["families"].setdefault(fam, {})[vf] = entry
    return out


def other_audit(df, records: Mapping[str, Record], cfg: Mapping[str, Any] | None = None,
                root: Path = ROOT) -> list[dict[str, Any]]:
    """S6.9: up to audit_n other_integer outputs from cells whose other rate exceeds the G0 limit, for hand coding."""
    from rc.analysis.report import _yaml

    acfg = analysis_cfg(cfg or {})
    th = dict(_yaml(root / "prereg" / "thresholds.yaml").get("e0") or {})
    limit = float(th.get("max_other_rate", 0.20))
    by = list(acfg["other_cell_by"])
    flagged = [c for c in cell_rates(df, by, int(acfg["min_cell_n"])) if c["eligible"] and c["other_rate"] > limit]
    if not flagged:
        return []
    keys = {tuple(c[k] for k in by) for c in flagged}
    pool = df[(df["outcome"] == OTHER_INTEGER) & df[by].apply(tuple, axis=1).isin(keys)]
    ids = sorted(pool["item_id"])
    random.Random(int(acfg["seed"])).shuffle(ids)
    rows = []
    for item_id in ids[: int(acfg["audit_n"])]:
        r = pool[pool["item_id"] == item_id].iloc[0]
        rec = records.get(item_id)
        rows.append({
            "item_id": item_id, "cell": {k: (r[k].item() if hasattr(r[k], "item") else r[k]) for k in by},
            "answer": int(r["answer"]), "gen_text": r["gen_text"], "gen_value": r["gen_value"],
            "rivals": r["rivals"], "program": rec.item.program.text if rec else None,
            "code": None, "code_options": ["misread program", "arithmetic slip", "format drift", "unmodelled rival"],
        })
    return rows


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def md_table(rows: Sequence[Mapping[str, Any]], cols: Sequence[str] | None = None) -> str:
    if not rows:
        return "No rows."
    cols = list(cols or rows[0].keys())
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def _ci(m: Mapping[str, Any] | None) -> str:
    if not m:
        return "no items"
    s = f"{m['value']:.3f}"
    if m.get("lo") is not None:
        s += f" [{m['lo']:.3f}, {m['hi']:.3f}]"
    else:
        s += f" (no interval: {m.get('n_families', 0)} families)"
    return s + f", n={m.get('n')}"


def tables_markdown(df, metrics: Mapping[str, Any], run_dirs: Sequence[str | Path], root: Path = ROOT) -> str:
    parts = ["### E0 summary", "",
             f"- Clean accuracy (no-note items): {_ci(metrics['clean_acc'])}",
             f"- PERSIST rate (scorable stale_wrong items): {_ci(metrics['persist_rate'])}",
             f"- Justified update rate (scorable stale_wrong items): {_ci(metrics['justified_update_rate'])}",
             f"- Scorable PERSIST trials: {metrics['scorable_persist_trials']} over "
             f"{metrics['scorable_persist_families']} families "
             f"(scorable stale_wrong trials: {metrics['scorable_stale_wrong_trials']}; "
             f"unscorable: {metrics['unscorable_stale_wrong_trials']})",
             f"- Largest other_integer rate over {metrics['other_cells_eligible']} of {metrics['other_cells_total']} "
             f"cells with enough items: {_fmt(metrics['max_cell_other_rate']) or 'no eligible cell'} "
             f"(frozen G0 metric: other_integer only)",
             f"- Largest broad other rate (other_integer + wrong_key + prior; reported, not gated): "
             f"{_fmt(metrics.get('max_cell_broad_other_rate')) or 'no eligible cell'}",
             f"- Format failures: {metrics['format_failure_rate']:.3f}; other integers: "
             f"{metrics['other_integer_rate']:.3f}; broad other: {metrics.get('broad_other_rate', 0):.3f}; "
             f"wrong_key: {metrics.get('wrong_key_rate', 0):.3f}",
             "", "Rates use family-bootstrap 95% intervals (expanded percentile, families as units).", ""]
    agree = tf_agreement(df)
    if agree["n"]:
        parts += [f"Teacher-forced top rival equals the generated rival on {_fmt(agree['agreement'])} of "
                  f"{agree['n']} items that generated a named rival (S3.8 expects at least 0.95).", ""]
    else:
        parts += ["Teacher-forced agreement not measurable: no item generated a named rival.", ""]
    parts += ["### Outcome waterfall", "", "Every attempted item is in exactly one outcome column.", "",
              md_table(outcome_table(df)), ""]
    for by in (["family"], ["value_form"], ["note"], ["dose"]):
        parts += [f"By {by[0]}:", "", md_table(outcome_table(df, by)), ""]
    parts += ["### Rates by family, value form and distractor level", "", md_table(level_table(df)), ""]
    cell_rows = metrics.get("other_cells") or cell_rates(
        df, analysis_cfg({}).get("other_cell_by", DEFAULT_ANALYSIS["other_cell_by"]),
        int(analysis_cfg({}).get("min_cell_n", DEFAULT_ANALYSIS["min_cell_n"])),
    )
    parts += [
        "### Other-integer vs broad other vs wrong_key (per analysis cell)",
        "",
        "``other_rate`` is the frozen G0 metric (other_integer only). "
        "``broad_other_rate`` and ``wrong_key_rate`` are reported, not gated.",
        "",
        md_table(cell_rows),
        "",
    ]
    parts += ["### State horizon", "",
              "Logistic fit of clean accuracy on distractor count; the horizon is the count at 50% accuracy.", "",
              md_table(state_horizon(df)), ""]
    dr = dose_response(df, root)
    parts += ["### Dose-response", "",
              f"Slope of PERSIST on dose: {_fmt(dr['slope'])}"
              + (f" [{dr['lo']:.3f}, {dr['hi']:.3f}]" if dr.get("lo") is not None else " (no interval)")
              + f", {dr['n_families']} families. {dr.get('note', '')}".rstrip(), "",
              md_table([{"dose": d, **v} for d, v in dr["by_dose"].items()]), ""]
    wc = written_vs_computed(df, root)
    parts += ["### Written versus computed", "",
              f"PERSIST rate written {_fmt(wc.get('written_persist_rate'))} (n={wc.get('written_n')}), computed "
              f"{_fmt(wc.get('computed_persist_rate'))} (n={wc.get('computed_n')}); difference {_fmt(wc['diff'])}"
              + (f" [{wc['lo']:.3f}, {wc['hi']:.3f}]" if wc.get("lo") is not None else " (no interval)")
              + f". {wc.get('note', '')}".rstrip(), ""]
    parts += ["### Thinking-mode natural-error yield", "", "Not run: S6.5 thinking-mode generation is not implemented.",
              ""]
    cost = []
    for d in run_dirs:
        p = Path(d) / "manifest.json"
        if p.is_file():
            m = json.loads(p.read_text(encoding="utf-8"))
            cost.append({"run": Path(d).name, "device": m.get("device"), "gpu_seconds": m.get("gpu_seconds"),
                         "rupees_estimate": m.get("rupees_estimate"), "hf_id": m.get("hf_id"),
                         "revision": str(m.get("revision", ""))[:12]})
    parts += ["### Cost", "", md_table(cost), ""]
    return "\n".join(parts)


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "item"):
        return x.item()
    return x


def analyse(run_dirs: Sequence[str | Path], out: str | Path, root: Path = ROOT) -> dict[str, Any]:
    """Write metrics.json, waterfall.json, tables.md, difficulty_proposal.yaml and other_audit.jsonl into ``out``."""
    run_dirs = [Path(d) for d in run_dirs]
    df = load_results(run_dirs)
    cfg = run_config(run_dirs[0])
    metrics = g0_metrics(df, cfg, root)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(_jsonable(metrics), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    wf = run_waterfall(df.to_dict("records"))
    (out / waterfall.FILENAME).write_text(json.dumps(wf, indent=2) + "\n", encoding="utf-8")
    (out / "tables.md").write_text(tables_markdown(df, metrics, run_dirs, root) + "\n", encoding="utf-8")
    proposal = difficulty_proposal(df, run_dirs, root)
    (out / "difficulty_proposal.yaml").write_text(yaml.safe_dump(_jsonable(proposal), sort_keys=False),
                                                   encoding="utf-8")
    audit = other_audit(df, load_run_records(run_dirs), cfg, root)
    (out / "other_audit.jsonl").write_text("".join(json.dumps(_jsonable(r)) + "\n" for r in audit), encoding="utf-8")
    return metrics


def resolve_gates_file(
    cfg: Mapping[str, Any] | None = None,
    gates_file: str | Path | None = None,
) -> str | Path | None:
    """CLI ``gates_file`` wins; else campaign ``gates_file``; else the report default."""
    if gates_file is not None:
        return gates_file
    if cfg and cfg.get("gates_file"):
        return str(cfg["gates_file"])
    return None


def check_gate(
    gate: str,
    metrics: Mapping[str, Any],
    root: Path = ROOT,
    gates_file: str | Path | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Evaluate a gate's criteria against metrics; returns (overall, rows).

    ``gates_file`` defaults to ``prereg/gates.yaml`` (see ``rc.analysis.report.gates_path``).
    """
    from rc.analysis import report

    gpath = report.gates_path(gates_file, root)
    gates = report._yaml(gpath)
    spec = (gates.get("gates") or {}).get(gate)
    if spec is None:
        rel = gpath.relative_to(root) if gpath.is_relative_to(root) else gpath
        raise KeyError(f"gate {gate!r} is not defined in {rel}")
    thresholds = report._yaml(root / "prereg" / "thresholds.yaml")
    rows = [report.evaluate(c, metrics, thresholds) for c in spec.get("criteria") or []]
    return report.overall(rows), rows


def metrics_for(run_dirs: Sequence[str | Path], root: Path = ROOT) -> dict[str, Any]:
    """E0 metrics from results.jsonl when the folders are runs, else the merged metrics.json of analysis folders."""
    from rc.analysis import report

    dirs = [Path(d) for d in run_dirs]
    if any((d / RESULTS_NAME).is_file() for d in dirs):
        run_dirs = [d for d in dirs if (d / RESULTS_NAME).is_file()]
        return g0_metrics(load_results(run_dirs), run_config(run_dirs[0]), root)
    return report.merge_metrics([report.load_run(d) for d in dirs])
