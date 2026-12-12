"""Generate items (recipients and donors with answers and rival predictions) for one split and write them out.

``generate_items`` draws families that hash into the split, builds ``per_family`` accepted triads for each
(``rc.gen.triads``), audits the result for leakage (``rc.gen.splits.check_leakage``) and writes:

- ``items.jsonl.zst``: one row per program (recipient and D1 to D3): the Item (cell, program with its oracle answer,
  family, split, generator commit, trace path) plus ``role``, ``triad_id`` and the triad's rival predictions under the
  operator the program was rendered with;
- ``triads.jsonl.zst``: one row per triad with item ids, every rival under every operator, the operators that pass
  distinctness, the alignment flag, token positions and the tokenizer revision;
- ``rejections.jsonl``: every rejected draw with its reason;
- ``rejection_rates.json``: draws, rejections and the rate per template;
- ``traces.parquet`` when traces are on (``item_id, step, line, name, path, value``).

The test split's files are written through ``rc.analysis.sealed.write_sealed`` instead of ``out_dir``, and each one's
sha256 goes into ``prereg/ledger.jsonl``.
"""
from __future__ import annotations

import io
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rc.gen.oracle import Oracle
from rc.gen.rivals import DONORS
from rc.gen.schema import Triad
from rc.gen.splits import check_leakage, sample_families, write_split_file, zstd_jsonl
from rc.gen.triads import (
    VALUE_FORMS,
    BuiltTriad,
    RejectionStats,
    TriadBuilder,
    balanced_value_forms,
)

ROLES = ("R", *DONORS)


@dataclass
class GenResult:
    triads: list[BuiltTriad]
    stats: RejectionStats
    rejections: list[dict[str, Any]]
    screen_redraws: int
    files: dict[str, Path]
    leakage: list[str]


def item_rows(triad: Triad) -> list[dict[str, Any]]:
    """The four item rows of a triad, each carrying the triad's rival predictions under its operator."""
    rivals = triad.rivals[triad.operator]
    members = {"R": triad.recipient, **triad.donors}
    rows = []
    for role in ROLES:
        row = members[role].model_dump(mode="json")
        row.update(role=role, triad_id=triad.triad_id, operator=triad.operator, rivals=rivals)
        if role == "R":
            row.update(positions=triad.positions, token_aligned=triad.token_aligned, valid_operators=triad.valid_operators)
        rows.append(row)
    return rows


def triad_row(triad: Triad) -> dict[str, Any]:
    row = triad.model_dump(mode="json", exclude={"recipient", "donors"})
    row["recipient_id"] = triad.recipient.item_id
    row["donor_ids"] = {d: item.item_id for d, item in triad.donors.items()}
    row["answers"] = {r: m.program.answer for r, m in {"R": triad.recipient, **triad.donors}.items()}
    return row


def value_forms_for_family(cfg: dict[str, Any], per_family: int, rng: random.Random) -> list[str]:
    """Per-family value_form schedule: balanced by default, or weighted / fixed when turned off."""
    if cfg.get("balanced_value_forms", True):
        return balanced_value_forms(per_family, rng)
    raw = cfg.get("value_form") or {vf: 1.0 / len(VALUE_FORMS) for vf in VALUE_FORMS}
    if isinstance(raw, str):
        forms, weights = [raw], [1.0]
    else:
        forms = [str(k) for k in raw]
        weights = [float(raw[k]) for k in forms]
    unknown = set(forms) - set(VALUE_FORMS)
    if unknown:
        raise ValueError(f"unknown value_form: {sorted(unknown)}")
    if not forms or sum(weights) <= 0:
        raise ValueError("value_form weights must be positive")
    if len(forms) == 1 or (min(weights) == 0 and max(weights) == sum(weights)):
        chosen = forms[weights.index(max(weights))]
        return [chosen] * per_family
    return [rng.choices(forms, weights=weights, k=1)[0] for _ in range(per_family)]


def generate_items(
    cfg: dict[str, Any],
    split: str,
    *,
    tok: Any,
    out_dir: Path,
    n_families: int,
    per_family: int,
    seed: int,
    commit: str,
    family: str | None = None,
    traces: bool = False,
    tokenizer_revision: str | None = None,
    root: Path | None = None,
) -> GenResult:
    rng = random.Random(seed)
    specs = sample_families(split, n_families, rng, cfg, family)
    stats = RejectionStats()
    rejections: list[dict[str, Any]] = []
    built: list[BuiltTriad] = []
    with Oracle() as oracle:
        builder = TriadBuilder(oracle, tok, cfg, commit, trace=traces, tokenizer_revision=tokenizer_revision)
        for spec in specs:
            for value_form in value_forms_for_family(cfg, per_family, rng):
                result = builder.build(spec, split, rng, stats, rejections, value_form=value_form)
                if result is not None:
                    built.append(result)
        screen_redraws = builder.screen_redraws

    cells = [item.cell for b in built for item in (b.triad.recipient, *b.triad.donors.values())]
    leakage = check_leakage({split: cells})
    if leakage:
        raise RuntimeError("split leakage: " + "; ".join(leakage[:5]))

    rows = [row for b in built for row in item_rows(b.triad)]
    files: dict[str, Path] = {}
    prefix = str(cfg.get("sealed_prefix") or "") if split == "test" else ""

    def split_name(name: str) -> str:
        return f"{prefix}{name}" if prefix else name

    files["items"] = write_split_file(split, out_dir, split_name("items.jsonl.zst"), zstd_jsonl(rows), root)
    files["triads"] = write_split_file(
        split, out_dir, split_name("triads.jsonl.zst"), zstd_jsonl(triad_row(b.triad) for b in built), root,
    )
    log = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rejections)
    files["rejections"] = write_split_file(split, out_dir, split_name("rejections.jsonl"), log.encode("utf-8"), root)
    table = {"split": split, "screen_redraws": screen_redraws, "templates": stats.table()}
    files["rates"] = write_split_file(
        split, out_dir, split_name("rejection_rates.json"), (json.dumps(table, indent=2) + "\n").encode(), root,
    )
    if traces and built:
        import pandas as pd

        frames = [t.to_frame() for b in built for t in b.traces]
        buf = io.BytesIO()
        pd.concat(frames, ignore_index=True).to_parquet(buf, index=False)
        files["traces"] = write_split_file(split, out_dir, "traces.parquet", buf.getvalue(), root)
    return GenResult(built, stats, rejections, screen_redraws, files, leakage)


def format_rates(stats: RejectionStats) -> str:
    rows = stats.table()
    head = f"{'template':22s} {'draws':>6s} {'accepted':>8s} {'rate':>6s} {'collision':>9s} {'signature':>9s} {'align':>6s} {'op-combo':>8s}"
    out = [head]
    for r in rows:
        out.append(
            f"{r['template_id']:22s} {r['draws']:6d} {r['accepted']:8d} {r['rejection_rate']:6.1%} {r['collision']:9d} "
            f"{r['signature']:9d} {r['align']:6d} {r['operator_combo_rejection_rate']:8.1%}"
        )
    return "\n".join(out)
