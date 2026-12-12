"""Deterministic cross-key host item pool for E2 K4.

E0 v3 draws each item independently, so almost no two items share a host inventory
with different update targets. K4 needs exactly that structure: same host
(family, template, keys, start, operator, dose, note), different ``target``.

This module builds that pool with the Tier-1 renderer and the interpreter oracle.
No LLM labels.
"""
from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rc.gen.e0_items_v3 import (
    _operators,
    _pick_family,
    _run_fixed,
    _sample_base,
    templates_of,
)
from rc.gen.factors import load_config
from rc.gen.oracle import Oracle, OracleError
from rc.gen.render import render_program
from rc.gen.schema import Item, Program, family_id_of, item_id_of
from rc.gen.splits import write_split_file, zstd_jsonl
from rc.gen.templates.base import literals_ok, replace_cell

DEFAULT_SEED = 401
DEFAULT_N_HOSTS = 150
DEFAULT_GEN_CONFIG = Path("configs/gen/e0_dev_v3.yaml")
DEFAULT_OUT = Path("store/dev_v3_cross_key")
MAX_DRAWS = 120


def _finish_record(
    cell,
    program: Program,
    split: str,
    commit: str,
    rivals: dict[str, int],
    meta: dict[str, Any],
) -> dict[str, Any]:
    answered = program.model_copy(update={"answer": rivals["none"]})
    item = Item(
        item_id=item_id_of(answered.text, cell),
        split=split,
        family_id=family_id_of(cell),
        cell=cell,
        program=answered,
        generator_commit=commit,
    )
    return {"item": item.model_dump(mode="json"), "rivals": rivals, "v3": meta}


def draw_cross_key_host(
    oracle: Oracle,
    cfg: dict[str, Any],
    rng: random.Random,
    *,
    templates: Sequence[str],
    split: str,
    commit: str,
    seen: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Draw one host and two target variants. Returns (records, rejections)."""
    logged: list[dict[str, Any]] = []
    ops = _operators(cfg, single_digit=False)
    for draw in range(MAX_DRAWS):
        template = templates[rng.randrange(len(templates))]
        distractors = rng.choice(list(cfg.get("distractors", [0, 1])))
        hops = rng.choice(list(cfg.get("alias_hops", [1, 2])))
        try:
            spec = _pick_family(template, rng, cfg, split, int(distractors), int(hops))
            operator = rng.choice(ops)
            base = _sample_base(spec, rng, cfg, split, operator, single_digit=False)
        except (RuntimeError, ValueError) as exc:
            logged.append({"accepted": False, "reason": f"sample:{type(exc).__name__}", "detail": str(exc)[:160]})
            continue
        if len(base.keys) < 2:
            logged.append({"accepted": False, "reason": "too_few_keys"})
            continue
        # Two update targets on the same inventory: queried key and the first other key.
        targets = (base.keys[0], base.keys[1])
        records: list[dict[str, Any]] = []
        ok = True
        answers: list[int] = []
        for target in targets:
            cell = replace_cell(
                base,
                target=target,
                note="none",
                dose=0,
                note_value=None,
                operator=operator,
                value_form="written",
            )
            if not literals_ok(cell):
                ok = False
                logged.append({"accepted": False, "reason": "literals", "target": target})
                break
            try:
                program = render_program(cell)
                _v_true, rivals, oracle_answer = _run_fixed(oracle, program, cell)
            except (RuntimeError, ValueError, KeyError, OracleError) as exc:
                ok = False
                logged.append({
                    "accepted": False,
                    "reason": f"render:{type(exc).__name__}",
                    "target": target,
                    "detail": str(exc)[:160],
                })
                break
            if "wrong_key" not in rivals:
                ok = False
                logged.append({"accepted": False, "reason": "missing_wrong_key", "target": target})
                break
            item_id = item_id_of(program.model_copy(update={"answer": rivals["none"]}).text, cell)
            if item_id in seen:
                ok = False
                logged.append({"accepted": False, "reason": "duplicate", "target": target})
                break
            answers.append(int(oracle_answer))
            meta = {
                "note": "none",
                "pair_role": "none",
                "cross_key_host": True,
                "cross_key_target": target,
                "cross_key_mate_targets": list(targets),
            }
            records.append(_finish_record(cell, program, split, commit, rivals, meta))
        if not ok or len(records) != 2:
            continue
        if answers[0] == answers[1]:
            logged.append({"accepted": False, "reason": "identical_answers", "answers": answers})
            continue
        for record in records:
            seen.add(str(record["item"]["item_id"]))
        return records, logged
    raise RuntimeError(f"could not draw a cross-key host after {MAX_DRAWS} attempts")


def generate_cross_key_pool(
    cfg: dict[str, Any] | Path = DEFAULT_GEN_CONFIG,
    *,
    out_dir: Path = DEFAULT_OUT,
    n_hosts: int = DEFAULT_N_HOSTS,
    seed: int = DEFAULT_SEED,
    split: str = "dev",
    commit: str = "cross-key",
    echo: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Build ``n_hosts`` shared-host pairs (2 items each) and write items + synthetic results."""
    if not isinstance(cfg, dict):
        cfg = load_config(Path(cfg))
    rng = random.Random(int(seed))
    templates = templates_of(cfg)
    records: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    seen: set[str] = set()
    with Oracle() as oracle:
        for index in range(int(n_hosts)):
            host_records, dropped = draw_cross_key_host(
                oracle, cfg, rng, templates=templates, split=split, commit=commit, seen=seen,
            )
            rejections.extend(dropped)
            # Tag mates with a shared host id for provenance.
            host_id = f"ck{seed:04d}_{index:04d}"
            for record in host_records:
                record["v3"] = {**dict(record.get("v3") or {}), "cross_key_host_id": host_id}
                records.append(record)
            if echo and (index + 1) % 25 == 0:
                echo(f"{index + 1}/{n_hosts} cross-key hosts")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    items_path = write_split_file(split, out, "items.jsonl.zst", zstd_jsonl(records))
    results_lines = []
    for record in records:
        item = record["item"]
        rivals = record["rivals"]
        results_lines.append(json.dumps({
            "item_id": item["item_id"],
            "family_id": item["family_id"],
            "outcome": "correct",
            "answer": rivals["none"],
            "note": "none",
            "pair_role": "none",
            "rivals": rivals,
            "v3": record.get("v3") or {},
        }, sort_keys=True))
    results_path = out / "results.jsonl"
    results_path.write_text("\n".join(results_lines) + "\n", encoding="utf-8")
    rej_path = out / "rejections.jsonl"
    rej_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rejections),
        encoding="utf-8",
    )
    report = {
        "n_hosts": int(n_hosts),
        "n_items": len(records),
        "seed": int(seed),
        "expected_directed_pairs": int(n_hosts) * 2,
        "items": str(items_path),
        "results": str(results_path),
    }
    (out / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def ensure_cross_key_pool(
    out_dir: Path = DEFAULT_OUT,
    *,
    n_hosts: int = DEFAULT_N_HOSTS,
    seed: int = DEFAULT_SEED,
    gen_config: Path = DEFAULT_GEN_CONFIG,
    echo: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Reuse an existing pool when the item count matches; otherwise regenerate."""
    out = Path(out_dir)
    items = out / "items.jsonl.zst"
    results = out / "results.jsonl"
    manifest = out / "manifest.json"
    if items.is_file() and results.is_file() and manifest.is_file():
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if int(meta.get("n_hosts") or 0) == int(n_hosts) and int(meta.get("seed") or -1) == int(seed):
            if echo:
                echo(f"reusing cross-key pool {out} ({meta['n_items']} items)")
            return meta
    if echo:
        echo(f"building cross-key pool at {out}: {n_hosts} hosts, seed {seed}")
    return generate_cross_key_pool(
        gen_config, out_dir=out, n_hosts=n_hosts, seed=seed, echo=echo,
    )
