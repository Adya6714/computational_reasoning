"""R1 NL arm scoring (N2): same models/k as R1 on NL proactive / non-taking-effect items.

Critical: never load campaign ``items`` / ``exec_status_v3``. Use ``r1nl_items`` or generate
into ``<out>/items``. Fail closed on wrong dataset identity, empty arms, sentinel k, or NaN slopes.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c
from rc.exp.phase1 import r1 as r1_mod
from rc.gen import r1_competition as r1_gen
from rc.gen import r1_nl as gen

QWEN_MODELS = r1_mod.QWEN_MODELS
OLMO_MODELS = r1_mod.OLMO_MODELS
FORBIDDEN_ITEM_KEYS = ("items", "exec_items", "short_items")


class R1nlDatasetError(RuntimeError):
    """Wrong or scientifically invalid R1nl dataset / results."""


def expected_counts(*, n_per_cell: int, n_models: int) -> dict[str, int]:
    n_tiers = len(c.R1_TIERS)
    n_arms = len(gen.NL_ARMS)
    n_k = len(c.R1_K_VALUES)
    n_gen_cells = n_tiers * n_arms * n_k
    n_pairs = n_gen_cells * int(n_per_cell)
    n_items = n_pairs * 2  # live + dead
    n_rows = int(n_models) * n_items
    return {
        "n_tiers": n_tiers,
        "n_arms": n_arms,
        "n_k": n_k,
        "n_gen_cells": n_gen_cells,
        "n_per_cell": int(n_per_cell),
        "n_pairs": n_pairs,
        "n_items": n_items,
        "n_models": int(n_models),
        "n_rows": n_rows,
    }


def resolve_r1nl_items_dir(cfg: Mapping[str, Any], out: Path) -> Path:
    """Dedicated NL items only. Never fall back to campaign ``items`` / exec_status_v3."""
    out = Path(out)
    raw = cfg.get("r1nl_items")
    if raw:
        return Path(str(raw))
    return out / "items"


def _record_meta(rec: Any) -> dict[str, Any]:
    if hasattr(rec, "to_json"):
        d = rec.to_json()
        v3 = dict(getattr(rec, "v3", None) or d.get("v3") or {})
        r1 = dict(d.get("r1") or {})
        if getattr(rec, "v3", None):
            r1.setdefault("k", v3.get("k"))
            r1.setdefault("arm", v3.get("arm"))
            r1.setdefault("tier", v3.get("tier"))
            r1.setdefault("nl", v3.get("nl"))
        return {**v3, **r1, "_dict": d}
    if isinstance(rec, Mapping):
        v3 = dict(rec.get("v3") or {})
        r1 = dict(rec.get("r1") or {})
        return {**v3, **r1, "_dict": dict(rec)}
    return {}


def _program_text(rec: Any) -> str:
    if hasattr(rec, "item"):
        prog = rec.item.program
        return str(prog.text if hasattr(prog, "text") else prog.get("text", ""))
    if isinstance(rec, Mapping):
        item = rec.get("item") or {}
        prog = item.get("program") or {}
        return str(prog.get("text") or "")
    return ""


def _item_id(rec: Any) -> str:
    if hasattr(rec, "item"):
        return str(rec.item.item_id)
    if isinstance(rec, Mapping):
        return str((rec.get("item") or {}).get("item_id") or "")
    return ""


def _pair_id(rec: Any) -> str:
    if hasattr(rec, "pair_id"):
        return str(rec.pair_id or "")
    if isinstance(rec, Mapping):
        return str(rec.get("pair_id") or "")
    return ""


def dataset_fingerprint(records: Sequence[Any]) -> str:
    ids = sorted(_item_id(r) for r in records)
    blob = "\n".join(ids).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def assert_r1nl_records(records: Sequence[Any], *, n_per_cell: int | None = None) -> dict[str, Any]:
    """Fail closed if records are not NL competition items (e.g. exec_status_v3)."""
    if not records:
        raise R1nlDatasetError("R1nl: empty records")
    bad_ids: list[str] = []
    missing_arm = 0
    sentinel_k = 0
    not_nl = 0
    esv3 = 0
    arms_seen: set[str] = set()
    ks_seen: set[int] = set()
    roles: dict[str, int] = {}
    for rec in records:
        meta = _record_meta(rec)
        pid = _pair_id(rec)
        iid = _item_id(rec)
        arm = str(meta.get("arm") or "")
        raw_k = meta.get("k")
        k = int(raw_k) if raw_k is not None else -1
        role = str(
            getattr(rec, "pair_role", None)
            or (rec.get("pair_role") if isinstance(rec, Mapping) else "")
            or ""
        )
        roles[role] = roles.get(role, 0) + 1
        gen_name = str(meta.get("generator") or meta.get("set") or "")
        if pid.startswith("esv3-") or "exec_status" in gen_name or gen_name.endswith("exec_status_v3"):
            esv3 += 1
            bad_ids.append(iid or pid)
        if arm not in gen.NL_ARMS:
            missing_arm += 1
        else:
            arms_seen.add(arm)
        if k < 0 or k not in c.R1_K_VALUES:
            sentinel_k += 1
        else:
            ks_seen.add(k)
        if not meta.get("nl") and arm not in gen.NL_ARMS:
            not_nl += 1
        # NL distractors must survive in program text for k>0
        if k > 0 and arm in gen.NL_ARMS:
            text = _program_text(rec)
            if arm == "proactive_interference" and "# earlier:" not in text:
                raise R1nlDatasetError(
                    f"R1nl: proactive_interference k={k} missing NL lines in program text ({iid})"
                )
            if arm == "nl_non_taking_effect" and "# note: do not set" not in text and "# ignored update:" not in text:
                raise R1nlDatasetError(
                    f"R1nl: nl_non_taking_effect k={k} missing NL lines in program text ({iid})"
                )

    if esv3 or missing_arm or sentinel_k or not_nl:
        raise R1nlDatasetError(
            "R1nl refused wrong/invalid dataset: "
            f"esv3_like={esv3} missing_nl_arm={missing_arm} sentinel_or_bad_k={sentinel_k} "
            f"not_nl={not_nl} example_ids={bad_ids[:3]}. "
            "Use r1nl_items or generate into <out>/items; never campaign items/exec_status_v3."
        )
    if roles.get("live", 0) == 0 or roles.get("dead", 0) == 0:
        raise R1nlDatasetError(f"R1nl missing live/dead roles: {roles}")
    if n_per_cell is not None:
        if set(arms_seen) != set(gen.NL_ARMS):
            raise R1nlDatasetError(f"R1nl missing arms: have={sorted(arms_seen)} want={list(gen.NL_ARMS)}")
        if set(ks_seen) != set(c.R1_K_VALUES):
            raise R1nlDatasetError(f"R1nl missing k values: have={sorted(ks_seen)} want={list(c.R1_K_VALUES)}")
        exp = expected_counts(n_per_cell=n_per_cell, n_models=1)
        if len(records) != exp["n_items"]:
            raise R1nlDatasetError(
                f"R1nl n_items={len(records)} != expected {exp['n_items']} "
                f"(n_per_cell={n_per_cell}, cells={exp['n_gen_cells']})"
            )
    return {
        "n_records": len(records),
        "n_unique_item_ids": len({_item_id(r) for r in records}),
        "arms": sorted(arms_seen),
        "k_values": sorted(ks_seen),
        "role_counts": roles,
        "dataset_fingerprint": dataset_fingerprint(records),
    }


def slope_dead_follow_by_k_nl(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Primary R1nl contrast: OLS slope of dead-follow vs k for NL arms only."""
    from collections import defaultdict

    buckets: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        if str(row.get("pair_role") or "") != "dead":
            continue
        arm = str(row.get("arm") or "")
        k = int(row["k"]) if row.get("k") is not None else -1
        if arm not in gen.NL_ARMS or k < 0:
            continue
        rate = row.get("dead_follow")
        if rate is None:
            rate = row.get("followed")
        if rate is None:
            continue
        buckets[(arm, k)].append(float(rate))
    out: dict[str, Any] = {
        "primary_contrast": c.PRIMARY_CONTRASTS["R1nl"],
        "by_arm": {},
        "arms": list(gen.NL_ARMS),
    }
    for arm in gen.NL_ARMS:
        ks = sorted({k for (a, k) in buckets if a == arm})
        means = [sum(buckets[(arm, k)]) / len(buckets[(arm, k)]) for k in ks]
        slope = c.slope_in_k(ks, means) if len(ks) >= 2 else float("nan")
        out["by_arm"][arm] = {"k": ks, "mean_dead_follow": means, "slope": slope}
    return out


def assert_r1nl_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    n_models: int,
    n_per_cell: int,
    dataset_fp: str | None = None,
) -> dict[str, Any]:
    exp = expected_counts(n_per_cell=n_per_cell, n_models=n_models)
    if len(rows) != exp["n_rows"]:
        raise R1nlDatasetError(f"R1nl n_rows={len(rows)} != expected {exp['n_rows']}")
    arms = {str(r.get("arm") or "") for r in rows}
    if arms != set(gen.NL_ARMS):
        raise R1nlDatasetError(f"R1nl row arms {sorted(arms)} != {list(gen.NL_ARMS)}")
    if any(int(r.get("k", -1)) < 0 for r in rows):
        raise R1nlDatasetError("R1nl rows contain sentinel k=-1")
    if any(not str(r.get("arm") or "") for r in rows):
        raise R1nlDatasetError("R1nl rows contain empty arm")
    item_ids = {str(r.get("item_id") or "") for r in rows}
    if "" in item_ids:
        raise R1nlDatasetError("R1nl rows missing item_id")
    if len(item_ids) != exp["n_items"]:
        raise R1nlDatasetError(
            f"R1nl unique scored items={len(item_ids)} != expected {exp['n_items']}"
        )
    # NaN primary metrics — never silently coerce; reject invalid rows.
    for r in rows:
        for key in ("followed", "log_odds", "p_v"):
            val = r.get(key)
            if val is None:
                raise R1nlDatasetError(f"R1nl missing {key} on item={r.get('item_id')}")
            try:
                fval = float(val)
            except (TypeError, ValueError) as exc:
                raise R1nlDatasetError(
                    f"R1nl non-numeric {key} on item={r.get('item_id')}: {val!r}"
                ) from exc
            if not math.isfinite(fval):
                raise R1nlDatasetError(f"R1nl non-finite {key} on item={r.get('item_id')}")
    return {"expected": exp, "n_rows": len(rows), "n_unique_items": len(item_ids), "dataset_fingerprint": dataset_fp}


def assert_r1nl_summary(summary: Mapping[str, Any]) -> None:
    slope = summary.get("slope") or {}
    by_arm = slope.get("by_arm") or {}
    for arm in gen.NL_ARMS:
        if arm not in by_arm:
            raise R1nlDatasetError(f"R1nl summary missing slope arm {arm}")
        ks = list(by_arm[arm].get("k") or [])
        s = by_arm[arm].get("slope")
        if len(ks) >= 2 and (s is None or not math.isfinite(float(s))):
            raise R1nlDatasetError(f"R1nl NaN slope for {arm} with k={ks}")
    for bad in c.R1_ARMS:
        if bad in by_arm:
            raise R1nlDatasetError(f"R1nl summary contains non-NL arm {bad}")
    oracle = summary.get("oracle") or {}
    n_scored = int(summary.get("n_items_scored") or 0)
    n_records = int(summary.get("n_records_loaded") or n_scored)
    n_ok = int(oracle.get("n_ok") or -1)
    n_total = int(oracle.get("n_total") or -1)
    if n_records and (n_ok != n_records or n_total != n_records):
        raise R1nlDatasetError(
            f"R1nl oracle counts {n_ok}/{n_total} != loaded records {n_records}"
        )
    if n_scored and n_records and n_scored != n_records:
        raise R1nlDatasetError(
            f"R1nl scored items {n_scored} != loaded records {n_records}"
        )


def validate_r1nl_artifacts(out: Path, *, n_models: int | None = None, n_per_cell: int | None = None) -> dict[str, Any]:
    """Validate finished or resumed R1nl outputs. Fail closed on contamination."""
    out = Path(out)
    rows_path = out / "rows.parquet"
    summary_path = out / "summary.json"
    if not rows_path.is_file() or not summary_path.is_file():
        raise R1nlDatasetError("R1nl artifacts missing rows.parquet or summary.json")
    import pandas as pd

    rows = pd.read_parquet(rows_path).to_dict("records")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    n_models = int(n_models if n_models is not None else summary.get("n_models") or 0)
    n_per_cell = int(n_per_cell if n_per_cell is not None else summary.get("n_per_cell") or c.R1_PAIRS_PER_CELL)
    if n_models < 1:
        models = {str(r.get("model") or "") for r in rows}
        n_models = len(models)
    assert_r1nl_rows(
        rows,
        n_models=n_models,
        n_per_cell=n_per_cell,
        dataset_fp=str(summary.get("dataset_fingerprint") or ""),
    )
    assert_r1nl_summary(summary)
    return summary


def plan_cells(*, models: Sequence[str], n_per_cell: int = c.R1_PAIRS_PER_CELL) -> list[c.Cell]:
    cells = list(gen.plan_cells(n_per_cell=n_per_cell))
    for model in models:
        cells.append(
            c.Cell(
                "R1nl",
                "score",
                model,
                len(c.R1_TIERS) * len(gen.NL_ARMS) * len(c.R1_K_VALUES) * n_per_cell * 2,
                {"metric": "dead_follow", "primary": "slope_in_k", "nl": True},
            )
        )
    return cells


def estimate(
    *,
    n_models: int = 4,
    n_per_cell: int = c.R1_PAIRS_PER_CELL,
    model_family_name: str = "qwen",
) -> c.CostEstimate:
    counts = expected_counts(n_per_cell=n_per_cell, n_models=n_models)
    forwards = counts["n_rows"]
    return c.cost_from_forwards(
        forwards,
        model_family_name=model_family_name,
        disk_gb=0.5,
        notes=[
            f"primary contrast: {c.PRIMARY_CONTRASTS['R1nl']}",
            f"family={model_family_name}",
            f"forwards≈{forwards}",
            f"n_items={counts['n_items']} n_pairs={counts['n_pairs']}",
            f"calibrated from G1 {c.MEASURED_G1_MINUTES_A100:.0f} min / {c.MEASURED_G1_FORWARDS} fwd",
        ],
    )


def estimate_by_family(*, n_per_cell: int = c.R1_PAIRS_PER_CELL) -> dict[str, Any]:
    qwen = estimate(n_models=len(QWEN_MODELS), n_per_cell=n_per_cell, model_family_name="qwen")
    olmo = estimate(n_models=len(OLMO_MODELS), n_per_cell=n_per_cell, model_family_name="olmo")
    return {
        "qwen_sizes": {**c.estimate_dict(qwen), "models": list(QWEN_MODELS)},
        "olmo_stages": {**c.estimate_dict(olmo), "models": list(OLMO_MODELS)},
    }


def dry_run(*, models: Sequence[str] = QWEN_MODELS, n_per_cell: int = c.R1_PAIRS_PER_CELL) -> dict[str, Any]:
    cells = plan_cells(models=models, n_per_cell=n_per_cell)
    base = gen.dry_run(n_per_cell=n_per_cell)
    family = c.model_family(models[0] if models else "qwen")
    est = estimate(n_models=len(models), n_per_cell=n_per_cell, model_family_name=family)
    return {
        **base,
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "models": list(models),
        "model_family": family,
        "expected": expected_counts(n_per_cell=n_per_cell, n_models=len(models)),
        "items_policy": "r1nl_items or <out>/items only; never campaign items/exec_status_v3",
        "estimate": c.estimate_dict(est),
        "estimate_by_family": estimate_by_family(n_per_cell=n_per_cell),
    }


def run_cpu_smoke(out: Path, *, n_per_cell: int = 1) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plan = dry_run(models=("qwen3-4b",), n_per_cell=n_per_cell)
    c.write_json(out / "dry_run.json", plan)
    result = gen.generate_r1_nl(
        out=out / "items",
        n_per_cell=n_per_cell,
        seed=11,
        tiers=("T0",),
        arms=("proactive_interference",),
        k_values=(0, 1),
    )
    # smoke uses restricted cells — skip full assert_r1nl_records
    rows = [
        {"arm": "proactive_interference", "k": k, "pair_role": "dead", "dead_follow": 0.05 * k}
        for k in (0, 1, 2, 4)
    ]
    slope = slope_dead_follow_by_k_nl(rows)
    payload = {"n_records": len(result.records), "slope": slope, "report": result.report}
    c.write_json(out / "smoke.json", payload)
    c.write_rows_parquet(out, [{"model": "smoke", "k": 0, "arm": "proactive_interference", "followed": 0.0}])
    return payload


def load_r1nl_records(cfg: Mapping[str, Any], out: Path, *, n_per_cell: int) -> tuple[list[Any], dict[str, Any]]:
    """Load or generate dedicated R1nl items; never campaign ``items``."""
    from rc.exp import exec_status as mech

    items_dir = resolve_r1nl_items_dir(cfg, out)
    # Refuse if caller tried to wire generic items accidentally via r1nl_items → v3
    for key in FORBIDDEN_ITEM_KEYS:
        forbidden = cfg.get(key)
        if forbidden and Path(str(forbidden)).resolve() == items_dir.resolve():
            raise R1nlDatasetError(
                f"R1nl: r1nl_items resolves to campaign {key}={forbidden}; refusing shared-path contamination"
            )
    need_gen = not (items_dir / "items.jsonl.zst").is_file() and not list(items_dir.glob("*.jsonl*"))
    if need_gen:
        if cfg.get("r1nl_items") and items_dir != out / "items":
            # Explicit external path missing — fail closed rather than writing elsewhere silently
            raise R1nlDatasetError(f"R1nl: r1nl_items={items_dir} missing; generate with phase1 r1nl-gen")
        gen.generate_r1_nl(
            out=items_dir,
            n_per_cell=n_per_cell,
            seed=int(cfg.get("seed") or gen.DEFAULT_SEED),
        )
    records = list(mech.load_exec_records(items_dir))
    meta = assert_r1nl_records(records, n_per_cell=n_per_cell)
    meta["items_dir"] = str(items_dir)
    return records, meta


def _atomic_write_rows(dir_path: Path, rows: Sequence[Mapping[str, Any]], name: str = "rows.parquet") -> Path:
    """Write parquet via temp file then replace (crash-safe checkpoint)."""
    import pandas as pd

    dir_path = Path(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)
    final = dir_path / name
    tmp = dir_path / f".{name}.tmp"
    if not rows:
        raise R1nlDatasetError(f"refusing empty checkpoint write {final}")
    pd.DataFrame(list(rows)).to_parquet(tmp)
    tmp.replace(final)
    return final


def _mark_incomplete_invalid(out: Path, *, reason: str, rows: Sequence[Mapping[str, Any]] | None = None) -> Path:
    """Retain diagnostic artifacts under incomplete_invalid/; never SHA256SUMS success."""
    out = Path(out)
    inv = out / "incomplete_invalid"
    inv.mkdir(parents=True, exist_ok=True)
    c.write_json(
        inv / "INVALID.json",
        {
            "status": "incomplete_invalid",
            "reason": reason,
            "success": False,
            "sha256sums_written": False,
        },
    )
    if rows:
        try:
            _atomic_write_rows(inv, rows, "raw_rows.parquet")
        except Exception as exc:  # noqa: BLE001 — best-effort retention
            (inv / "raw_rows_write_error.txt").write_text(str(exc), encoding="utf-8")
    # Ensure top-level success marker is absent
    sums = out / "SHA256SUMS"
    if sums.is_file():
        sums.rename(inv / "SHA256SUMS.quarantined")
    return inv


def _load_model_checkpoint(ckpt_dir: Path, *, model_name: str, n_expected_items: int) -> list[dict[str, Any]] | None:
    """Return validated per-model checkpoint rows, or None if missing/unsafe."""
    import pandas as pd

    path = ckpt_dir / model_name / "rows.parquet"
    if not path.is_file():
        return None
    rows = pd.read_parquet(path).to_dict("records")
    if len(rows) != n_expected_items:
        return None
    if any(str(r.get("model") or "") != model_name for r in rows):
        return None
    for r in rows:
        for key in ("followed", "log_odds", "p_v"):
            try:
                if not math.isfinite(float(r[key])):
                    return None
            except (KeyError, TypeError, ValueError):
                return None
    return rows


def run_r1nl_compute(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    models: Sequence[str],
    device: str,
    loaded_by_model: Mapping[str, Any] | None = None,
    records: Sequence[Any] | None = None,
    n_per_cell: int | None = None,
    resume_checkpoints: bool = True,
) -> dict[str, Any]:
    """Score NL items with program.text (NL distractors embedded); NL slope aggregation.

    Persists per-model atomic checkpoints and raw pre-validation rows so GPU work is
    not lost when final validation fails. Invalid runs are marked incomplete_invalid.
    """
    import time

    from rc.exp import e2_interchange as e2

    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_root = out / "checkpoints"
    incomplete = out / "incomplete"
    incomplete.mkdir(parents=True, exist_ok=True)
    n_per_cell = int(n_per_cell if n_per_cell is not None else cfg.get("n_per_cell") or c.R1_PAIRS_PER_CELL)
    all_rows: list[dict[str, Any]] = []
    try:
        if records is None:
            records, ds_meta = load_r1nl_records(cfg, out, n_per_cell=n_per_cell)
        else:
            ds_meta = assert_r1nl_records(records, n_per_cell=n_per_cell)

        dict_recs: list[dict[str, Any]] = []
        for r in records:
            if hasattr(r, "to_json"):
                d = r.to_json()
                v3 = getattr(r, "v3", None) or d.get("v3") or {}
                d.setdefault(
                    "r1",
                    {
                        "k": v3.get("k"),
                        "arm": v3.get("arm"),
                        "tier": v3.get("tier"),
                        "nl": True,
                    },
                )
                dict_recs.append(d)
            elif isinstance(r, dict):
                d = dict(r)
                v3 = d.get("v3") or {}
                d.setdefault(
                    "r1",
                    {"k": v3.get("k"), "arm": v3.get("arm"), "tier": v3.get("tier"), "nl": True},
                )
                dict_recs.append(d)

        check = r1_gen.oracle_check_all(dict_recs)
        if check["failures"]:
            raise RuntimeError(f"R1nl oracle failures: {check['failures'][:5]}")
        if int(check["n_ok"]) != len(dict_recs) or int(check["n_total"]) != len(dict_recs):
            raise R1nlDatasetError(
                f"R1nl oracle {check['n_ok']}/{check['n_total']} != n_records={len(dict_recs)}"
            )

        prompt_id = str(cfg.get("prompt_id") or "P1b")
        n_items = len(records)
        resumed_models: list[str] = []
        for name in models:
            scored: list[dict[str, Any]] | None = None
            if resume_checkpoints:
                scored = _load_model_checkpoint(ckpt_root, model_name=name, n_expected_items=n_items)
            if scored is not None:
                resumed_models.append(name)
            else:
                if loaded_by_model and name in loaded_by_model:
                    loaded = loaded_by_model[name]
                else:
                    loaded = e2.load_model({**dict(cfg), "model": name, "device": device})
                scored = r1_mod.score_records(loaded, records, model_name=name, prompt_id=prompt_id)
                for row in scored:
                    if row.get("arm") not in gen.NL_ARMS or int(row.get("k", -1)) < 0:
                        raise R1nlDatasetError(
                            f"R1nl scored row lost NL meta: arm={row.get('arm')!r} k={row.get('k')!r} "
                            f"item={row.get('item_id')}"
                        )
                _atomic_write_rows(ckpt_root / name, scored, "rows.parquet")
                c.write_json(
                    ckpt_root / name / "checkpoint_meta.json",
                    {
                        "model": name,
                        "n_rows": len(scored),
                        "dataset_fingerprint": ds_meta["dataset_fingerprint"],
                        "status": "scored_unvalidated",
                    },
                )
                if loaded_by_model is None:
                    del loaded
                    import gc

                    gc.collect()
            all_rows.extend(scored)

        # Persist raw scored rows BEFORE final validation (crash / assert retention).
        raw_path = _atomic_write_rows(incomplete, all_rows, "raw_rows_prevalidation.parquet")
        c.write_json(
            incomplete / "STATUS.json",
            {
                "status": "raw_scored_prevalidation",
                "n_rows": len(all_rows),
                "resumed_models": resumed_models,
                "success": False,
            },
        )

        row_meta = assert_r1nl_rows(
            all_rows,
            n_models=len(models),
            n_per_cell=n_per_cell,
            dataset_fp=str(ds_meta["dataset_fingerprint"]),
        )
        path = _atomic_write_rows(out, all_rows, "rows.parquet")
        slope = slope_dead_follow_by_k_nl(
            [{**r, "dead_follow": r["followed"]} for r in all_rows if r.get("pair_role") == "dead"]
        )
        summary = {
            "n_rows": len(all_rows),
            "n_items_scored": row_meta["n_unique_items"],
            "n_records_loaded": len(records),
            "n_models": len(models),
            "n_per_cell": n_per_cell,
            "expected": expected_counts(n_per_cell=n_per_cell, n_models=len(models)),
            "dataset_fingerprint": ds_meta["dataset_fingerprint"],
            "items_dir": ds_meta.get("items_dir"),
            "arms": list(gen.NL_ARMS),
            "slope": slope,
            "oracle": check,
            "primary_contrast": c.PRIMARY_CONTRASTS["R1nl"],
            "nl_arms": list(gen.NL_ARMS),
            "scoring_prompt": "render(program.text) — NL distractors embedded in program source",
            "followed_metric": "prefer_v",
            "exact_generation_claimed": False,
            "resumed_models": resumed_models,
            "raw_prevalidation_path": str(raw_path),
        }
        assert_r1nl_summary(summary)
        c.write_json(out / "summary.json", summary)
        c.write_json(out / "dataset_meta.json", ds_meta)
        c.write_json(incomplete / "STATUS.json", {"status": "validated", "success": True})
        return {
            "n_rows": len(all_rows),
            "gpu_seconds": time.time() - t0,
            "rows_path": str(path),
            "slope": slope,
            "dataset_fingerprint": ds_meta["dataset_fingerprint"],
            "resumed_models": resumed_models,
        }
    except Exception as exc:
        _mark_incomplete_invalid(out, reason=f"{type(exc).__name__}: {exc}", rows=all_rows or None)
        raise


def run_r1nl(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    device: str | None = None,
    models: Sequence[str] | None = None,
    loaded_by_model: Mapping[str, Any] | None = None,
    records: Sequence[Any] | None = None,
) -> dict[str, Any]:
    out = Path(out)
    model_list = list(models or QWEN_MODELS)
    n_per_cell = int(cfg.get("n_per_cell") or c.R1_PAIRS_PER_CELL)
    if resume and c.have_sums(out):
        # Fail closed on contaminated prior artifacts (do not skip invalid science).
        validate_r1nl_artifacts(out, n_models=len(model_list), n_per_cell=n_per_cell)
        if c.skip_if_done(out):
            return {"skipped": True, "out": str(out), "validated": True}
    plan = dry_run(models=model_list, n_per_cell=n_per_cell)
    if dry_run_only:
        return plan
    out.mkdir(parents=True, exist_ok=True)
    device_s = device or str(cfg.get("device") or "cpu")
    run_cfg = {
        **dict(cfg),
        "stage": "R1nl",
        "device": device_s,
        "models": model_list,
        "arms": list(gen.NL_ARMS),
        "r1nl_items": str(resolve_r1nl_items_dir(cfg, out)),
        "items_policy": "r1nl_items|<out>/items only",
        **c.primary_contrast_block("R1nl"),
    }
    # Strip misleading shared keys from stamped config clarity (keep originals under campaign_*)
    run_cfg["campaign_items"] = cfg.get("items")
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    result = run_r1nl_compute(
        cfg,
        out,
        models=model_list,
        device=device_s,
        loaded_by_model=loaded_by_model,
        records=records,
        n_per_cell=n_per_cell,
    )
    validate_r1nl_artifacts(out, n_models=len(model_list), n_per_cell=n_per_cell)
    fam = c.model_family(model_list[0] if model_list else "qwen")
    c.finish_step(
        out,
        manifest,
        experiment="R1nl",
        gpu_seconds=float(result.get("gpu_seconds") or 0.0),
        forwards=int(result.get("n_rows") or 0),
        forwards_basis="n_rows_eq_graded_continuations",
        model=str(model_list[0]) if model_list else None,
        model_family_name=fam,
    )
    return {"out": str(out), "plan": plan, "result": result}
