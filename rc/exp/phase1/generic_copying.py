"""Generic non-code copying / KV retrieval control for G1b seven-head knockout.

CPU-safe module import (no torch at top level). Real Qwen path via e2.load_model.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c
from rc.exp.phase1 import g1 as g1_mod

BUDGET_CEILING_RUPEES = 40.0
DEFAULT_N_ITEMS = 120
DEFAULT_N_RANDOM = 10
SEED = 141260
TASKS = ("direct_copy", "kv_retrieval", "distractor_matched")
MODEL_NAME = "qwen3-4b"
QWEN_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
EXPECTED_SEVEN = (
    (23, 5),
    (23, 4),
    (23, 30),
    (21, 11),
    (24, 29),
    (24, 1),
    (24, 31),
)


@dataclass(frozen=True)
class CopyItem:
    item_id: str
    task: str
    prompt: str
    correct: int
    foil: int
    value_span_text: str
    digit_len: int
    value_position: str  # early | mid | late (within prompt body)


def verify_head_identities() -> dict[str, Any]:
    """Confirm frozen heads match G1 artifacts in common.py / g1.default_heads."""
    six = list(c.G1_FETCH_HEADS)
    seven = list(g1_mod.default_heads(include_extra=True))
    if six != list(EXPECTED_SEVEN[:6]):
        raise AssertionError(f"G1_FETCH_HEADS mismatch: {six}")
    if seven != list(EXPECTED_SEVEN):
        raise AssertionError(f"seven-head set mismatch: {seven}")
    if c.G1_EXTRA_HEAD != EXPECTED_SEVEN[6]:
        raise AssertionError(f"G1_EXTRA_HEAD mismatch: {c.G1_EXTRA_HEAD}")
    return {
        "six": six,
        "seven": seven,
        "extra": list(c.G1_EXTRA_HEAD),
        "source": "rc.exp.phase1.common.G1_FETCH_HEADS + G1_EXTRA_HEAD via g1.default_heads",
        "verified": True,
    }


def _item_id(task: str, correct: int, foil: int, salt: int) -> str:
    raw = f"{task}|{correct}|{foil}|{salt}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def build_items(*, n_items: int = DEFAULT_N_ITEMS, seed: int = SEED) -> list[CopyItem]:
    """Deterministic non-code benchmark (no Python programs)."""
    import random

    rng = random.Random(seed)
    per = max(1, n_items // len(TASKS))
    items: list[CopyItem] = []
    positions = ("early", "mid", "late")
    for task in TASKS:
        for i in range(per):
            digit_len = 1 + (i % 3)  # 1–3 digit answers
            lo, hi = 10 ** (digit_len - 1), 10**digit_len - 1
            if digit_len == 1:
                lo = 0
            correct = rng.randint(lo, hi)
            foil = correct
            while foil == correct:
                foil = rng.randint(lo, hi)
            pos_tag = positions[i % 3]
            if task == "direct_copy":
                if pos_tag == "early":
                    prompt = (
                        "Copy the integer after VALUE. Reply with only that integer.\n"
                        f"VALUE: {correct}\n"
                        "Ignore: noise filler line.\n"
                        "Answer:"
                    )
                elif pos_tag == "mid":
                    prompt = (
                        "Copy the integer after VALUE. Reply with only that integer.\n"
                        "Ignore: preamble.\n"
                        f"VALUE: {correct}\n"
                        "Ignore: trailer.\n"
                        "Answer:"
                    )
                else:
                    prompt = (
                        "Copy the integer after VALUE. Reply with only that integer.\n"
                        "Ignore: preamble one.\n"
                        "Ignore: preamble two.\n"
                        f"VALUE: {correct}\n"
                        "Answer:"
                    )
            elif task == "kv_retrieval":
                a = foil
                cval = a
                while cval in (correct, a):
                    cval = rng.randint(lo, hi)
                # Query key k2 whose value is correct
                prompt = (
                    "Look up the value for key k2. Reply with only that integer.\n"
                    f"k1={a}\nk2={correct}\nk3={cval}\n"
                    "Answer:"
                )
            else:
                d1, d2 = foil, rng.randint(lo, hi)
                while d2 in (correct, foil):
                    d2 = rng.randint(lo, hi)
                prompt = (
                    "Return the value stored under TARGET. Reply with only that integer.\n"
                    f"noise_a={d1}\nTARGET={correct}\nnoise_b={d2}\n"
                    "Answer:"
                )
            items.append(
                CopyItem(
                    item_id=_item_id(task, correct, foil, i),
                    task=task,
                    prompt=prompt,
                    correct=correct,
                    foil=foil,
                    value_span_text=str(correct),
                    digit_len=digit_len,
                    value_position=pos_tag if task == "direct_copy" else "mid",
                )
            )
    return items[:n_items]


def estimate_forwards(
    *,
    n_items: int = DEFAULT_N_ITEMS,
    n_random: int = DEFAULT_N_RANDOM,
    with_generation: bool = True,
) -> dict[str, Any]:
    # Explicit control accounting: clean + selected + sham + n_random matched sets
    arms = 1 + 1 + 1 + n_random
    margin_fwd = n_items * arms
    gen_fwd = n_items * 2 if with_generation else 0  # clean + selected only
    total = margin_fwd + gen_fwd
    est = c.cost_from_forwards(
        total,
        model_family_name="qwen",
        setup_hours=0.25,
        notes=[
            f"arms=clean+selected+sham+{n_random}_random",
            f"margin_forwards={margin_fwd}",
            f"generate_forwards={gen_fwd}",
            f"budget_ceiling_rs={BUDGET_CEILING_RUPEES}",
            f"calibrated_sec_per_fwd={c.SEC_PER_FORWARD_QWEN3_4B}",
        ],
    )
    return {
        "forwards": total,
        "margin_forwards": margin_fwd,
        "generate_forwards": gen_fwd,
        "n_arms": arms,
        "estimate": c.estimate_dict(est),
        "within_budget": est.rupees_a100_gst <= BUDGET_CEILING_RUPEES,
        "budget_ceiling_rupees": BUDGET_CEILING_RUPEES,
        "go_nogo": "GO" if est.rupees_a100_gst <= BUDGET_CEILING_RUPEES else "NO-GO",
    }


def _find_span_positions(tok, prompt: str, span: str) -> list[int]:
    """Best-effort token positions covering ``span`` in prompt (last occurrence)."""
    idx = prompt.rfind(span)
    ids = list(tok.encode(prompt, add_special_tokens=False))
    if idx < 0:
        return [max(0, len(ids) - 2)]
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc.get("offset_mapping") or []
    if not offsets:
        return [max(0, len(ids) - 2)]
    start, end = idx, idx + len(span)
    pos = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
    return pos or [max(0, len(ids) - 2)]


def _margin(loaded, ids: Sequence[int], correct: int, foil: int) -> dict[str, float]:
    from rc.exp import exec_status as mech

    return dict(mech.graded_continuations(loaded, list(ids), correct, foil))


def _knock_ctx(loaded, arm_heads, query_pos, key_pos):
    # Import interchange first to avoid e2_flow ↔ e2_interchange circular import.
    import rc.exp.e2_interchange  # noqa: F401
    from rc.exp import e2_conflict as cf

    if arm_heads:
        return cf.heads_knockout(loaded, arm_heads, query_pos, key_pos)
    return nullcontext()


def apply_knockout_mask_delta_check(loaded, heads, query_pos, key_pos, ids) -> dict[str, Any]:
    """Tensor-level check: knockout changes attention mask vs clean forward path."""
    import torch

    import rc.exp.e2_interchange  # noqa: F401
    from rc.exp.e2_conflict import apply_head_knockout_mask

    # Build a synthetic 4D mask and verify head knockout edits it.
    n_heads = int(loaded.n_heads)
    t = len(ids)
    mask = torch.zeros(1, n_heads, t, t)
    q = query_pos[-1] if query_pos else t - 1
    edited = mask.clone()
    for layer, head in heads:
        del layer  # mask-level test is head-index only
        edited = apply_head_knockout_mask(edited, [q], key_pos, int(head), n_heads)
    changed = bool((edited != mask).any().item())
    return {
        "mask_changed": changed,
        "n_heads": len(heads),
        "query": q,
        "n_keys": len(key_pos),
    }


def run_generic_copying_compute(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    loaded,
    items: Sequence[CopyItem] | None = None,
) -> dict[str, Any]:
    import time

    import pandas as pd

    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n_items = int(cfg.get("n_items") or DEFAULT_N_ITEMS)
    n_random = int(cfg.get("n_random_sets") or DEFAULT_N_RANDOM)
    seed = int(cfg.get("seed") or SEED)
    with_gen = bool(cfg.get("with_generation", True))
    if items is None:
        items = build_items(n_items=n_items, seed=seed)
    items = list(items)[:n_items]

    heads = c.scale_heads_to_model(
        g1_mod.default_heads(include_extra=True),
        n_layers=loaded.n_layers,
        n_heads=loaded.n_heads,
    )
    head_audit = verify_head_identities()
    # On tiny models, identity audit still uses full-model indices; scale for intervention.
    rand_sets = c.layer_matched_random_heads(
        heads, n_model_heads=loaded.n_heads, seed=seed, n_sets=n_random
    )
    # Sham: same cardinality on early layers (wrong site → near-null expected)
    sham_heads = [(min(1, loaded.n_layers - 1), (h + 3) % loaded.n_heads) for _, h in heads]

    rows: list[dict[str, Any]] = []
    n_forwards = 0
    tensor_checks: list[dict[str, Any]] = []

    def score_arm(ids, arm_heads, query_pos, key_pos, arm: str, item: CopyItem):
        nonlocal n_forwards
        with _knock_ctx(loaded, arm_heads, query_pos, key_pos):
            m = _margin(loaded, ids, item.correct, item.foil)
        n_forwards += 1
        row: dict[str, Any] = {
            "item_id": item.item_id,
            "task": item.task,
            "arm": arm,
            "correct": item.correct,
            "foil": item.foil,
            "digit_len": item.digit_len,
            "value_position": item.value_position,
            "log_odds": float(m["log_odds_v_vs_baseline"]),
            "p_correct": float(m["p_v"]),
            "n_heads": len(arm_heads) if arm_heads else 0,
        }
        if with_gen and arm in {"clean", "selected"}:
            import torch

            device = next(loaded.model.parameters()).device
            inp = torch.tensor([list(ids)], device=device)
            with _knock_ctx(loaded, arm_heads, query_pos, key_pos):
                with torch.no_grad():
                    out_ids = loaded.model.generate(
                        inp,
                        max_new_tokens=4,
                        do_sample=False,
                        pad_token_id=getattr(loaded.tok, "eos_token_id", None),
                    )
            n_forwards += 1
            gen = loaded.tok.decode(out_ids[0, len(ids) :].tolist())
            digits = "".join(ch for ch in gen if ch.isdigit())
            parsed = int(digits) if digits else None
            row["gen_text"] = gen.strip()[:32]
            row["gen_parsed"] = parsed
            row["exact_correct"] = int(parsed == item.correct) if parsed is not None else 0
        rows.append(row)

    for item in items:
        ids = list(loaded.tok.encode(item.prompt, add_special_tokens=False))
        if not ids:
            ids = list(loaded.tok.encode(item.prompt))
        key_pos = _find_span_positions(loaded.tok, item.prompt, item.value_span_text)
        query_pos = [len(ids) - 1]
        if len(tensor_checks) < 3:
            tensor_checks.append(
                apply_knockout_mask_delta_check(loaded, heads, query_pos, key_pos, ids)
            )

        score_arm(ids, [], query_pos, key_pos, "clean", item)
        score_arm(ids, heads, query_pos, key_pos, "selected", item)
        score_arm(ids, sham_heads, query_pos, key_pos, "sham", item)
        for ri, rset in enumerate(rand_sets):
            score_arm(ids, rset, query_pos, key_pos, f"random_{ri}", item)

    df = pd.DataFrame(rows)
    path = out / "rows.parquet"
    df.to_parquet(path, index=False)

    clean = df[df.arm == "clean"].set_index("item_id")["log_odds"]
    summary_rows = []
    for arm in sorted(set(df.arm) - {"clean"}):
        sub = df[df.arm == arm].set_index("item_id")["log_odds"]
        both = clean.index.intersection(sub.index)
        delta = (clean.loc[both] - sub.loc[both]).astype(float)
        summary_rows.append(
            {
                "arm": arm,
                "n": int(len(both)),
                "mean_degradation": float(delta.mean()) if len(delta) else None,
                "mean_clean": float(clean.loc[both].mean()) if len(both) else None,
                "mean_arm": float(sub.loc[both].mean()) if len(both) else None,
            }
        )

    rand_arms = [a for a in df.arm.unique() if str(a).startswith("random_")]
    selected_vs_random: dict[str, Any] = {}
    if rand_arms:
        rand_mean = df[df.arm.isin(rand_arms)].groupby("item_id")["log_odds"].mean()
        sel = df[df.arm == "selected"].set_index("item_id")["log_odds"]
        both = clean.index.intersection(rand_mean.index).intersection(sel.index)
        sel_deg = clean.loc[both] - sel.loc[both]
        rand_deg = clean.loc[both] - rand_mean.loc[both]
        excess = sel_deg - rand_deg
        selected_vs_random = {
            "n": int(len(both)),
            "mean_selected_degradation": float(sel_deg.mean()),
            "mean_random_degradation": float(rand_deg.mean()),
            "mean_excess_selected_minus_random": float(excess.mean()),
        }

    # Exact-match where generated
    gen_summary = {}
    if with_gen and "exact_correct" in df.columns:
        for arm in ("clean", "selected"):
            sub = df[df.arm == arm]
            if len(sub) and "exact_correct" in sub.columns:
                gen_summary[arm] = {
                    "n": int(len(sub)),
                    "exact_accuracy": float(sub["exact_correct"].mean()),
                }

    summary = {
        "n_items": len(items),
        "n_rows": len(df),
        "n_forwards_observed": n_forwards,
        "heads": head_audit,
        "n_random_sets": n_random,
        "arm_summaries": summary_rows,
        "selected_vs_random": selected_vs_random,
        "generation": gen_summary,
        "tensor_checks": tensor_checks,
        "primary_contrast": "selected_knockout_degradation - matched_random_degradation",
        "model": MODEL_NAME,
        "revision": QWEN_REVISION,
        "budget_ceiling_rupees": BUDGET_CEILING_RUPEES,
        "note": "Null generic result does not imply execution specificity.",
    }
    c.write_json(out / "summary.json", summary)
    items_path = out / "items.json"
    items_path.write_text(
        json.dumps([asdict(x) for x in items], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "n_rows": len(df),
        "gpu_seconds": time.time() - t0,
        "n_forwards": n_forwards,
        "rows_path": str(path),
        "summary": summary,
    }


def dry_run_plan(
    *,
    n_items: int = DEFAULT_N_ITEMS,
    n_random: int = DEFAULT_N_RANDOM,
    with_generation: bool = True,
) -> dict[str, Any]:
    return {
        "heads": verify_head_identities(),
        "n_items": n_items,
        "n_random_sets": n_random,
        "tasks": list(TASKS),
        "controls": ["clean", "selected", "sham", f"{n_random}_layer_matched_random"],
        "cost": estimate_forwards(n_items=n_items, n_random=n_random, with_generation=with_generation),
        "model": MODEL_NAME,
        "revision": QWEN_REVISION,
    }


def run_generic_copying(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    device: str | None = None,
    loaded=None,
    items: Sequence[CopyItem] | None = None,
) -> dict[str, Any]:
    out = Path(out)
    if resume and c.skip_if_done(out):
        return {"skipped": True, "out": str(out)}
    n_items = int(cfg.get("n_items") or DEFAULT_N_ITEMS)
    n_random = int(cfg.get("n_random_sets") or DEFAULT_N_RANDOM)
    with_gen = bool(cfg.get("with_generation", True))
    plan = dry_run_plan(n_items=n_items, n_random=n_random, with_generation=with_gen)
    if dry_run_only:
        return plan
    if not plan["cost"]["within_budget"]:
        raise RuntimeError(
            f"generic copying estimate {plan['cost']['estimate']['rupees_a100_gst']} "
            f"exceeds ceiling {BUDGET_CEILING_RUPEES}"
        )
    out.mkdir(parents=True, exist_ok=True)
    device_s = device or str(cfg.get("device") or "cpu")
    run_cfg = {
        **dict(cfg),
        "stage": "generic_copying",
        "device": device_s,
        "model": MODEL_NAME,
        "revision": QWEN_REVISION,
        "heads": plan["heads"],
        "cost": plan["cost"],
        "local_files_only": bool(cfg.get("local_files_only", True)),
    }
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    if loaded is None:
        from rc.exp import e2_interchange as e2

        loaded = e2.load_model(
            {
                **dict(cfg),
                "model": cfg.get("model") or MODEL_NAME,
                "device": device_s,
                "local_files_only": bool(cfg.get("local_files_only", True)),
            }
        )
    result = run_generic_copying_compute(cfg, out, loaded=loaded, items=items)
    c.finish_step(
        out,
        manifest,
        experiment="generic_copying",
        gpu_seconds=float(result.get("gpu_seconds") or 0.0),
        forwards=int(result.get("n_forwards") or 0),
        forwards_basis="observed_margin_and_generate",
        model_family_name="qwen",
        model=MODEL_NAME,
    )
    return {"out": str(out), "plan": plan, "result": result}
