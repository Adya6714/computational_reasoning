"""Test-side E5 fixtures: triad records from the real R1 generator, and tiny LoRA checkpoints in E4's layout.

Predictions here are a test-side stand-in for rc.gen.rivals (not built yet), using the worked example's
rules: value = the donor's printed output, instruction = op(recipient start + donor inc),
binding = op(recipient start + recipient inc), none = the recipient's printed output.

Regenerate the CLI smoke fixture with ``uv run python tests/e5_common.py``.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from gen_common import apply_operator, run_inprocess

from rc.gen.factors import load_config, sample_cell
from rc.gen.render import render_program
from rc.gen.schema import FactorCell, Item, Triad, family_id_of, item_id_of
from rc.gen.templates import get_template

ROOT = Path(__file__).resolve().parents[1]
SMOKE_TRIADS = ROOT / "configs" / "campaigns" / "e5_smoke_triads.jsonl"
TEMPLATE = "R1.alias_chain_fn"
DONORS = ("D1", "D2", "D3")


def predictions(recipient: FactorCell, donors: dict[str, FactorCell]) -> dict[str, list[int]]:
    rec_out = run_inprocess(render_program(recipient).text)[0]
    op = recipient.operator
    return {
        "value": [run_inprocess(render_program(donors[d]).text)[0] for d in DONORS],
        "instruction": [apply_operator(op, recipient.start + donors[d].inc) for d in DONORS],
        "binding": [apply_operator(op, recipient.start + recipient.inc)] * 3,
        "none": [rec_out] * 3,
    }


def _make_item(cell: FactorCell, split: str, family_id: str) -> Item:
    prog = render_program(cell)
    iid = item_id_of(prog.text, cell)
    return Item(item_id=iid, split=split, family_id=family_id, cell=cell, program=prog,
                generator_commit="test")


def triad_record(recipient: FactorCell, donors: dict[str, FactorCell], triad_id: str) -> dict:
    """Build a Step 2 Triad-shaped dict (``Triad.model_dump()`` format)."""
    fid = family_id_of(recipient)
    split = "dev"

    rec_item = _make_item(recipient, split, fid)
    donor_items = {d: _make_item(donors[d], split, fid) for d in DONORS}

    preds = predictions(recipient, donors)
    op = recipient.operator
    # Build rivals in canonical format: {op: {rival: {donor: int}}}
    rivals = {
        op: {
            rival: {d: vals[i] for i, d in enumerate(DONORS)}
            for rival, vals in preds.items()
        }
    }

    t = Triad(
        triad_id=triad_id,
        split=split,
        family_id=fid,
        operator=op,
        recipient=rec_item,
        donors=donor_items,
        rivals=rivals,
        valid_operators=[op],
        token_aligned=False,
        tokenizer_revision="test",
        positions={},
        generator_commit="test",
    )
    return json.loads(t.model_dump_json())


def smoke_triads(n: int = 4, seed: int = 0, operators=("v*3", "v+100")) -> list[dict]:
    """``n`` triads on held-out operators (alternating), R1.alias_chain_fn, dev name pool."""
    cfg = load_config()
    rng = random.Random(seed)
    tpl = get_template(TEMPLATE)
    out = []
    for i in range(n):
        rec = sample_cell("R1", rng, cfg, "dev", index=i, template_id=TEMPLATE, recipient=True,
                          operator=operators[i % len(operators)])
        out.append(triad_record(rec, tpl.donor_cells(rec, rng), f"smoke-{i:03d}"))
    return out


def write_jsonl(path: Path, records) -> None:
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records), encoding="utf-8")


def tiny_lora_run(e4_out: Path, base_loaded, plant=None, steps=(0, 2), seed: int = 0, rank: int = 2,
                  run: str = "BIND-FULL-s0", scale: float = 0.5) -> Path:
    """Write a FULL-arm LoRA run in rc e4 train's layout: runs/<run>/checkpoints/step_N plus checkpoints.json.

    Step 0 keeps lora_B at zero (as E4 saves it). Later steps get lora_B ~ N(0, scale^2); ``plant(name, rows)``
    returns a boolean row mask (or None to zero the module) to restrict the delta to chosen modules/rows.
    ``base_loaded.model`` is consumed (wrapped in place by PEFT).
    """
    import torch
    from peft import get_peft_model

    from rc.exp.e4_train import detect_arch, lora_config, plan_arms, save_checkpoint

    arch = detect_arch(base_loaded.model)
    plan = plan_arms(base_loaded.model, arms=["FULL"], rank=rank, alpha=2 * rank)["FULL"]
    pm = get_peft_model(base_loaded.model, lora_config(plan, arch.layers_path))
    run_dir = e4_out / "runs" / run
    records = []
    for step in steps:
        g = torch.Generator().manual_seed(seed + step)
        with torch.no_grad():
            for name, mod in pm.named_modules():
                if not hasattr(mod, "lora_B") or "default" not in mod.lora_B:
                    continue
                w = mod.lora_B["default"].weight
                if step == 0:
                    w.zero_()
                    continue
                w.copy_(torch.randn(w.shape, generator=g) * scale)
                if plant is not None:
                    keep = plant(name, w.shape[0])
                    w.mul_(0.0 if keep is None else keep.to(w.dtype).unsqueeze(1))
        rec = save_checkpoint(pm, run_dir / "checkpoints" / f"step_{step:05d}", plan)
        rec.update(step=step, fractions=[step / max(steps)])
        records.append(rec)
    (run_dir / "checkpoints.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    return run_dir


if __name__ == "__main__":
    write_jsonl(SMOKE_TRIADS, smoke_triads())
    print(f"wrote {SMOKE_TRIADS}", file=sys.stderr)
