"""Z2: diff token ids of the three Olmo Think-stage renderings on the same items.

Compare SFT+native, DPO+native, and RLVR+dpo chat templates. CPU only; loads tokenizers,
not weights.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rc.exp.e0_competence import load_records, program_text
from rc.run import prompts
from rc.run.model import load_cfg

STAGE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("sft_native", "olmo3-7b-think-sft", "native"),
    ("dpo_native", "olmo3-7b-think-dpo", "native"),
    ("rlvr_dpo", "olmo3-7b-think", "dpo"),
)


def _load_stage_tokenizer(model_name: str, *, local_files_only: bool = False) -> Any:
    from transformers import AutoTokenizer

    cfg = load_cfg(model_name)
    try:
        return AutoTokenizer.from_pretrained(
            cfg.hf_id, revision=cfg.tokenizer_revision, local_files_only=True,
        )
    except OSError:
        if local_files_only:
            raise
        return AutoTokenizer.from_pretrained(
            cfg.hf_id, revision=cfg.tokenizer_revision, local_files_only=False,
        )


def render_ids(tok, program: str, prompt_template: str, prompt_id: str = prompts.PROMPT_ID_P1B) -> list[int]:
    template = prompts.chat_template_for(prompt_template)
    text = prompts.render(tok, program, prompt_id=prompt_id, chat_template=template)
    return prompts.encode(tok, text)


def compare_item(
    tokenizers: Mapping[str, Any],
    templates: Mapping[str, str],
    program: str,
    prompt_id: str = prompts.PROMPT_ID_P1B,
) -> dict[str, Any]:
    rendered: dict[str, list[int]] = {}
    for label, tok in tokenizers.items():
        rendered[label] = render_ids(tok, program, templates[label], prompt_id=prompt_id)
    keys = list(tokenizers)
    pairwise = {}
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            la, lb = rendered[a], rendered[b]
            n = min(len(la), len(lb))
            first = next((j for j in range(n) if la[j] != lb[j]), None)
            pairwise[f"{a}_vs_{b}"] = {
                "len_a": len(la),
                "len_b": len(lb),
                "equal": la == lb,
                "prefix_match": n if first is None and len(la) == len(lb) else (0 if first is None else first),
                "first_diff": first,
            }
    return {
        "lengths": {k: len(v) for k, v in rendered.items()},
        "pairwise": pairwise,
        "ids": {k: v for k, v in rendered.items()},
    }


def report_think_templates(
    items_path: str | Path,
    *,
    n: int = 20,
    prompt_id: str = prompts.PROMPT_ID_P1B,
    local_files_only: bool = False,
) -> dict[str, Any]:
    records = load_records(items_path)[: int(n)]
    if not records:
        raise ValueError(f"no items in {items_path}")
    tokenizers = {
        label: _load_stage_tokenizer(model, local_files_only=local_files_only)
        for label, model, _template in STAGE_SPECS
    }
    templates = {label: template for label, _model, template in STAGE_SPECS}
    rows = []
    for rec in records:
        compared = compare_item(tokenizers, templates, program_text(rec.item), prompt_id=prompt_id)
        # Drop raw ids from the summary blob kept for the text report; JSON writer keeps them.
        rows.append({"item_id": rec.item_id, "family_id": rec.item.family_id, **compared})
    summary = {
        "n_items": len(rows),
        "stages": [{"label": a, "model": b, "prompt_template": c} for a, b, c in STAGE_SPECS],
        "n_all_equal": sum(1 for r in rows if all(p["equal"] for p in r["pairwise"].values())),
        "n_any_diff": sum(1 for r in rows if any(not p["equal"] for p in r["pairwise"].values())),
    }
    return {"summary": summary, "items": rows}


def format_report(report: Mapping[str, Any]) -> list[str]:
    summary = report["summary"]
    lines = [
        f"Z2 Think-stage template token-id diff: {summary['n_items']} items",
        "stages: " + ", ".join(
            f"{s['label']}={s['model']}/{s['prompt_template']}" for s in summary["stages"]
        ),
        f"all three equal: {summary['n_all_equal']}; any difference: {summary['n_any_diff']}",
        "cost: Rs 0 (CPU tokenizers only)",
    ]
    for row in report["items"][:5]:
        lines.append(f"item {row['item_id']} lengths={row['lengths']}")
        for name, pair in row["pairwise"].items():
            lines.append(
                f"  {name}: equal={pair['equal']} lens={pair['len_a']}/{pair['len_b']} "
                f"first_diff={pair['first_diff']}"
            )
    if len(report["items"]) > 5:
        lines.append(f"... {len(report['items']) - 5} more items in the JSON report")
    return lines


def write_report(report: Mapping[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "think_template_diff.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    (out / "think_template_diff.txt").write_text(
        "\n".join(format_report(report)) + "\n", encoding="utf-8",
    )
