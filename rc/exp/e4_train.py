"""Experiment E4: cue-binding training arms with LoRA adapters (runbook S9.9 to S9.13).

Data arms differ only in one cue line inserted between an item's context and its question:

- BIND names the entity the observation concerns.
- SHUF draws a cue entity uniformly at random from the item's 3 candidate keys with a fixed seed,
  independent of the true entity (expect ~33% correct cues).
- NEUTRAL names no entity and is padded so the rendered prompt has the same token length as BIND.

Module arms choose where LoRA adapters go: FULL (q, k, v, o, gate, up, down at the configured rank)
or the restricted QK, OV and MLP arms, whose ranks are chosen so their trainable parameter counts
match FULL within a tolerance. On GPT-NeoX, q, k and v share one fused projection, so QK and OV
adapt it with the rows of the unused parts masked out of ``lora_B``.

Training saves adapter checkpoints at fixed fractions of the run with sha256 of every file, then
runs a gate check per arm (parse rate and clean accuracy against the base model). A determinism
check repeats one short run and compares losses and adapter hashes.

Item format (one dict per item)::

    id: str              unique id
    context: str         code and observation lines
    question: str        final line(s) asking for the action
    answer: str          target continuation, e.g. " A"
    options: list[str]   parseable answers, e.g. ["A", "B"]
    entity: str          entity the observation concerns
    entities: list[str]  candidate entities in the item
    match_key: str       optional; SHUF permutes cue entities among items sharing it
                         (default: the sorted entity set)

Must not import torch, transformers or peft at module top level.
"""
from __future__ import annotations

import gc
import json
import math
import random
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Annotated, Any, Callable

import typer
import yaml

from rc.common.config import config_hash
from rc.common.hashing import sha256_file
from rc.common.manifest import MANIFEST_NAME, finish_manifest, write_manifest
from rc.common.resume import e4_latest_checkpoint, e4_run_complete, write_e4_metrics

DATA_ARMS = ("BIND", "SHUF", "NEUTRAL")
MODULE_ARMS = ("FULL", "QK", "OV", "MLP")
ARM_PARTS = {
    "FULL": ("q", "k", "v", "o", "gate", "up", "down"),
    "QK": ("q", "k"),
    "OV": ("v", "o"),
    "MLP": ("gate", "up", "down"),
}
ITEM_KEYS = ("id", "context", "question", "answer", "options", "entity", "entities")

CUE_TEMPLATE = "[CUE: observation concerns {entity}]"
NEUTRAL_OPEN = "[CUE: none"
NEUTRAL_CLOSE = "]"
NEUTRAL_FILLERS = (" .", " -", " _")
MAX_NEUTRAL_PAD = 64
LAYER_PATHS = ("gpt_neox.layers", "model.layers")

_LLAMA_LIKE = {
    "q": "self_attn.q_proj",
    "k": "self_attn.k_proj",
    "v": "self_attn.v_proj",
    "o": "self_attn.o_proj",
    "gate": "mlp.gate_proj",
    "up": "mlp.up_proj",
    "down": "mlp.down_proj",
}
FAMILY_MODULES: dict[str, dict[str, str]] = {
    "gpt_neox": {
        "q": "attention.query_key_value",
        "k": "attention.query_key_value",
        "v": "attention.query_key_value",
        "o": "attention.dense",
        "up": "mlp.dense_h_to_4h",
        "down": "mlp.dense_4h_to_h",
    },
    "llama": _LLAMA_LIKE,
    "qwen2": _LLAMA_LIKE,
    "qwen3": _LLAMA_LIKE,
    "olmo2": _LLAMA_LIKE,
    "olmo3": _LLAMA_LIKE,
}
# Fused projections: module suffix -> the parts its output rows hold, in per-head order.
FUSED_MODULES: dict[str, dict[str, tuple[str, ...]]] = {
    "gpt_neox": {"attention.query_key_value": ("q", "k", "v")},
}

DEFAULTS: dict[str, Any] = {
    "model": "pythia-70m-deduped",
    "local_files_only": False,
    "prompt_id": "P1",
    "seeds": [0],
    "data_arms": list(DATA_ARMS),
    "module_arms": list(MODULE_ARMS),
    "lora": {"rank": 16, "alpha": 32, "dropout": 0.0, "alpha_rule": "ratio", "match_tolerance": 0.05},
    "train": {
        "lr": 1e-4,
        "epochs": 3,
        "batch_size": 16,
        "max_steps": None,
        "weight_decay": 0.01,
        "warmup_fraction": 0.03,
        "grad_clip": 1.0,
    },
    "checkpoint_fractions": [0.0, 0.10, 0.25, 0.50, 1.0],
    "gate": {"min_parse_rate": 0.98, "max_clean_acc_delta_points": 2.0, "max_new_tokens": 4},
    "determinism": {"steps": 50, "data_arm": "BIND", "module_arm": "FULL"},
}


# ---------------------------------------------------------------- config and items


def resolve_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return ``cfg`` with defaults filled in (nested sections merged one level deep)."""
    out: dict[str, Any] = {}
    for key, default in DEFAULTS.items():
        value = cfg.get(key, default)
        if isinstance(default, dict):
            value = {**default, **(value or {})}
        out[key] = value
    for key, value in cfg.items():
        out.setdefault(key, value)
    return out


def load_items(spec: Any, base_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load items from an inline list, or from a .jsonl / .yaml path (relative to ``base_dir``)."""
    if isinstance(spec, list):
        items = spec
    elif isinstance(spec, str):
        path = Path(spec)
        if not path.is_absolute() and base_dir is not None:
            path = base_dir / path
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".jsonl":
            items = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            items = yaml.safe_load(text)
    else:
        raise ValueError("items must be a list of item dicts or a path to a .jsonl/.yaml file")
    validate_items(items)
    return [dict(it) for it in items]


def validate_items(items: list[dict[str, Any]]) -> None:
    """Raise ValueError if any item is missing a key or is internally inconsistent."""
    seen = set()
    for it in items:
        missing = [k for k in ITEM_KEYS if k not in it]
        if missing:
            raise ValueError(f"item {it.get('id')!r} is missing {missing}")
        if it["id"] in seen:
            raise ValueError(f"duplicate item id {it['id']!r}")
        seen.add(it["id"])
        if len(it["entities"]) < 3 or len(set(it["entities"])) != len(it["entities"]):
            raise ValueError(f"item {it['id']!r}: entities must hold at least 3 distinct keys, got {it['entities']!r}")
        if it["entity"] not in it["entities"]:
            raise ValueError(f"item {it['id']!r}: entity {it['entity']!r} not in entities")
        if it["answer"].strip() not in it["options"]:
            raise ValueError(f"item {it['id']!r}: answer {it['answer']!r} not in options")


def match_key(item: dict[str, Any]) -> str:
    """Key of the matched case an item belongs to; SHUF permutes cue entities within it."""
    return str(item.get("match_key") or "|".join(sorted(item["entities"])))


# ---------------------------------------------------------------- data arms


def render_prompt(context: str, question: str, cue: str | None = None) -> str:
    """Join context, optional cue line and question with newlines (legacy smoke / non-P1 path)."""
    lines = [context.rstrip("\n")]
    if cue is not None:
        lines.append(cue)
    lines.append(question)
    return "\n".join(lines)


_QUESTION = "What does this program print? Reply with the integer only."


def _user_text_with_cue(program: str, cue: str | None = None) -> str:
    """P1 user message with an optional cue line before the question (prompts.py is G0-v2-frozen)."""
    from rc.run import prompts

    msg = prompts.user_text(program)
    if cue is None:
        return msg
    if not msg.endswith(_QUESTION):
        raise ValueError("P1 user text does not end with the expected question line")
    return msg[: -len(_QUESTION)] + cue + "\n" + _QUESTION


def render_via_prompts(tok, program: str, *, cue: str | None = None, prompt_id: str = "P1b") -> str:
    """Render through ``prompts.render`` (clean) or the same path with ``cue`` inside the user message.

    ``rc.run.prompts`` is frozen under G0-v2, so the cue path rebuilds the chat-template wrap and
    reuses ``prompts.p1b_prefill`` / ``KNOWN_PROMPTS``. Training target is the answer after ``Answer: ``.
    """
    from rc.run import prompts

    if cue is None:
        return prompts.render(tok, program, prompt_id=prompt_id)
    if prompt_id not in prompts.KNOWN_PROMPTS:
        raise ValueError(f"unknown prompt_id {prompt_id!r}; known: {prompts.KNOWN_PROMPTS}")
    msg = _user_text_with_cue(program, cue)
    if getattr(tok, "chat_template", None):
        try:
            text = tok.apply_chat_template(
                [{"role": "user", "content": msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text = tok.apply_chat_template(
                [{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True
            )
    else:
        text = msg + "\n"
    if prompt_id == prompts.PROMPT_ID_P1B:
        text = text + prompts.p1b_prefill(text)
    return text


def uses_chat_prompt(prompt_id: str | None) -> bool:
    """True for the G0-v2 P1b chat-template path. Legacy smoke keeps default ``P1`` as a raw join."""
    from rc.run import prompts

    return prompt_id == prompts.PROMPT_ID_P1B


def render_clean(item: dict[str, Any], tok=None, prompt_id: str = "P1") -> str:
    """Cue-free prompt (clean accuracy / parse rate). Uses ``prompts.render`` when ``prompt_id`` is P1b."""
    if uses_chat_prompt(prompt_id):
        if tok is None:
            raise ValueError("P1b clean render needs a tokenizer")
        return render_via_prompts(tok, item["context"], prompt_id=prompt_id)
    return render_prompt(item["context"], item["question"])


def _encode(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False).input_ids


def neutral_cue(
    tok, context: str, question: str, target_len: int, *, prompt_id: str = "P1",
) -> str:
    """Return a cue line with no entity whose rendered prompt has exactly ``target_len`` tokens."""
    for filler in NEUTRAL_FILLERS:
        for k in range(MAX_NEUTRAL_PAD + 1):
            cue = NEUTRAL_OPEN + filler * k + NEUTRAL_CLOSE
            if uses_chat_prompt(prompt_id):
                text = render_via_prompts(tok, context, cue=cue, prompt_id=prompt_id)
            else:
                text = render_prompt(context, question, cue)
            n = len(_encode(tok, text))
            if n == target_len:
                return cue
            if n > target_len:
                break
    raise ValueError(f"cannot pad a NEUTRAL cue to {target_len} tokens")


def _shuffled_entities(items: list[dict[str, Any]], seed: int) -> list[str]:
    """Draw a SHUF cue key uniformly at random from each item's candidate keys (no derangement)."""
    rng = random.Random(seed)
    return [rng.choice(list(it["entities"])) for it in items]


def build_arm(
    items: list[dict[str, Any]],
    arm: str,
    tokenizer=None,
    seed: int = 0,
    prompt_id: str = "P1",
) -> list[dict[str, Any]]:
    """Return copies of ``items`` with the arm's cue line inserted.

    Each returned row adds ``arm``, ``cue`` (the inserted line), ``cue_entity`` (None for NEUTRAL),
    ``cue_correct`` and ``prompt``. Under P1/P1b the cue sits inside the user message and the
    training target is the answer after ``Answer: ``. NEUTRAL pads to BIND token length. SHUF draws
    each item's cue key uniformly from its candidate keys with ``seed``.
    """
    arm = arm.upper()
    if arm not in DATA_ARMS:
        raise ValueError(f"unknown data arm {arm!r}; expected one of {DATA_ARMS}")
    if arm == "NEUTRAL" and tokenizer is None:
        raise ValueError("NEUTRAL needs a tokenizer to pad the cue to the BIND token length")
    if uses_chat_prompt(prompt_id) and tokenizer is None:
        raise ValueError(f"{prompt_id} render needs a tokenizer")
    validate_items(items)
    cue_entities: list[str | None]
    if arm == "BIND":
        cue_entities = [it["entity"] for it in items]
    elif arm == "SHUF":
        cue_entities = list(_shuffled_entities(items, seed))
    else:
        cue_entities = [None] * len(items)

    rows = []
    for it, ent in zip(items, cue_entities):
        if ent is None:
            bind_cue = CUE_TEMPLATE.format(entity=it["entity"])
            if uses_chat_prompt(prompt_id):
                bind = render_via_prompts(tokenizer, it["context"], cue=bind_cue, prompt_id=prompt_id)
            else:
                bind = render_prompt(it["context"], it["question"], bind_cue)
            cue = neutral_cue(
                tokenizer, it["context"], it["question"], len(_encode(tokenizer, bind)),
                prompt_id=prompt_id,
            )
        else:
            cue = CUE_TEMPLATE.format(entity=ent)
        if uses_chat_prompt(prompt_id):
            prompt = render_via_prompts(tokenizer, it["context"], cue=cue, prompt_id=prompt_id)
        else:
            prompt = render_prompt(it["context"], it["question"], cue)
        row = dict(it)
        row.update(
            arm=arm,
            cue=cue,
            cue_entity=ent,
            cue_correct=ent == it["entity"] if ent is not None else None,
            prompt=prompt,
            prompt_id=prompt_id,
        )
        rows.append(row)
    return rows


# ---------------------------------------------------------------- module arms


@dataclass
class ArmPlan:
    """Where one module arm puts its adapters, at what rank, and how many parameters it trains."""

    arm: str
    rank: int
    alpha: float
    targets: list[str]
    kept_parts: dict[str, list[str]]
    missing_parts: list[str]
    params_per_rank: int
    trainable: int
    ratio_to_full: float = 1.0
    masked_rows: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Arch:
    """Architecture facts the module arms need, read from the model itself."""

    family: str
    layers_path: str
    n_layers: int
    n_heads: int


def detect_arch(model) -> Arch:
    """Family from ``model.config.model_type``; decoder layers found at a known path."""
    mc = model.config
    for path in LAYER_PATHS:
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        return Arch(mc.model_type, path, mc.num_hidden_layers, mc.num_attention_heads)
    raise ValueError(f"no decoder layers at {LAYER_PATHS} on {type(model).__name__}")


def _layer(model, layers_path: str, i: int):
    obj = model
    for part in layers_path.split("."):
        obj = getattr(obj, part)
    return obj[i]


def _submodule(layer, suffix: str):
    obj = layer
    for part in suffix.split("."):
        obj = getattr(obj, part)
    return obj


def _arm_targets(family: str, arm: str) -> tuple[list[str], dict[str, list[str]], list[str]]:
    if family not in FAMILY_MODULES:
        raise ValueError(f"no LoRA module map for model family {family!r}")
    modules = FAMILY_MODULES[family]
    targets: list[str] = []
    kept: dict[str, list[str]] = {}
    missing = []
    for part in ARM_PARTS[arm]:
        if part not in modules:
            missing.append(part)
            continue
        suffix = modules[part]
        if suffix not in targets:
            targets.append(suffix)
        kept.setdefault(suffix, []).append(part)
    if not targets:
        raise ValueError(f"arm {arm} has no adaptable modules in family {family!r}")
    fused = FUSED_MODULES.get(family, {})
    kept = {s: p for s, p in kept.items() if s in fused and len(p) < len(fused[s])}
    return targets, kept, missing


def _params_per_rank(model, layers_path: str, n_layers: int, family: str, targets, kept) -> int:
    fused = FUSED_MODULES.get(family, {})
    total = 0
    for i in range(n_layers):
        layer = _layer(model, layers_path, i)
        for suffix in targets:
            mod = _submodule(layer, suffix)
            out = mod.out_features
            if suffix in kept:
                out = out * len(kept[suffix]) // len(fused[suffix])
            total += mod.in_features + out
    return total


def plan_arms(model, arms=MODULE_ARMS, rank: int = 16, alpha: float = 32, alpha_rule: str = "ratio",
              tolerance: float = 0.05) -> dict[str, ArmPlan]:
    """Plan every module arm. FULL uses ``rank``; each restricted arm gets the rank whose trainable
    parameter count is closest to FULL's, and ValueError is raised if that is off by more than
    ``tolerance``. With ``alpha_rule="ratio"`` each arm keeps FULL's alpha/rank scaling; with
    ``"fixed"`` every arm uses ``alpha``."""
    if alpha_rule not in ("ratio", "fixed"):
        raise ValueError(f"alpha_rule must be 'ratio' or 'fixed', not {alpha_rule!r}")
    arch = detect_arch(model)
    family, layers_path, n_layers = arch.family, arch.layers_path, arch.n_layers
    plans: dict[str, ArmPlan] = {}
    t, k, m = _arm_targets(family, "FULL")
    full_per_rank = _params_per_rank(model, layers_path, n_layers, family, t, k)
    target = rank * full_per_rank
    for arm in ["FULL"] + [a for a in arms if a != "FULL"]:
        if arm not in MODULE_ARMS:
            raise ValueError(f"unknown module arm {arm!r}; expected one of {MODULE_ARMS}")
        targets, kept, missing = _arm_targets(family, arm)
        per_rank = _params_per_rank(model, layers_path, n_layers, family, targets, kept)
        if arm == "FULL":
            r = rank
        else:
            guess = max(1, round(target / per_rank))
            r = min((c for c in (guess - 1, guess, guess + 1) if c >= 1), key=lambda c: abs(c * per_rank - target))
        count = r * per_rank
        ratio = count / target
        if abs(ratio - 1) > tolerance:
            raise ValueError(f"arm {arm}: best rank {r} gives {count} params, {ratio:.3f} of FULL {target}")
        a = alpha * r / rank if alpha_rule == "ratio" else alpha
        plans[arm] = ArmPlan(arm, r, a, targets, kept, missing, per_rank, count, ratio)
    return {a: plans[a] for a in arms}


def format_plan(plans: dict[str, ArmPlan]) -> str:
    """Table of rank, alpha and trainable parameter count per module arm."""
    lines = [f"{'arm':<6}{'rank':>6}{'alpha':>8}{'trainable':>12}{'vs FULL':>9}  modules"]
    for p in plans.values():
        mods = ", ".join(s + (f"[{'+'.join(p.kept_parts[s])} rows]" if s in p.kept_parts else "") for s in p.targets)
        lines.append(f"{p.arm:<6}{p.rank:>6}{p.alpha:>8g}{p.trainable:>12,}{p.ratio_to_full:>9.4f}  {mods}")
        if p.missing_parts:
            lines.append(f"{'':<6}not in this architecture: {', '.join(p.missing_parts)}")
    return "\n".join(lines)


def lora_config(plan: ArmPlan, layers_path: str, dropout: float = 0.0):
    """peft LoraConfig targeting exactly the plan's modules in every layer."""
    from peft import LoraConfig

    alts = "|".join(re.escape(s) for s in plan.targets)
    regex = rf"{re.escape(layers_path)}\.\d+\.(?:{alts})"
    return LoraConfig(r=plan.rank, lora_alpha=plan.alpha, target_modules=regex,  # type: ignore[arg-type]
                      lora_dropout=dropout, bias="none", task_type="CAUSAL_LM")


def fused_row_mask(family: str, suffix: str, out_features: int, n_heads: int, kept: list[str]):
    """Boolean tensor over a fused projection's output rows, True for rows of the kept parts."""
    import torch

    parts = FUSED_MODULES[family][suffix]
    if family == "gpt_neox":
        head = out_features // (n_heads * len(parts))
        row_part = (torch.arange(out_features) % (len(parts) * head)) // head
        keep = torch.tensor([parts.index(p) for p in kept])
        return torch.isin(row_part, keep)
    raise ValueError(f"no fused row layout for family {family!r}")


def apply_row_masks(peft_model, plan: ArmPlan, family: str, n_heads: int) -> int:
    """Zero and freeze (by gradient mask) the ``lora_B`` rows of unused parts in fused projections.

    Returns the number of masked parameters, which are excluded from the trainable count.
    """
    import torch

    masked = 0
    plan.masked_rows = {}
    for name, mod in peft_model.named_modules():
        suffix = next((s for s in plan.kept_parts if name.endswith("." + s)), None)
        if suffix is None or not hasattr(mod, "lora_B"):
            continue
        for adapter in mod.lora_B:
            w = mod.lora_B[adapter].weight
            rows = fused_row_mask(family, suffix, w.shape[0], n_heads, plan.kept_parts[suffix])
            gmask = rows.to(device=w.device, dtype=w.dtype).unsqueeze(1)
            with torch.no_grad():
                w.mul_(gmask)
            w.register_hook(lambda g, m=gmask: g * m)
            n_off = int((~rows).sum())
            masked += n_off * w.shape[1]
            plan.masked_rows[suffix] = n_off
    return masked


def count_trainable(peft_model, masked: int = 0) -> int:
    """Trainable parameter elements, minus masked ``lora_B`` rows."""
    return sum(p.numel() for p in peft_model.parameters() if p.requires_grad) - masked


# ---------------------------------------------------------------- training


def checkpoint_steps(total: int, fractions) -> dict[int, list[float]]:
    """Map step -> fractions it serves, with step = round-half-up(fraction * total)."""
    out: dict[int, list[float]] = {}
    for f in fractions:
        if not 0.0 <= float(f) <= 1.0:
            raise ValueError(f"checkpoint fraction {f} outside [0, 1]")
        out.setdefault(int(math.floor(float(f) * total + 0.5)), []).append(float(f))
    return dict(sorted(out.items()))


def dense_fractions(every: float = 0.02) -> list[float]:
    """Fractions ``0, every, 2*every, ..., 1`` inclusive (Direction 12 every-2% schedule)."""
    step = float(every)
    if not 0.0 < step <= 1.0:
        raise ValueError(f"checkpoint every={every} must be in (0, 1]")
    n = int(round(1.0 / step))
    if abs(n * step - 1.0) > 1e-9:
        raise ValueError(f"checkpoint every={every} must divide 1.0 evenly")
    return [round(i * step, 10) for i in range(n + 1)]


def fractions_for_run(cfg: dict[str, Any], data_arm: str, module_arm: str, seed: int) -> list[float]:
    """Default ``checkpoint_fractions``, or the dense schedule when this run matches ``checkpoint_dense``."""
    base = [float(f) for f in cfg["checkpoint_fractions"]]
    dense = cfg.get("checkpoint_dense")
    if not isinstance(dense, dict) or not dense:
        return base
    if dense.get("seed") is None:
        return base
    if (
        str(dense.get("data_arm", "")).upper() == str(data_arm).upper()
        and str(dense.get("module_arm", "")).upper() == str(module_arm).upper()
        and int(dense["seed"]) == int(seed)
    ):
        return dense_fractions(float(dense.get("every", 0.02)))
    return base


def total_steps(n_items: int, batch_size: int, epochs: int, max_steps: int | None = None) -> int:
    """Optimizer steps: ``max_steps`` if set, else ceil(n / batch) * epochs."""
    return int(max_steps) if max_steps else math.ceil(n_items / batch_size) * int(epochs)


def _collate(batch, pad_id: int):
    import torch

    width = max(len(p) + len(a) for p, a in batch)
    ids, mask, labels = [], [], []
    for p, a in batch:
        seq = p + a
        pad = width - len(seq)
        ids.append(seq + [pad_id] * pad)
        mask.append([1] * len(seq) + [0] * pad)
        labels.append([-100] * len(p) + a + [-100] * pad)
    return torch.tensor(ids), torch.tensor(mask), torch.tensor(labels)


def model_device(model):
    """Device of the model's parameters (``next(model.parameters()).device``)."""
    return next(model.parameters()).device


def batch_on_model_device(ids, mask, labels, model):
    """Move collated ids, mask and labels onto the model's device before a forward pass."""
    device = model_device(model)
    return ids.to(device), mask.to(device), labels.to(device)


def save_checkpoint(peft_model, path: Path, plan: ArmPlan | None = None) -> dict[str, Any]:
    """Save the adapter (plus ``e4_arm.json`` with the arm plan, which records any fused-row mask)
    and return the sha256 of every file written."""
    path.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(path), save_embedding_layers=False)
    if plan is not None:
        (path / "e4_arm.json").write_text(json.dumps(asdict(plan), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    files = {p.name: sha256_file(p) for p in sorted(path.iterdir()) if p.is_file() and p.name != "trainer_state.pt"}
    return {"path": str(path), "files": files, "adapter_sha256": files.get("adapter_model.safetensors")}


def save_trainer_state(
    path: Path,
    *,
    step: int,
    losses: list[float],
    opt,
    sched,
    generator,
) -> None:
    """Persist optimizer, scheduler, step, losses and data-order RNG for resume."""
    import torch

    torch.save(
        {
            "step": int(step),
            "losses": list(losses),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "generator": generator.get_state(),
        },
        path / "trainer_state.pt",
    )


def load_trainer_state(path: Path) -> dict[str, Any] | None:
    """Load ``trainer_state.pt`` if present."""
    import torch

    p = path / "trainer_state.pt"
    if not p.is_file():
        return None
    return torch.load(p, map_location="cpu", weights_only=False)


def _lr_factor(step: int, total: int, warmup_steps: int) -> float:
    """Linear warmup over ``warmup_steps`` followed by cosine decay to 0."""
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def train_run(loaded, rows: list[dict[str, Any]], plan: ArmPlan, train_cfg: dict[str, Any], fractions,
              out_dir: Path, seed: int, dropout: float = 0.0, echo: Callable[[str], None] = print,
              resume: bool = True):
    """Train one LoRA run on ``rows`` (loss on answer tokens only) and save checkpoints.

    When ``resume`` is true and ``out_dir`` has a partial run, load the latest adapter + optimizer /
    scheduler / RNG and continue. Returns ``(peft_model, record)``. ``loaded`` is consumed: its model
    gets the adapters.
    """
    import torch
    import torch.nn.functional as F
    from peft import PeftModel, get_peft_model

    from rc.common.seeds import set_all

    set_all(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arch = detect_arch(loaded.model)
    tok = loaded.tok
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    examples = [(_encode(tok, r["prompt"]), _encode(tok, r["answer"])) for r in rows]
    n, bs = len(examples), int(train_cfg["batch_size"])
    total = total_steps(n, bs, train_cfg["epochs"], train_cfg.get("max_steps"))
    ckpts = checkpoint_steps(total, fractions)
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    warmup_fraction = float(train_cfg.get("warmup_fraction", 0.03))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    warmup_steps = math.ceil(warmup_fraction * total) if warmup_fraction > 0 else 0

    start_step = 0
    losses: list[float] = []
    saved: list[dict[str, Any]] = []
    resume_rec = e4_latest_checkpoint(out_dir) if resume else None
    resume_state = None
    if resume_rec is not None:
        ckpt_dir = Path(resume_rec.get("path") or "")
        if not ckpt_dir.is_dir():
            ckpt_dir = out_dir / "checkpoints" / f"step_{int(resume_rec['step']):05d}"
        resume_state = load_trainer_state(ckpt_dir) if ckpt_dir.is_dir() else None
        if resume_state is not None and int(resume_state["step"]) < total:
            echo(f"  resume from step {resume_state['step']} ({ckpt_dir})")
            model = PeftModel.from_pretrained(loaded.model, str(ckpt_dir), is_trainable=True)
            start_step = int(resume_state["step"])
            losses = list(resume_state.get("losses") or [])
            prev = json.loads((out_dir / "checkpoints.json").read_text(encoding="utf-8"))
            saved = [c for c in prev if int(c.get("step", -1)) <= start_step]
        else:
            resume_state = None

    if resume_state is None:
        model = get_peft_model(loaded.model, lora_config(plan, arch.layers_path, dropout))
    masked = apply_row_masks(model, plan, arch.family, arch.n_heads)
    trainable = count_trainable(model, masked)
    if trainable != plan.trainable:
        raise RuntimeError(f"arm {plan.arm}: model trains {trainable} params, plan says {plan.trainable}")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(train_cfg["lr"]), weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _lr_factor(s, total, warmup_steps))
    gen = torch.Generator().manual_seed(seed)
    if resume_state is not None:
        opt.load_state_dict(resume_state["optimizer"])
        sched.load_state_dict(resume_state["scheduler"])
        gen.set_state(resume_state["generator"])

    def _save(step: int) -> None:
        dest = out_dir / "checkpoints" / f"step_{step:05d}"
        rec = save_checkpoint(model, dest, plan)
        save_trainer_state(dest, step=step, losses=losses, opt=opt, sched=sched, generator=gen)
        rec.update(step=step, fractions=ckpts[step], path=str(dest))
        # Drop an older same-step record if resuming past it.
        nonlocal saved
        saved = [c for c in saved if int(c.get("step", -1)) != step]
        saved.append(rec)
        saved.sort(key=lambda c: int(c["step"]))
        (out_dir / "checkpoints.json").write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
        echo(f"  checkpoint step {step:>5} ({', '.join(f'{f:.0%}' for f in ckpts[step])}) "
             f"sha256 {rec['adapter_sha256']}")

    if start_step == 0 and 0 in ckpts and not any(int(c.get("step", -1)) == 0 for c in saved):
        _save(0)
    step = start_step
    model.train()
    while step < total:
        order = torch.randperm(n, generator=gen).tolist()
        for start in range(0, n, bs):
            if step >= total:
                break
            ids, mask, labels = _collate([examples[i] for i in order[start:start + bs]], pad_id)
            ids, mask, labels = batch_on_model_device(ids, mask, labels, model)
            logits = model(input_ids=ids, attention_mask=mask).logits.float()
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1),
                                   ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
            sched.step()
            step += 1
            losses.append(float(loss.item()))
            if step in ckpts:
                _save(step)
    model.eval()
    record = {
        "arm": plan.arm,
        "rank": plan.rank,
        "alpha": plan.alpha,
        "trainable_params": trainable,
        "masked_params": masked,
        "steps": total,
        "optimizer": "AdamW",
        "weight_decay": weight_decay,
        "warmup_fraction": warmup_fraction,
        "warmup_steps": warmup_steps,
        "grad_clip": grad_clip,
        "lr_schedule": "linear_warmup_cosine",
        "losses": losses,
        "checkpoints": saved,
        "resumed_from_step": start_step if start_step > 0 else None,
    }
    (out_dir / "checkpoints.json").write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    # Drop optimizer, scheduler, dataloaders and cached batch tensors. The PEFT model stays
    # alive for the caller's gate evaluation and is released by the campaign afterwards.
    try:
        opt.zero_grad(set_to_none=True)
    except Exception:
        pass
    state = getattr(opt, "state", None)
    if state is not None:
        state.clear()
    holders: list[Any] = [opt, sched, gen, params, examples, resume_state]
    holders.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return model, record


# ---------------------------------------------------------------- gate check


def parse_answer(text: str, options) -> str | None:
    """First alphanumeric token of ``text`` if it is exactly one of ``options``, else None."""
    m = re.match(r"\s*([A-Za-z0-9]+)", text)
    if m is None:
        return None
    return m.group(1) if m.group(1) in options else None


def first_integer(text: str) -> str | None:
    """First token of ``text`` when that token is an integer, else None (format parse)."""
    m = re.match(r"\s*(-?\d+)(?![A-Za-z0-9])", text or "")
    return None if m is None else m.group(1)


def evaluate_clean(model, tok, items: list[dict[str, Any]], max_new_tokens: int = 4,
                   device: str = "cpu", prompt_id: str = "P1") -> dict[str, Any]:
    """Greedy-generate on cue-free prompts; return parse rate, accuracy and per-item outputs.

    ``parse_rate`` is the share of replies whose first token is an integer. ``accuracy`` is the
    share whose first integer equals the answer. ``in_options_rate`` is the share whose first
    integer is one of the item options; the gate does not use it.
    """
    import torch

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    target = model_device(model)
    outputs = []
    for it in items:
        ids = torch.tensor([_encode(tok, render_clean(it, tok=tok, prompt_id=prompt_id))], device=target)
        with torch.no_grad():
            gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                 do_sample=False, pad_token_id=pad_id)
        text = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
        parsed = first_integer(text)
        options = {str(o) for o in it["options"]}
        outputs.append({
            "id": it["id"],
            "text": text,
            "parsed": parsed,
            "correct": parsed is not None and parsed == str(it["answer"]).strip(),
            "in_options": parsed is not None and parsed in options,
        })
    n = len(outputs)
    return {
        "n": n,
        "parse_rate": sum(o["parsed"] is not None for o in outputs) / n,
        "accuracy": sum(o["correct"] for o in outputs) / n,
        "in_options_rate": sum(o["in_options"] for o in outputs) / n,
        "outputs": outputs,
    }


def gate_check(arm_eval: dict[str, Any], base_eval: dict[str, Any], min_parse_rate: float = 0.98,
               max_clean_acc_delta_points: float = 2.0) -> dict[str, Any]:
    """Pass if parse rate >= ``min_parse_rate`` and clean accuracy does not drop by more than
    ``max_clean_acc_delta_points`` below the base model (one-sided: gains pass)."""
    delta = (arm_eval["accuracy"] - base_eval["accuracy"]) * 100
    parse_ok = arm_eval["parse_rate"] >= min_parse_rate - 1e-12
    acc_ok = delta >= -max_clean_acc_delta_points - 1e-9
    return {
        "parse_rate": arm_eval["parse_rate"],
        "clean_accuracy": arm_eval["accuracy"],
        "base_clean_accuracy": base_eval["accuracy"],
        "delta_points": delta,
        "parse_ok": parse_ok,
        "accuracy_ok": acc_ok,
        "passed": parse_ok and acc_ok,
    }


# ---------------------------------------------------------------- campaign and determinism


def _load_base(cfg: dict[str, Any]):
    from rc.run import model as rc_model

    local = bool(cfg["local_files_only"])
    if hasattr(rc_model, "load_model"):
        return rc_model.load_model(cfg["model"], threads=1, local_files_only=local)
    return getattr(rc_model, "load")(cfg["model"], local_files_only=local)


def _items(cfg: dict[str, Any], key: str, base_dir: Path | None) -> list[dict[str, Any]]:
    spec = cfg.get(key)
    if spec is None:
        raise ValueError(f"config has no {key!r}")
    return load_items(spec, base_dir)


def plan_for(loaded, cfg: dict[str, Any], arms=None) -> dict[str, ArmPlan]:
    """Module-arm plans for the loaded base model under the config's LoRA settings."""
    lc = cfg["lora"]
    return plan_arms(loaded.model, arms=arms or cfg["module_arms"], rank=int(lc["rank"]), alpha=float(lc["alpha"]),
                     alpha_rule=lc["alpha_rule"], tolerance=float(lc["match_tolerance"]))


def cue_stats(rows: list[dict[str, Any]], tok) -> dict[str, Any]:
    """Prompt token counts and realised cue correctness for one data arm."""
    lens = [len(_encode(tok, r["prompt"])) for r in rows]
    correct = [r["cue_correct"] for r in rows if r["cue_correct"] is not None]
    n_correct = sum(bool(c) for c in correct) if correct else None
    n_total = len(correct) if correct else 0
    return {
        "prompt_tokens_total": sum(lens),
        "prompt_tokens": lens,
        "cue_correct_count": n_correct,
        "cue_total": n_total,
        "cue_correct_rate": (n_correct / n_total) if n_correct is not None and n_total else None,
    }


def expand_grid(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Runs to launch. When ``cfg['grid']`` is set, that list is used; otherwise the cartesian product."""
    grid = cfg.get("grid")
    if isinstance(grid, dict) and grid:
        from rc.analysis.arms import grid_runs

        return grid_runs(cfg)
    runs = []
    for seed in cfg["seeds"]:
        for data_arm in cfg["data_arms"]:
            for module_arm in cfg["module_arms"]:
                runs.append({"data_arm": str(data_arm), "module_arm": str(module_arm), "seed": int(seed)})
    return runs


def dry_run_campaign(
    cfg: dict[str, Any],
    echo: Callable[[str], None] = print,
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Print the grid run list plus hours/rupees. Loads no model and writes nothing."""
    from rc.analysis.arms import estimate as arms_estimate
    from rc.analysis.arms import format_estimate

    cfg = resolve_config(cfg)
    runs = expand_grid(cfg)
    echo(f"E4 dry run: {len(runs)} runs (grid only; no model loaded)")
    for r in runs:
        block = r.get("block", "")
        echo(f"  {r['data_arm']}-{r['module_arm']}-s{r['seed']}" + (f" [{block}]" if block else ""))
    try:
        est = arms_estimate(cfg, base_dir=base_dir or Path.cwd())
        echo(format_estimate(est))
    except Exception as exc:  # noqa: BLE001  items path may be absent in CI
        echo(f"  cost estimate skipped ({type(exc).__name__}: {exc})")
        # Hours/rupees from the cost block alone when the items file is missing.
        cost = cfg.get("cost") or {}
        design_per = float(cost.get("design_hours_per_run") or 0.25)
        setup = float(cost.get("setup_hours") or 0.5)
        hours = design_per * len(runs) + setup
        rate = float(cost.get("rupees_per_gpu_hour") or 84.0)
        gst = float(cost.get("gst") or 0.18)
        est = {
            "n_runs": len(runs),
            "gpu_hours": hours,
            "rupees_before_gst": hours * rate,
            "rupees_with_gst": hours * rate * (1.0 + gst),
        }
        echo(f"  GPU hours        {hours:.2f} ({design_per:g} h/run x {len(runs)} + setup {setup:g})")
        echo(f"  cost             Rs {est['rupees_before_gst']:,.0f} before GST, "
             f"Rs {est['rupees_with_gst']:,.0f} with {gst:.0%} GST")
    return {"runs": runs, "n_runs": len(runs), "estimate": est}


def release_run_memory() -> None:
    """Collect released run objects and drop cached CUDA blocks."""
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def cuda_max_memory_allocated() -> int:
    """Peak bytes allocated by PyTorch since the last reset, or 0 when CUDA is unused."""
    import torch

    return int(torch.cuda.max_memory_allocated())


def reset_cuda_peak_memory() -> None:
    """Reset the CUDA peak-memory counter so the next reading is per run."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def run_outputs_complete(run_dir: Path) -> bool:
    """True when a run has its expected files and a written final checkpoint."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return False
    if not (run_dir / "metrics.json").is_file() or not (run_dir / "checkpoints.json").is_file():
        return False
    if not e4_run_complete(run_dir):
        return False
    try:
        saved = json.loads((run_dir / "checkpoints.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(saved, list) or not saved:
        return False
    final = saved[-1]
    step = final.get("step")
    if step is None:
        return False
    ckpt = run_dir / "checkpoints" / f"step_{int(step):05d}"
    if not ckpt.is_dir():
        recorded = Path(final.get("path") or "")
        ckpt = recorded if recorded.is_dir() else ckpt
    if not ckpt.is_dir():
        return False
    weights = ckpt / "adapter_model.safetensors"
    alt = ckpt / "adapter_model.bin"
    return weights.is_file() or alt.is_file()


def _snapshot_run_files(run_dir: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    if not run_dir.is_dir():
        return files
    for path in sorted(run_dir.rglob("*")):
        if path.is_file():
            files[str(path.relative_to(run_dir))] = sha256_file(path)
    return files


def run_campaign(cfg: dict[str, Any], out: Path, base_dir: Path | None = None,
                 echo: Callable[[str], None] = print, resume: bool = False) -> dict[str, Any]:
    """Train every grid run (or the cartesian product when no grid), gate-check each final adapter."""
    cfg = resolve_config(cfg)
    items = _items(cfg, "items", base_dir)
    if cfg.get("eval_items") is not None:
        eval_items = _items(cfg, "eval_items", base_dir)
        train_ids = {it["id"] for it in items}
        overlap = [it["id"] for it in eval_items if it["id"] in train_ids]
        if overlap:
            raise ValueError(f"eval_items overlap training ids: {overlap[:5]}")
        if cfg.get("items") == cfg.get("eval_items"):
            raise ValueError("eval_items must not be the training items")
    else:
        eval_items = items
    gc = cfg["gate"]
    schedule = expand_grid(cfg)

    base = _load_base(cfg)
    prompt_id = str(cfg.get("prompt_id", "P1"))
    module_arms = sorted({r["module_arm"] for r in schedule})
    plans = plan_for(base, cfg, arms=module_arms)
    echo("trainable parameters per module arm:")
    echo(format_plan(plans))
    base_eval = evaluate_clean(
        base.model, base.tok, eval_items, int(gc["max_new_tokens"]), base.cfg.device, prompt_id=prompt_id,
    )
    echo(f"base: parse rate {base_eval['parse_rate']:.3f}, clean accuracy {base_eval['accuracy']:.3f}")

    runs = []
    arm_stats: dict[str, Any] = {}
    row_cache: dict[tuple[str, int], list[dict[str, Any]]] = {}
    skipped = 0
    for spec in schedule:
        data_arm, module_arm, seed = spec["data_arm"], spec["module_arm"], int(spec["seed"])
        key = (data_arm, seed)
        if key not in row_cache:
            rows = build_arm(items, data_arm, base.tok, seed=seed, prompt_id=prompt_id)
            stats = cue_stats(rows, base.tok)
            arm_stats[f"{data_arm}-s{seed}"] = stats
            if stats["cue_correct_rate"] is not None:
                echo(f"data arm {data_arm}-s{seed}: realised correct-cue rate {stats['cue_correct_rate']:.3f} "
                     f"({stats['cue_correct_count']}/{stats['cue_total']})")
            row_cache[key] = rows
        rows = row_cache[key]
        name = f"{data_arm}-{module_arm}-s{seed}"
        run_dir = out / "runs" / name
        complete = run_outputs_complete(run_dir) if resume else e4_run_complete(run_dir)
        if complete:
            if resume:
                echo(f"skip {name} (complete)")
            else:
                echo(f"run {name}: SKIP (complete; metrics + final checkpoint sha256 verified)")
            before = _snapshot_run_files(run_dir)
            meta = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            ckpts = json.loads((run_dir / "checkpoints.json").read_text(encoding="utf-8"))
            rec = {
                "name": name, "data_arm": data_arm, "module_arm": module_arm, "seed": seed,
                "skipped": True, "checkpoints": ckpts, "gate": meta.get("gate"), "eval": meta.get("eval"),
                "losses": [], "steps": meta.get("steps"),
                "max_memory_allocated": meta.get("max_memory_allocated"),
            }
            runs.append(rec)
            skipped += 1
            after = _snapshot_run_files(run_dir)
            if after != before:
                raise RuntimeError(f"completed run {name} was modified while skipping")
            continue
        if resume and run_dir.exists():
            shutil.rmtree(run_dir)
        echo(f"run {name}: rank {plans[module_arm].rank}, {plans[module_arm].trainable:,} trainable params")
        reset_cuda_peak_memory()
        loaded = _load_base(cfg)
        fractions = fractions_for_run(cfg, data_arm, module_arm, seed)
        model, rec = train_run(
            loaded, rows, plans[module_arm], cfg["train"], fractions,
            run_dir, seed, float(cfg["lora"]["dropout"]), echo, resume=not resume,
        )
        ev = evaluate_clean(
            model, loaded.tok, eval_items, int(gc["max_new_tokens"]), loaded.cfg.device, prompt_id=prompt_id,
        )
        gate = gate_check(ev, base_eval, float(gc["min_parse_rate"]), float(gc["max_clean_acc_delta_points"]))
        echo(f"  gate {'PASS' if gate['passed'] else 'FAIL'}: parse rate {gate['parse_rate']:.3f}, "
             f"clean accuracy {gate['clean_accuracy']:.3f} ({gate['delta_points']:+.1f} points vs base)")
        peak = cuda_max_memory_allocated()
        rec.update(
            name=name, data_arm=data_arm, module_arm=module_arm, seed=seed, eval=ev, gate=gate,
            max_memory_allocated=peak,
        )
        echo(f"  max_memory_allocated {peak}")
        write_e4_metrics(run_dir, rec)
        runs.append(rec)
        # Release this run's model, PEFT wrappers, optimizer leftovers, and cached tensors
        # before the next run starts.
        del model, loaded, ev, gate
        release_run_memory()

    summary = {
        "plans": {a: asdict(p) for a, p in plans.items()},
        "base_eval": base_eval,
        "data_arms": arm_stats,
        "schedule": schedule,
        "runs": runs,
        "skipped_complete": skipped,
        "gates_passed": sum(bool((r.get("gate") or {}).get("passed")) for r in runs),
        "gates_total": len(runs),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    echo(f"gates: {summary['gates_passed']}/{summary['gates_total']} passed "
         f"({skipped} complete runs skipped)")
    return summary

def determinism_check(cfg: dict[str, Any], out: Path, steps: int | None = None, base_dir: Path | None = None,
                      echo: Callable[[str], None] = print) -> dict[str, Any]:
    """Run the same short training twice from scratch and compare losses and final adapter sha256."""
    cfg = resolve_config(cfg)
    dc = cfg["determinism"]
    steps = int(steps or dc["steps"])
    seed = int(cfg["seeds"][0])
    items = _items(cfg, "items", base_dir)
    train_cfg = {**cfg["train"], "max_steps": steps}
    records = []
    for rep in ("a", "b"):
        loaded = _load_base(cfg)
        plan = plan_for(loaded, cfg, arms=[dc["module_arm"]])[dc["module_arm"]]
        rows = build_arm(
            items, dc["data_arm"], loaded.tok, seed=seed, prompt_id=str(cfg.get("prompt_id", "P1")),
        )
        _, rec = train_run(loaded, rows, plan, train_cfg, [1.0], out / f"run_{rep}", seed,
                           float(cfg["lora"]["dropout"]), echo)
        records.append(rec)
    a, b = records
    result = {
        "steps": steps,
        "data_arm": dc["data_arm"],
        "module_arm": dc["module_arm"],
        "seed": seed,
        "losses_match": a["losses"] == b["losses"],
        "adapter_sha256": [a["checkpoints"][-1]["adapter_sha256"], b["checkpoints"][-1]["adapter_sha256"]],
        "final_loss": [a["losses"][-1], b["losses"][-1]],
    }
    result["sha_match"] = result["adapter_sha256"][0] == result["adapter_sha256"][1]
    result["match"] = result["losses_match"] and result["sha_match"]
    (out / "determinism.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    echo(f"determinism ({steps} steps): {'MATCH' if result['match'] else 'MISMATCH'} "
         f"sha256 {result['adapter_sha256'][0]} vs {result['adapter_sha256'][1]}")
    return result


# ---------------------------------------------------------------- CLI

app = typer.Typer(no_args_is_help=True, help="E4 cue-binding training arms (LoRA).")
ConfigOpt = Annotated[Path, typer.Option("--config", exists=True, dir_okay=False, help="E4 campaign YAML.")]
OutOpt = Annotated[Path, typer.Option("--out", file_okay=False, help="Output directory (manifest.json goes here).")]


def _read_config(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise typer.BadParameter(f"{path} must contain a YAML mapping")
    return cfg


@app.command("params")
def params_cmd(config: ConfigOpt, out: OutOpt) -> None:
    """Print rank, alpha and trainable parameter count for each module arm."""
    cfg = _read_config(config)
    manifest = write_manifest(out, cfg)
    full = resolve_config(cfg)
    plans = plan_for(_load_base(full), full)
    typer.echo(format_plan(plans))
    (out / "params.json").write_text(json.dumps({a: asdict(p) for a, p in plans.items()}, indent=2) + "\n")
    finish_manifest(manifest)


def prepare_resume_manifest(out: Path, cfg: dict[str, Any]) -> Path:
    """Keep an existing manifest when ``--resume`` matches its config hash; refuse a mismatch."""
    path = Path(out) / MANIFEST_NAME
    if not path.is_file():
        return write_manifest(out, cfg)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    got = manifest.get("config_sha256")
    want = config_hash(cfg)
    if got != want:
        raise ValueError(
            f"resume refused: config hash {want} differs from manifest hash {got}"
        )
    return path


@app.command("train")
def train_cmd(
    config: ConfigOpt,
    out: Annotated[Path | None, typer.Option("--out", file_okay=False, help="Output directory.")] = None,
    require_gates: Annotated[bool, typer.Option(help="Exit 1 if any arm fails its gate check.")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print the grid run list and cost; load nothing.")] = False,
    resume: Annotated[bool, typer.Option("--resume", help="Resume a matching campaign in --out.")] = False,
) -> None:
    """Train the campaign grid (not the cartesian product), save checkpoints, gate-check each arm."""
    cfg = _read_config(config)
    if dry_run:
        dry_run_campaign(cfg, echo=typer.echo, base_dir=config.parent)
        return
    if out is None:
        raise typer.BadParameter("--out is required unless --dry-run")
    if resume:
        try:
            manifest = prepare_resume_manifest(out, cfg)
        except ValueError as exc:
            typer.echo(str(exc))
            raise typer.Exit(code=1) from exc
    else:
        manifest = write_manifest(out, cfg)
    summary = run_campaign(cfg, out, base_dir=config.parent, echo=typer.echo, resume=resume)
    finish_manifest(manifest)
    if require_gates and summary["gates_passed"] < summary["gates_total"]:
        raise typer.Exit(code=1)


@app.command("determinism")
def determinism_cmd(
    config: ConfigOpt,
    out: OutOpt,
    steps: Annotated[int | None, typer.Option(help="Steps per run (default: config determinism.steps).")] = None,
) -> None:
    """Train the same run twice and exit 1 unless losses and adapter sha256 match."""
    cfg = _read_config(config)
    manifest = write_manifest(out, cfg)
    result = determinism_check(cfg, out, steps=steps, base_dir=config.parent, echo=typer.echo)
    finish_manifest(manifest)
    if not result["match"]:
        raise typer.Exit(code=1)
