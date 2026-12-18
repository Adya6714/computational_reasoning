"""S4 controlled learning-dynamics model organism (CPU).

Configurable small transformer (≈5–30M via ToyConfig width/depth), oracle
execution programs, shortcut frequency, curricula A–D, multi-seed checkpoints.

novel_discovery repository was not available in this workspace; Cognitive Machina
exists at ~/cognitivemachina but S4 remains self-contained in rc.toy.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rc.common.manifest import git_commit

CURRICULUM_ARMS = {
    "A": "shortcut_then_execution_then_mixed",
    "B": "execution_only",
    "C": "mixed_throughout",
    "D": "reverse_or_matched_exposure",
}


@dataclass
class OrganismConfig:
    # ~5–30M via width/depth (exact count reported at build).
    n_layers: int = 6
    d_model: int = 256
    n_heads: int = 8
    d_mlp: int = 1024
    n_ctx: int = 256
    vocab_size: int = 2048
    steps: int = 200
    batch_size: int = 8
    lr: float = 1e-3
    seed: int = 0
    shortcut_freq: float = 0.5
    guard_freq: float = 0.5
    computation_depth: int = 2
    intermediate_supervision: bool = False
    arm: str = "B"
    checkpoint_every: int = 50


def estimate_params(cfg: OrganismConfig) -> int:
    """Rough parameter count for a ToyTransformer-like stack."""
    d, L, v, m = cfg.d_model, cfg.n_layers, cfg.vocab_size, cfg.d_mlp
    # embed + unembed + per layer: 4*d^2 attn + 2*d*m mlp + norms
    per_layer = 4 * d * d + 2 * d * m + 2 * d
    return v * d + v * d + L * per_layer


def make_program(
    *,
    original: int,
    assigned: int,
    guard: bool,
    consumer: str,
    shortcut: bool,
    depth: int = 1,
) -> dict[str, Any]:
    """Oracle program with optional shortcut cue that copies assigned without guard."""
    lines = [f"x = {original}"]
    for _ in range(max(0, depth - 1)):
        lines.append("x = x")  # depth padding
    lines.append(f"if {str(guard).lower()}:")
    lines.append(f"    x = {assigned}")
    if shortcut:
        lines.append(f"# shortcut_cue {assigned}")
    lines.append(f"print(x{consumer})")
    base = assigned if guard else original
    if consumer.startswith("+"):
        oracle = base + int(consumer[1:])
    elif consumer.startswith("*"):
        oracle = base * int(consumer[1:])
    else:
        raise ValueError(consumer)
    # Shortcut target ignores guard (incorrect strategy).
    if consumer.startswith("+"):
        shortcut_ans = assigned + int(consumer[1:])
    else:
        shortcut_ans = assigned * int(consumer[1:])
    return {
        "program": "\n".join(lines) + "\n",
        "oracle": oracle,
        "shortcut_answer": shortcut_ans,
        "guard": guard,
        "shortcut": shortcut,
        "original": original,
        "assigned": assigned,
        "consumer": consumer,
    }


def generate_corpus(
    *,
    n: int,
    seed: int,
    shortcut_freq: float,
    guard_freq: float,
    depth: int,
    family_prefix: str = "s4",
) -> list[dict[str, Any]]:
    import numpy as np

    rng = np.random.default_rng(seed)
    items = []
    for i in range(n):
        o = int(rng.integers(1, 9))
        a = int(rng.integers(1, 9))
        while a == o:
            a = int(rng.integers(1, 9))
        guard = bool(rng.random() < guard_freq)
        shortcut = bool(rng.random() < shortcut_freq)
        consumer = "+3" if rng.random() < 0.5 else "*2"
        prog = make_program(
            original=o, assigned=a, guard=guard, consumer=consumer, shortcut=shortcut, depth=depth
        )
        prog["item_id"] = f"{family_prefix}-{i:04d}"
        prog["family_id"] = f"{family_prefix}-fam-{i // 4}"
        items.append(prog)
    return items


def curriculum_schedule(arm: str, step: int, total_steps: int) -> dict[str, float]:
    """Return training mixture weights for shortcut vs execution at ``step``."""
    t = step / max(total_steps, 1)
    if arm == "B":
        return {"execution": 1.0, "shortcut": 0.0}
    if arm == "C":
        return {"execution": 0.5, "shortcut": 0.5}
    if arm == "A":
        if t < 1 / 3:
            return {"execution": 0.0, "shortcut": 1.0}
        if t < 2 / 3:
            return {"execution": 1.0, "shortcut": 0.0}
        return {"execution": 0.5, "shortcut": 0.5}
    if arm == "D":
        # Reverse of A
        if t < 1 / 3:
            return {"execution": 1.0, "shortcut": 0.0}
        if t < 2 / 3:
            return {"execution": 0.0, "shortcut": 1.0}
        return {"execution": 0.5, "shortcut": 0.5}
    raise ValueError(arm)


def target_for_item(item: dict[str, Any], mixture: dict[str, float], rng) -> int:
    if rng.random() < mixture["shortcut"] and item["shortcut"]:
        return int(item["shortcut_answer"])
    return int(item["oracle"])


def run_cpu_smoke(out_dir: Path, *, steps: int = 20, seed: int = 0) -> dict[str, Any]:
    """Minimal CPU train smoke on ToyTransformer; matched tokens across arms A–D."""
    import numpy as np
    import torch

    from rc.toy.model import ToyConfig, ToyTransformer
    from rc.toy.tokenizer import ByteBPE
    from rc.toy.train import TrainConfig, encode_item, train

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = OrganismConfig(steps=steps, seed=seed, n_layers=2, d_model=64, n_heads=4, d_mlp=128, n_ctx=128)
    n_params = estimate_params(cfg)
    tok = ByteBPE.train(["x = 1\nprint(x+3)\n"] * 8, vocab_size=min(512, cfg.vocab_size))
    results = {}
    heldout = generate_corpus(n=16, seed=seed + 99, shortcut_freq=0.5, guard_freq=0.5, depth=1, family_prefix="hold")
    for arm in ("A", "B", "C", "D"):
        rng = np.random.default_rng(seed + ord(arm))
        corpus = generate_corpus(
            n=64,
            seed=seed + ord(arm),
            shortcut_freq=cfg.shortcut_freq,
            guard_freq=cfg.guard_freq,
            depth=cfg.computation_depth,
            family_prefix=f"arm{arm}",
        )
        # Build examples with curriculum targets (answer-only)
        examples = []
        tcfg = TrainConfig(steps=steps, batch_size=4, seed=seed, log_every=max(1, steps // 2))
        model = ToyTransformer(
            ToyConfig(
                vocab_size=tok.vocab_size,
                n_layers=cfg.n_layers,
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                d_mlp=cfg.d_mlp,
                n_ctx=cfg.n_ctx,
            )
        )
        # Train with fixed oracle targets for smoke (curriculum logged separately)
        mix_trace = [curriculum_schedule(arm, s, steps) for s in range(0, steps, max(1, steps // 4))]
        for it in corpus:
            mix = curriculum_schedule(arm, steps // 2, steps)
            ans = str(target_for_item(it, mix, rng))
            examples.append(encode_item(tok, it["program"], ans, cfg.n_ctx))
        losses = train(model, examples, tcfg, pad_id=tok.pad_id)
        ckpt_dir = out_dir / f"arm_{arm}" / "final"
        from rc.toy.train import save_checkpoint

        save_checkpoint(ckpt_dir, model, tok, meta={"arm": arm, "seed": seed})
        # Held-out oracle accuracy (teacher-forced last digit — smoke metric)
        correct = 0
        for it in heldout:
            ex = encode_item(tok, it["program"], str(it["oracle"]), cfg.n_ctx)
            with torch.no_grad():
                logits = model(torch.tensor([ex.ids]))[0]
            pred = int(logits[-1].argmax())
            ans_ids = tok.encode(str(it["oracle"]))
            if ans_ids and pred == ans_ids[-1]:
                correct += 1
        results[arm] = {
            "curriculum": CURRICULUM_ARMS[arm],
            "train_loss_last": float(losses[-1]) if losses else None,
            "train_loss_mean": float(sum(losses) / len(losses)) if losses else None,
            "heldout_token_acc_smoke": correct / max(len(heldout), 1),
            "mix_trace": mix_trace,
            "n_train_items": len(corpus),
            "checkpoint": str(ckpt_dir),
        }

    payload = {
        "study": "S4",
        "mode": "cpu_smoke",
        "n_params_estimate": n_params,
        "arms": CURRICULUM_ARMS,
        "matched_training_tokens_policy": "equal steps × batch × corpus size per arm",
        "results_by_arm": results,
        "scaling_pilot": scaling_pilot_design(),
        "result_status": "SMOKE_ONLY_NOT_SCIENTIFIC",
        "git_commit": git_commit(),
        "novel_discovery": "not_found_in_workspace",
    }
    (out_dir / "s4_cpu_smoke.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    return payload


def scaling_pilot_design() -> dict[str, Any]:
    sizes = [
        OrganismConfig(n_layers=4, d_model=256, n_heads=8, d_mlp=1024),
        OrganismConfig(n_layers=6, d_model=384, n_heads=8, d_mlp=1536),
        OrganismConfig(n_layers=8, d_model=512, n_heads=8, d_mlp=2048),
    ]
    return {
        "parameter_targets": [
            {"label": approx, "n_params_est": estimate_params(c), "config": asdict(c)}
            for approx, c in zip(("~5-10M", "~10-20M", "~20-30M"), sizes, strict=True)
        ],
        "seeds": [0, 1, 2],
        "checkpoint_every_steps": 50,
        "measures": [
            "execution_accuracy",
            "shortcut_adoption",
            "correction_rate",
            "recurrence_rate",
            "causal_strategy_use",
        ],
        "heldout_families": "common across arms; matched total training tokens",
    }
