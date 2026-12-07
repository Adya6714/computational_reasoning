"""CPU training loop for toy models on generated toy items.

Each item becomes ``<bos> prompt answer <eos>``. The loss is cross-entropy on the answer tokens and the
closing ``<eos>`` only (answer-only loss); prompt tokens carry label -100. The optimiser only receives
parameters with ``requires_grad``, so freezing parameters before calling ``train`` restricts which
weights move (see rc/toy/plant.py).

Checkpoints are directories holding ``model.safetensors``, ``model_config.json``, ``tokenizer.json`` and
``checkpoint.json``. ``checkpoint.json`` records the sha256 of the other three files; ``load_checkpoint``
refuses a checkpoint whose files no longer match.
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from rc.common.hashing import sha256_file
from rc.toy.data import ToyItem
from rc.toy.model import ToyConfig, ToyTransformer
from rc.toy.tokenizer import ByteBPE

IGNORE = -100
WEIGHTS = "model.safetensors"
MODEL_CONFIG = "model_config.json"
TOKENIZER = "tokenizer.json"
CHECKPOINT = "checkpoint.json"


@dataclass(frozen=True)
class Example:
    """Model input ids and next-token labels of equal length; non-answer labels are ``IGNORE``."""

    ids: list[int]
    labels: list[int]


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 200
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 20
    grad_clip: float = 1.0
    seed: int = 0
    log_every: int = 50
    stale: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrainConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown train config keys: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def encode_item(tok: ByteBPE, prompt: str, answer: str, n_ctx: int) -> Example:
    """Tokenise prompt and answer separately so the answer boundary is exact."""
    p = [tok.bos_id] + tok.encode(prompt)
    a = tok.encode(answer) + [tok.eos_id]
    full = p + a
    if len(full) - 1 > n_ctx:
        raise ValueError(f"item needs {len(full) - 1} positions, context is {n_ctx}")
    labels = [IGNORE] * (len(p) - 1) + a
    return Example(full[:-1], labels)


def encode_items(tok: ByteBPE, items: Sequence[ToyItem], n_ctx: int, stale: bool = False) -> list[Example]:
    return [encode_item(tok, it.prompt, it.target(stale), n_ctx) for it in items]


def collate(examples: Sequence[Example], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad to the longest example. Causal attention means real tokens never attend to padding."""
    t = max(len(e.ids) for e in examples)
    ids = torch.full((len(examples), t), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), t), IGNORE, dtype=torch.long)
    for i, e in enumerate(examples):
        ids[i, : len(e.ids)] = torch.tensor(e.ids)
        labels[i, : len(e.labels)] = torch.tensor(e.labels)
    return ids, labels


def answer_loss(model: ToyTransformer, ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy over answer tokens."""
    logits = model(ids)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=IGNORE)


@torch.no_grad()
def evaluate(model: ToyTransformer, examples: Sequence[Example], pad_id: int) -> dict[str, float]:
    """Token-weighted mean answer loss over all examples, and exact-match accuracy of the teacher-forced
    argmax over each example's answer tokens."""
    was_training = model.training
    model.eval()
    ids, labels = collate(examples, pad_id)
    logits = model(ids)
    mask = labels != IGNORE
    nll = F.cross_entropy(logits.transpose(1, 2), labels.clamp(min=0), reduction="none")
    loss = float((nll * mask).sum() / mask.sum())
    correct = ((logits.argmax(-1) == labels) | ~mask).all(dim=1)
    model.train(was_training)
    return {"answer_loss": loss, "answer_accuracy": float(correct.float().mean())}


def _lr_factor(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


def train(
    model: ToyTransformer,
    examples: Sequence[Example],
    cfg: TrainConfig,
    pad_id: int,
    log: Callable[[int, float], None] | None = None,
) -> list[float]:
    """Run ``cfg.steps`` AdamW steps on batches sampled with replacement; return the per-step losses.
    Only parameters with ``requires_grad`` are optimised."""
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("no trainable parameters")
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _lr_factor(s, cfg))
    gen = torch.Generator().manual_seed(cfg.seed)
    model.train()
    losses = []
    for step in range(cfg.steps):
        idx = torch.randint(len(examples), (cfg.batch_size,), generator=gen).tolist()
        ids, labels = collate([examples[i] for i in idx], pad_id)
        loss = answer_loss(model, ids, labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if log is not None and (step % cfg.log_every == 0 or step == cfg.steps - 1):
            log(step, losses[-1])
    model.eval()
    return losses


def save_checkpoint(out_dir: str | Path, model: ToyTransformer, tok: ByteBPE, meta: dict[str, Any] | None = None) -> dict:
    """Write a checkpoint directory (must not already contain a checkpoint) and return its record."""
    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / CHECKPOINT).exists():
        raise FileExistsError(f"{out / CHECKPOINT} already exists")
    state = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
    save_file(state, str(out / WEIGHTS))
    (out / MODEL_CONFIG).write_text(json.dumps(model.cfg.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tok.save(out / TOKENIZER)
    record = {
        "files": {name: sha256_file(out / name) for name in (WEIGHTS, MODEL_CONFIG, TOKENIZER)},
        "n_params": sum(v.numel() for v in state.values()),
        "meta": meta or {},
    }
    with open(out / CHECKPOINT, "x", encoding="utf-8") as f:
        json.dump(record, f, indent=2, sort_keys=True)
        f.write("\n")
    return record


def load_checkpoint(ckpt_dir: str | Path) -> tuple[ToyTransformer, ByteBPE, dict]:
    """Load a checkpoint after checking every file against its recorded sha256."""
    from safetensors.torch import load_file

    d = Path(ckpt_dir)
    record = json.loads((d / CHECKPOINT).read_text(encoding="utf-8"))
    for name, expected in record["files"].items():
        actual = sha256_file(d / name)
        if actual != expected:
            raise ValueError(f"sha256 mismatch for {d / name}: expected {expected}, got {actual}")
    cfg = ToyConfig.from_dict(json.loads((d / MODEL_CONFIG).read_text(encoding="utf-8")))
    model = ToyTransformer(cfg)
    model.load_state_dict(load_file(str(d / WEIGHTS)))
    model.eval()
    return model, ByteBPE.load(d / TOKENIZER), record
