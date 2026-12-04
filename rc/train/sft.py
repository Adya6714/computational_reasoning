"""SWARM-GENERATED | role=interp | item=5.7 | date=2026-12-04
Minimal full-finetune SFT on target action tokens only (loss masked on prompt). Same steps / batch / LR / order across
arms (paired seeds). FP32 CPU. GPU notes: switch dtype/device via model cfg; LoRA path is PENDING (docs/06)."""
from __future__ import annotations

import random


def make_batches(tok, arm_ex, batch_size, seed, epochs):
    order = []
    for ep in range(epochs):
        idx = list(range(len(arm_ex)))
        random.Random(seed * 1000 + ep).shuffle(idx)
        order += [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
    return order


def encode_example(tok, prompt, target):
    p = tok(prompt, add_special_tokens=False).input_ids
    t = tok(target, add_special_tokens=False).input_ids
    return p, t


def train(model, tok, arm_ex, seed, lr=1e-4, batch_size=16, epochs=3, ckpt_fracs=(0.5,), save_cb=None, log=None, device="cpu"):
    import torch
    torch.manual_seed(seed)
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    enc = [encode_example(tok, a[0], a[1]) for a in arm_ex]
    batches = make_batches(tok, arm_ex, batch_size, seed, epochs)
    n = len(batches)
    marks = {max(1, int(f * n)): f for f in ckpt_fracs}
    for step, b in enumerate(batches, 1):
        seqs = [enc[i][0] + enc[i][1] for i in b]
        T = max(map(len, seqs))
        ids = torch.tensor([s + [0] * (T - len(s)) for s in seqs], device=device)
        mask = torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in seqs], device=device)
        labels = torch.full_like(ids, -100)
        for r, i in enumerate(b):
            P, Tn = len(enc[i][0]), len(enc[i][1])
            labels[r, P:P + Tn] = ids[r, P:P + Tn]
        warm = min(1.0, step / 10)
        for g in opt.param_groups:
            g["lr"] = lr * warm
        loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if log and step % 10 == 0:
            log(dict(step=step, of=n, loss=float(loss)))
        if step in marks and save_cb:
            save_cb(marks[step], step)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return n
