"""Exact-resume SFT loop. Same maths as rc.train.sft.train (AdamW lr 1e-4 wd 0, warmup 10 steps, grad clip 1.0, batch order from
make_batches(seed)) with model+optimizer state saved atomically every `save_every` steps. Resuming from that state continues the
SAME trajectory (no other RNG is consumed: dropout is 0 for Pythia). Verified by tests/heavy/test_resume.py."""
from __future__ import annotations

import os

from rc.train.sft import encode_example, make_batches


def train_resumable(model, tok, arm_ex, seed, resume_path, lr=1e-4, batch_size=16, epochs=4, ckpt_fracs=(0.33, 0.66),
                    save_cb=None, log=None, save_every=20, stop_after=None, device="cpu"):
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
    start = 0
    if resume_path and os.path.exists(resume_path):
        st = torch.load(resume_path)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); start = st["step"]
    for step, b in enumerate(batches, 1):
        if step <= start:
            continue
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
        if resume_path and step % save_every == 0 and step < n:
            tmp = resume_path + ".tmp"
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step), tmp)
            os.replace(tmp, resume_path)
        if stop_after and step >= stop_after:
            return step
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return n
