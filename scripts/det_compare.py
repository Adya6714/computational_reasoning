"""Compare repeated deterministic runs; report the first mismatch (initial weights, corpus, batch order, losses, state hashes, final tensors)."""
import json, sys, torch
def load(d): return json.load(open(f"runs/det/{d}/det.json")), torch.load(f"runs/det/{d}/final_state.pt")
def compare(a, b, label):
    (ja, ta), (jb, tb) = load(a), load(b)
    out = [f"## {label}: {a} vs {b}"]
    checks = [("env threads", ja["env"], jb["env"]), ("initial weights hash", ja["init_hash"], jb["init_hash"]), ("corpus hash", ja["corpus_hash"], jb["corpus_hash"]),
              ("batch-order hash", ja["batch_hash"], jb["batch_hash"])]
    first = None
    for n, x, y in checks:
        ok = x == y; out.append(f"- {n}: {'IDENTICAL' if ok else f'MISMATCH {x} vs {y}'}")
        if not ok and first is None: first = n
    la, lb = ja["losses"], jb["losses"]
    mm = next((i for i, (x, y) in enumerate(zip(la, lb)) if x != y), None)
    out.append(f"- loss log ({len(la)} entries, every 10 steps): {'IDENTICAL (bitwise float equality)' if mm is None and len(la)==len(lb) else f'first mismatch at entry {mm}: {la[mm] if mm is not None else None} vs {lb[mm] if mm is not None else None}'}")
    if mm is not None and first is None: first = f"loss entry {mm}"
    sh = sorted(ja["state_hash"], key=int)
    for s in sh:
        ok = ja["state_hash"][s] == jb["state_hash"].get(s)
        out.append(f"- state hash after step {s}: {'IDENTICAL' if ok else 'MISMATCH'}")
        if not ok and first is None: first = f"state after step {s}"
    bad = [k for k in ta if not torch.equal(ta[k], tb[k])]
    maxd = max((float((ta[k] - tb[k]).abs().max()) for k in ta), default=0.0)
    out.append(f"- final tensors: {len(ta)-len(bad)}/{len(ta)} bitwise equal; max |diff| {maxd:.3e}; final hash {'IDENTICAL' if ja['final_hash']==jb['final_hash'] else 'MISMATCH'}")
    if bad and first is None: first = f"final tensor {bad[0]}"
    out.append(f"- final eval: {ja['final_eval']['acc']:.4f} vs {jb['final_eval']['acc']:.4f}; S {ja['final_eval']['S']:.4f} vs {jb['final_eval']['S']:.4f}")
    out.append(f"- train seconds: {ja['train_seconds']} vs {jb['train_seconds']}")
    out.append(f"- **first mismatch: {first or 'NONE (bit-for-bit reproducible)'}**")
    return "\n".join(out), first
if __name__ == "__main__":
    txt = []
    for arm in ("BIND", "SHUF"):
        t, f = compare(f"70m_s1_{arm}_r1", f"70m_s1_{arm}_r2", f"{arm} repeat pair (1 thread)")
        txt.append(t)
    open("reports/DETERMINISM_CHECK.md", "w").write("# BIND/SHUF determinism check\n\nSingle-thread, torch.use_deterministic_algorithms(True), OMP/MKL=1, fresh processes, fixed seed 1.\n\n" + "\n\n".join(txt) + "\n")
    print("\n\n".join(txt))
