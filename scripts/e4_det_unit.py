"""Deterministic, exact-resumable E4 units (70m, config C: lr 1e-4, 4 epochs, 40 pairs/skin), 1 thread.
Layout: runs/ckpt/70m_det/s<seed>_<arm>/{mid33,mid66,final,result.json,train.log,resume.pt(while running)}.
Re-running skips complete units and exactly resumes a killed one from resume.pt. Usage: python -m scripts.e4_det_unit 70m "2:BIND,2:SHUF" """
import json, os, shutil, sys, time
from pathlib import Path
import torch
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
from rc.data.skins import split_skins
from rc.model.load import load_model
from rc.tasks import e4
from rc.train.corpus import arm_examples, build_corpus, shortcut_audit
from rc.train.sft_resumable import train_resumable

ROOT = Path("runs/ckpt/70m_det")

def run_unit(size, seed, arm):
    d = ROOT / f"s{seed}_{arm}"
    if (d / "result.json").exists():
        return json.loads((d / "result.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    L = load_model(f"pythia-{size}-deduped", 1)
    train_pool, _ = e4.pools(L.tok)
    disc = sorted(s for s, v in split_skins().items() if v == "discovery")
    ex = build_corpus(disc, train_pool, e4.N_PAIRS, seed)
    arm_ex = arm_examples(ex, arm, seed)
    if (d / "audit.json").exists():      # the audit is slow (grouped-CV classifiers) and identical on resume
        audit = json.loads((d / "audit.json").read_text())
    else:
        audit = shortcut_audit(arm_ex, ex)
        (d / "audit.json").write_text(json.dumps(audit, default=float))
    items = e4.heldout_items(L.tok, disc)
    t0 = time.time()
    res = dict(size=size, seed=seed, arm=arm, n_train=len(arm_ex), epochs=4, lr=1e-4, threads=1, deterministic=True, audit=audit, evals={})
    log = open(d / "train.log", "a")
    def save_cb(frac, step):
        tag = f"mid{int(frac*100)}"
        if (d / tag).exists():
            return
        L.model.save_pretrained(d / tag)
        m, _ = e4.eval_metrics(L, items)
        res["evals"][tag] = m
        log.write(json.dumps(dict(tag=tag, step=step, **m)) + "\n"); log.flush()
    n = train_resumable(L.model, L.tok, arm_ex, seed, str(d / "resume.pt"), save_cb=save_cb,
                        log=lambda x: (log.write(json.dumps(x) + "\n"), log.flush()))
    L.model.save_pretrained(d / "final")
    m, _ = e4.eval_metrics(L, items)
    res["evals"]["final"] = m
    for tag in ("mid33", "mid66"):      # evals logged before a resume are recovered from train.log
        if tag not in res["evals"]:
            for line in (d / "train.log").read_text().splitlines():
                j = json.loads(line)
                if j.get("tag") == tag:
                    res["evals"][tag] = {k: v for k, v in j.items() if k not in ("tag", "step")}
    res.update(n_steps=n, train_seconds_this_attempt=round(time.time() - t0, 1))
    (d / "result.json.tmp").write_text(json.dumps(res, indent=1))
    os.replace(d / "result.json.tmp", d / "result.json")
    if (d / "resume.pt").exists():
        (d / "resume.pt").unlink()
    return res

if __name__ == "__main__":
    size = sys.argv[1]
    for u in sys.argv[2].split(","):
        seed, arm = u.split(":")
        r = run_unit(size, int(seed), arm)
        print("UNIT_DONE", seed, arm, {k: round(v, 3) for k, v in r["evals"]["final"].items()}, flush=True)
