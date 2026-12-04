"""Deterministic E4 unit (config C) for the BIND/SHUF repeatability check.
Run in a FRESH process with OMP_NUM_THREADS=MKL_NUM_THREADS=<threads> set by the launcher.
Records: initial tensor hashes, corpus/batch-order hashes, loss every 10 steps, state hashes at steps 1,10,48,158,316 and final,
plus the final state_dict (for tensor-level diffs). Nothing here changes rc.train.sft or rc.tasks.e4."""
import hashlib, json, os, sys, time
import numpy as np
import torch
threads = int(sys.argv[4]); tag = sys.argv[5]
torch.set_num_threads(threads)
torch.use_deterministic_algorithms(True)
from rc.model.load import load_model
from rc.data.skins import split_skins
from rc.tasks import e4
from rc.train.corpus import arm_examples, build_corpus
from rc.train.sft import train, make_batches

size, seed, arm = sys.argv[1], int(sys.argv[2]), sys.argv[3]
out = f"runs/det/{size}_s{seed}_{arm}_{tag}"
def h_state(m):
    sd = m.state_dict()
    per = {k: hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k, v in sorted(sd.items())}
    return hashlib.sha256("".join(per.values()).encode()).hexdigest(), per
L = load_model(f"pythia-{size}-deduped", threads)
env = dict(torch=torch.__version__, threads=threads, num_threads=torch.get_num_threads(), omp=os.environ.get("OMP_NUM_THREADS"),
           mkl=os.environ.get("MKL_NUM_THREADS"), det=torch.are_deterministic_algorithms_enabled(), numpy=np.__version__)
init_hash, init_per = h_state(L.model)
train_pool, _ = e4.pools(L.tok)
disc = sorted(s for s, v in split_skins().items() if v == "discovery")
ex = build_corpus(disc, train_pool, e4.N_PAIRS, seed)
arm_ex = arm_examples(ex, arm, seed)
corpus_hash = hashlib.sha256(json.dumps([list(a) for a in arm_ex]).encode()).hexdigest()
batches = make_batches(L.tok, arm_ex, 16, seed, 4)
batch_hash = hashlib.sha256(json.dumps(batches).encode()).hexdigest()
items = e4.heldout_items(L.tok, disc)
res = dict(unit=f"{size}_s{seed}_{arm}", tag=tag, env=env, init_hash=init_hash, init_per=init_per, corpus_hash=corpus_hash,
           batch_hash=batch_hash, first_batches=batches[:3], n_batches=len(batches), losses=[], state_hash={})
def save_cb(frac, step):
    res["state_hash"][step] = h_state(L.model)[0]
t0 = time.time()
n = train(L.model, L.tok, arm_ex, seed, lr=1e-4, epochs=4, ckpt_fracs=(0.0025, 0.0225, 0.1, 0.33, 0.66), save_cb=save_cb,
          log=lambda x: res["losses"].append(x))
fh, fper = h_state(L.model)
res.update(final_hash=fh, final_per=fper, train_seconds=round(time.time() - t0, 1))
res["final_eval"], _ = e4.eval_metrics(L, items)
os.makedirs(out, exist_ok=True)
torch.save({k: v.detach().cpu() for k, v in L.model.state_dict().items()}, out + "/final_state.pt")
open(out + "/det.json", "w").write(json.dumps(res, indent=1))
print("DONE", res["unit"], tag, fh[:12], res["final_eval"]["acc"], res["train_seconds"], flush=True)
