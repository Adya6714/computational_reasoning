"""E5B on a trained Pythia-70m: SFT on execution-labelled R2 examples (exact-resume), then competence + behaviour/defline patching on held-out entities."""
import json, os, sys
from pathlib import Path
import torch
torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
from rc.data.skins import id_pool
from rc.model.load import load_model
from rc.store.run import Run
from rc.tasks import e5b
from rc.tasks.e5b_tiny import r2_examples
from rc.train.sft_resumable import train_resumable
d = Path("runs/ckpt/pythia70m_r2"); d.mkdir(parents=True, exist_ok=True)
L = load_model("pythia-70m-deduped", 1)
pool = id_pool(L.tok, n=40)
if not (d / "final").exists():
    ex = r2_examples(pool[:24], 2000, 5)
    train_resumable(L.model, L.tok, ex, 5, str(d / "resume.pt"), lr=1e-4, batch_size=16, epochs=3, ckpt_fracs=(), save_every=20,
                    log=lambda x: open(d / "train.log", "a").write(json.dumps(x) + "\n"))
    L.model.save_pretrained(d / "final")
    if (d / "resume.pt").exists():
        (d / "resume.pt").unlink()
else:
    from rc.model.load import from_checkpoint
    L = from_checkpoint(str(d / "final"), "pythia-70m-deduped", 1)
run = Run("e5b_pythia70m_r2", dict(n_train=2000, epochs=3, lr=1e-4, seed=5, model="pythia-70m-deduped+R2-SFT", layers=[-1, 0, 1, 2, 3, 4, 5]),
          threads=1, label="toy, Pythia-70m R2-SFT, synthetic, EXPLORATORY")
out, lines = {}, []
for mis in (False, True):
    comp, rows = e5b.evaluate(L, "pythia70m-r2", pool[24:], [-1, 0, 1, 2, 3, 4, 5], seed=3, n_random=10, misleading=mis)
    summ = e5b.summarize(rows); out[mis] = (comp, summ)
    run.table(f"summary_{'misleading' if mis else 'neutral'}", summ); run.table(f"pairs_{'misleading' if mis else 'neutral'}", rows)
    lines.append(f"**{'misleading' if mis else 'neutral'} component names**: held-out accuracy SNAPSHOT {comp['SNAPSHOT']:.2f}, FRESH {comp['FRESH']:.2f}")
    lines.append("| site | layer | n | targeted | self | random mean | selectivity |\n|---|---|---|---|---|---|---|")
    for s in summ:
        lines.append(f"| {s['site']} | {s['layer']} | {s['n']} | {s['targeted']:.3f} | {s['self_']:.3f} | {s['random_mean']:.3f} | {s['selectivity']:.3f} |")
    lines.append("")
lines.append("Defline site: donor and recipient differ only AFTER the def line (causal), so its residual is identical and the patch is a no-op by construction (null site).")
run.finish("\n".join(lines), n_events=sum(len(v[1]) for v in out.values()), backend="pythia70m_r2sft", model="pythia-70m-deduped")
print("E5B_PYTHIA_DONE", run.run_id, flush=True)
