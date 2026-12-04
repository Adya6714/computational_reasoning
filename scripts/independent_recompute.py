"""Independent-style recomputation of E4 headline numbers. Uses only the rendered prompts/options/gold from the item builder; the scoring
(tokenisation, one-sequence-at-a-time log-probs, accuracy, S) is a separate implementation that does not call rc.score or rc.tasks.e4.eval_metrics.
Also checks split overlap. Writes reports/INDEPENDENT_RECOMPUTE.md."""
import json, sys
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(1)
from rc.data.skins import split_skins
from rc.tasks import e4
base = "EleutherAI/pythia-70m-deduped"
cfgp = "configs/models/pythia-70m-deduped.yaml"
import yaml
cfg = yaml.safe_load(open(cfgp))
tok = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg["revision"], local_files_only=True)
disc = sorted(s for s, v in split_skins().items() if v == "discovery")
conf = sorted(s for s, v in split_skins().items() if v == "confirm")
train_pool, test_pool = e4.pools(tok)
items = e4.heldout_items(tok, disc)
lines = ["# Independent recomputation (E4, 70m, 10 deterministic units)\n",
         f"Split overlap: discovery skins {disc}; confirm skins {conf}; skin overlap = {sorted(set(disc) & set(conf))}. "
         f"Entity-ID pools: train {len(train_pool)}, test {len(test_pool)}; id overlap = {sorted(set(map(str, train_pool)) & set(map(str, test_pool)))}.\n",
         f"Held-out items: {len(items)}.\n",
         "| unit | my acc | stored acc | my S | stored S | max abs diff in acc/S |", "|---|---|---|---|---|---|"]
def lp_seq(model, p, c):
    ids = torch.tensor([p + c])
    with torch.no_grad():
        lg = torch.log_softmax(model(input_ids=ids).logits[0].float(), -1)
    return float(sum(lg[len(p) - 1 + i, t] for i, t in enumerate(c)))
worst = 0
for seed in range(1, 6):
    for arm in ("BIND", "SHUF"):
        m = AutoModelForCausalLM.from_pretrained(f"runs/ckpt/70m_det/s{seed}_{arm}/final", local_files_only=True).eval()
        res = {}
        for it in items:
            p = tok(it.prompt_string)["input_ids"]
            lps = [lp_seq(m, p, tok(" " + o + "\n")["input_ids"]) for o in it.options]
            cls = [it.gold["letters"][k] for k in "ABC"]
            res[it.item_id] = (dict(zip(cls, lps)), it.gold["justified"], int(it.relevant))
        acc = np.mean([max(d, key=d.get) == j for d, j, _ in res.values()])
        diffs = []
        for k, (d, j, rel) in res.items():
            if rel == 1:
                d2 = res[k.replace("|REL|", "|IRR|")][0]
                diffs.append((d["follow"] - d["check"]) - (d2["follow"] - d2["check"]))
        S = float(np.mean(diffs))
        st = json.load(open(f"runs/e4_agg/s{seed}_{arm}.json"))
        dd = max(abs(acc - st["forced_acc"]), abs(S - st["S"])); worst = max(worst, dd)
        lines.append(f"| s{seed}_{arm} | {acc:.3f} | {st['forced_acc']:.3f} | {S:.2f} | {st['S']:.2f} | {dd:.2g} |")
        print(seed, arm, round(acc, 3), round(S, 2), flush=True)
lines.append(f"\nLargest absolute disagreement across all units: {worst:.3g}. (Differences of order 1e-4 in S are expected from padded-batch vs single-sequence float arithmetic.)")
open("reports/INDEPENDENT_RECOMPUTE.md", "w").write("\n".join(lines) + "\n")
print("DONE", worst)
