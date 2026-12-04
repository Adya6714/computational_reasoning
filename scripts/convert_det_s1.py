"""Register the 1-thread deterministic seed-1 units (from the determinism check, repeat r1; r2 is bit-identical) as E4 units."""
import json, shutil
from pathlib import Path
import torch
torch.set_num_threads(1)
from rc.model.load import load_model
for arm in ("BIND", "SHUF"):
    src = Path(f"runs/det/70m_s1_{arm}_r1"); d = Path(f"runs/ckpt/70m_det/s1_{arm}")
    if (d / "result.json").exists():
        continue
    (d).mkdir(parents=True, exist_ok=True)
    j = json.load(open(src / "det.json"))
    L = load_model("pythia-70m-deduped", 1)
    L.model.load_state_dict(torch.load(src / "final_state.pt"))
    L.model.save_pretrained(d / "final")
    res = dict(size="70m", seed=1, arm=arm, epochs=4, lr=1e-4, threads=1, deterministic=True, evals=dict(final=j["final_eval"]),
               note="from scripts.det_unit r1 (r2 bit-identical); mid33/mid66 checkpoints were not saved", final_state_hash=j["final_hash"],
               init_hash=j["init_hash"], corpus_hash=j["corpus_hash"], batch_hash=j["batch_hash"], train_seconds_this_attempt=j["train_seconds"])
    (d / "result.json").write_text(json.dumps(res, indent=1))
    print("registered", arm, j["final_eval"]["acc"], j["final_eval"]["S"])
