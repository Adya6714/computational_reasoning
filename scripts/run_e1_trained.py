"""E1 readouts on every deterministic E4 unit's final checkpoint (+ legacy seed-1 BIND). One Run per unit; skips finished units."""
import json, os
from pathlib import Path
from rc.model.load import from_checkpoint
from rc.tasks.exps import task_e1
units = [(f"det_s{s}_{a}", f"runs/ckpt/70m_det/s{s}_{a}/final") for s in range(1, 6) for a in ("BIND", "SHUF")] + [("legacy_s1_BIND", "runs/ckpt/70m/s1_BIND/final")]
for name, path in units:
    mk = Path(f"runs/cache/e1_trained/{name}.json")
    if mk.exists():
        continue
    L = from_checkpoint(path, "pythia-70m-deduped", 1)
    rid, frozen, base = task_e1(L, name, threads=1, n_ids=3)
    mk.write_text(json.dumps(dict(run_id=rid, frozen=frozen)))
    print("E1_DONE", name, rid, flush=True)
print("E1_ALL_DONE", flush=True)
