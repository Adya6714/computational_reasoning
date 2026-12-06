"""E3A/E6 rehearsal on competent trained checkpoints: record trigger/event coverage honestly; zero events/triggers => insufficient coverage."""
import json, sys
import numpy as np
from rc.data.skins import id_pool, split_skins
from rc.model.load import from_checkpoint
from rc.store.run import Run
from rc.tasks import e4
from rc.tasks.e2a import split_sets
from rc.tasks.e3a_e6 import collect_rows, e3a_for_model, e6_for_model, freeze_readout
units = [("det_s5_SHUF", "runs/ckpt/70m_det/s5_SHUF/final"), ("legacy_s1_BIND", "runs/ckpt/70m/s1_BIND/final"), ("det_s2_BIND", "runs/ckpt/70m_det/s2_BIND/final")]
A, B, C = split_sets(); disc = sorted(A + B)
run = Run("e3a_e6_rehearsal", dict(units=[u for u, _ in units], disc=disc, conf=C), threads=1, label="toy, Pythia-70m trained, synthetic, REHEARSAL, EXPLORATORY")
lines = ["Rehearsal only. An event = a RELEVANT item where the model's winning action is not the justified one (natural, no induced errors). "
         "Zero or too few events/triggers = insufficient coverage, not a null result about the method.\n"]
for name, path in units:
    L = from_checkpoint(path, "pythia-70m-deduped", 1)
    pool = id_pool(L.tok, n=40)[24:]
    fn, layer, cv = freeze_readout(L, disc, pool)
    rows = collect_rows(L, name, disc, C, pool, fn, layer)
    ev = {sp: (sum(r["event"] for r in rows if r["split"] == sp and r["relevant"]), sum(1 for r in rows if r["split"] == sp and r["relevant"])) for sp in ("discovery", "confirm")}
    e3 = e3a_for_model(rows)
    try:
        e6 = e6_for_model(L, rows)
    except Exception as ex:
        e6 = dict(skipped=repr(ex)[:200])
    lines.append(f"## {name}\n\nFrozen binding readout: layer {layer}, leave-skins-out CV acc {cv:.2f}. Natural events (relevant items with wrong action): discovery {ev['discovery'][0]}/{ev['discovery'][1]}, confirm {ev['confirm'][0]}/{ev['confirm'][1]}. "
                 f"Overall item accuracy {np.mean([r['correct'] for r in rows]):.3f}.\n\nE3A: `{json.dumps(e3, default=float)[:900]}`\n\nE6: `{json.dumps(e6, default=float)[:900]}`\n")
    print("E3A_E6_UNIT", name, ev, flush=True)
run.finish("\n".join(lines), n_events=len(units), backend="pythia70m_trained", model="pythia-70m-deduped")
print("E3A_E6_DONE", run.run_id, flush=True)
