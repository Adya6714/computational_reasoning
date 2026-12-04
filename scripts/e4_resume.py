"""Audited E4 driver (70m, config C). Never overwrites a partial unit: a partial unit directory is
moved to runs/ckpt/_partial/<size>_s<seed>_<arm>_attempt<k>/ and the unit is retrained from scratch
under a new attempt ID with lineage.json. No optimizer/RNG state is saved by rc.train.sft, so a
checkpoint-only restart is NOT an exact continuation and is never treated as one."""
import json, sys, shutil, hashlib, time
from pathlib import Path
from rc.tasks import e4

ROOT = Path("runs/ckpt")

def audit_unit(size, seed, arm):
    d = e4.unit_dir(size, seed, arm)
    if (d / "result.json").exists():
        r = json.loads((d / "result.json").read_text())
        have = all((d / t).exists() for t in ("mid33", "mid66", "final"))
        ok = have and r.get("lr") == 1e-4 and r.get("epochs") == 4
        return "complete" if ok else "invalid"
    if d.exists():
        return "partial"
    return "missing"

def main(size, seeds):
    for seed in seeds:
        for arm in ("BIND", "SHUF"):
            st = audit_unit(size, seed, arm)
            print("audit", size, seed, arm, st, flush=True)
            if st == "partial":
                d = e4.unit_dir(size, seed, arm)
                k = 1
                while (ROOT / "_partial" / f"{size}_s{seed}_{arm}_attempt{k}").exists():
                    k += 1
                dest = ROOT / "_partial" / f"{size}_s{seed}_{arm}_attempt{k}"
                shutil.move(str(d), str(dest))
                lineage = dict(unit=f"{size}_s{seed}_{arm}", prior_attempt_dir=str(dest), prior_attempt=k,
                               reason="worker died mid-training (container restart); no optimizer/RNG state saved",
                               resume_kind="retrain-from-scratch (NOT an exact continuation)", started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                d.mkdir(parents=True)
                (d / "lineage.json").write_text(json.dumps(lineage, indent=1))
                st = "missing"
            if st == "complete":
                continue
            r = e4.run_unit(size, seed, arm, threads=3)
            print(size, seed, arm, r["train_seconds"], {k: round(v, 3) for k, v in r["evals"]["final"].items()}, flush=True)

if __name__ == "__main__":
    main(sys.argv[1], [int(s) for s in sys.argv[2].split(",")])
