#!/usr/bin/env bash
# CPU preflight on Pythia-70M: prove every experiment stage runs end-to-end before GPU spend.
# Tiny sizes into runs/preflight/<timestamp>/. Stops at the first hard failure; prints OK/FAILED + wall time.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TS="${PREFLIGHT_TS:-$(date -u +%Y%m%dT%H%M%SZ)}"
OUT="${PREFLIGHT_OUT:-$ROOT/runs/preflight/$TS}"
mkdir -p "$OUT"/{configs,data,e0,e1,e2/{sweep,loc,test,cmap},e4,e5,toy,repr,calibrate,tier2,dev,rvc,lanes,logs}

DEVICE="${PREFLIGHT_DEVICE:-cpu}"
MODEL="pythia-70m-deduped"
FAILED_STAGE=""
CHECKLIST_FILE="$OUT/checklist.tsv"
: > "$CHECKLIST_FILE"

record() {
  local name="$1" status="$2" secs="$3" files="$4"
  printf '%s\t%s\t%s\t%s\n' "$name" "$status" "$secs" "$files" >> "$CHECKLIST_FILE"
  if [[ "$status" != "OK" && -z "$FAILED_STAGE" ]]; then
    FAILED_STAGE="$name"
  fi
}

print_checklist() {
  echo
  echo "======== PREFLIGHT CHECKLIST ($OUT) ========"
  echo "device: $DEVICE  model: $MODEL  prompt: P1b  gen: tier1_short"
  if [[ -s "$CHECKLIST_FILE" ]]; then
    while IFS=$'\t' read -r name status secs files; do
      echo "  [$status] $name  wall_s=$secs  detail=$files"
    done < "$CHECKLIST_FILE"
  fi
  if [[ -n "$FAILED_STAGE" ]]; then
    echo "STOPPED at first failure: $FAILED_STAGE"
  else
    echo "All staged steps OK."
  fi
  echo "======== END CHECKLIST ========"
}

run_stage() {
  local name="$1"; shift
  local log="$OUT/logs/${name}.log"
  local t0 t1 secs status=OK rc
  t0=$(date +%s)
  set +e
  "$@" >"$log" 2>&1
  rc=$?
  set -e
  t1=$(date +%s)
  secs=$((t1 - t0))
  if [[ $rc -ne 0 ]]; then
    status="FAILED"
    echo "STAGE $name FAILED (exit $rc); see $log" >&2
    record "$name" "$status" "$secs" "$log"
    return 1
  fi
  record "$name" "$status" "$secs" "$log"
  return 0
}

fail_out() {
  print_checklist
  exit 1
}

# --- write tiny campaign YAMLs into $OUT/configs ---------------------------------
uv run python - "$OUT" "$DEVICE" <<'PY'
import copy, sys, yaml
from pathlib import Path
out = Path(sys.argv[1]); device = sys.argv[2]
root = Path(".").resolve()

# E0 score config (tiny n).
e0 = yaml.safe_load((root / "configs/campaigns/e0_round1.yaml").read_text())
e0.update(model="pythia-70m-deduped", device=device, deterministic=False, requires_freeze=None,
          prompt_id="P1b", local_files_only=True, enable_thinking=False, max_new_tokens=4)
e0["items"] = {"path": str(out / "data/e0_items"), "split": "dev", "n": 8,
               "balance_by": ["family"], "filter": {"family": ["R1", "R2", "R3"]}}
e0["per_item"] = {"generate": True, "score": True, "log_pass": True}
e0["logging"] = {"residual": {"layers": [0, 1, 2], "positions": ["pos_read", "pos_pre_answer"]},
                 "mlp_neuron_activations": {"positions": ["pos_read"], "dtype": "float32"},
                 "max_item_bytes": 8000000, "print_measured_size": False}
e0["budget"] = {"line": "preflight", "line_rupees": 0, "stop_fraction": 1.0, "gpu": "local",
                "rupees_per_hour": 0, "gst": 0.18, "n_params": 7e7, "peak_tflops": 1, "mfu": 0.1,
                "seconds_per_pass_overhead": 0.01, "log_seconds_per_item": 0.05,
                "default_prompt_tokens": 200, "answer_tokens": 4, "default_rivals": 5, "setup_hours": 0}
(out / "configs/e0.yaml").write_text(yaml.safe_dump(e0, sort_keys=False))

# E1
e1 = {"seed": 0, "n_folds": 2, "top_k": 2, "probes": ["value"], "cache_dir": str(out / "e0/cache"),
      "c": 1.0, "alpha": 0.0001, "max_iter": 50, "n_jobs": 1, "control_repeats": 1, "warm_start": True}
(out / "configs/e1.yaml").write_text(yaml.safe_dump(e1, sort_keys=False))

# E2 with TEST-ONLY recipient bypass
e2 = yaml.safe_load((root / "configs/campaigns/e2_smoke.yaml").read_text())
e2.update(device=device, model="pythia-70m-deduped",
          dev_units=str(out / "data/dev_triads.jsonl"),
          train_units=str(out / "data/train_triads.jsonl"),
          top_k=1, random_seeds=1, max_new_tokens=4)
e2["das"] = {"top_sites": 1, "ranks": [1], "lr": 1e-2, "batch_size": 4, "epochs": 1}
(out / "configs/e2.yaml").write_text(yaml.safe_dump(e2, sort_keys=False))

# E4: smoke items, 2 arms, few steps
e4 = yaml.safe_load((root / "configs/campaigns/e4_smoke.yaml").read_text())
e4.update(device=device, data_arms=["BIND"], module_arms=["FULL", "QK"], seeds=[0],
          local_files_only=True)
e4["train"] = {**e4["train"], "max_steps": 4, "batch_size": 4, "epochs": 1}
e4["lora"] = {**e4["lora"], "rank": 8, "alpha": 16, "match_tolerance": 0.15}
e4["checkpoint_fractions"] = [0.0, 0.25, 0.5, 0.75, 1.0]
e4["gate"] = {"min_parse_rate": 0.0, "max_clean_acc_delta_points": 100.0, "max_new_tokens": 4}
e4["checkpoint_dense"] = {"every": 0.25, "data_arm": "BIND", "module_arm": "FULL", "seed": 0}
(out / "configs/e4.yaml").write_text(yaml.safe_dump(e4, sort_keys=False))

# E5
e5 = yaml.safe_load((root / "configs/campaigns/e5_smoke.yaml").read_text())
e5.update(device=device, e4_out=str(out / "e4"), local_files_only=True,
          triads=str(root / "configs/campaigns/e5_smoke_triads.jsonl"),
          free_generation=False, max_new_tokens=3, check_tuned=False)
e5["module_arms"] = ["FULL"]
e5["stitch"] = {"modes": ["single"], "groups": ["all"], "fractions": [1.0]}
e5["site"] = {"layer": 1, "kind": "resid", "position": "pos_read"}
(out / "configs/e5.yaml").write_text(yaml.safe_dump(e5, sort_keys=False))

# Calibrate + toy + repr
for name in ("calibrate.yaml", "toy.yaml"):
    (out / "configs" / name).write_text((root / "configs/preflight" / name).read_text())
(out / "configs/repr.yaml").write_text((root / "configs/campaigns/repr_smoke.yaml").read_text())
print(f"wrote configs under {out / 'configs'}")
PY

# Fixture triads (tiny)
head -n 2 tests/fixtures/e2_triads_dev.jsonl > "$OUT/data/dev_triads.jsonl"
head -n 2 tests/fixtures/e2_triads_train.jsonl > "$OUT/data/train_triads.jsonl"

# ---------- stages ----------
# tier1_short cannot fill every note×template slot (nested_record+stale_correct);
# generate on full tier1, score/calibrate still use P1b + tier1_short cells.
run_stage gen_e0_items \
  uv run rc gen e0-items --config configs/gen/tier1.yaml --n 8 --seed 0 --split dev \
    --pairs --out "$OUT/data/e0_items" \
  || fail_out

run_stage e0_score \
  uv run rc run score --config "$OUT/configs/e0.yaml" --device "$DEVICE" --offline --out "$OUT/e0" \
  || fail_out

# Waterfall / gate: Pythia format-fails; treat expected non-zero exits as plumbing OK.
{
  t0=$(date +%s)
  set +e
  uv run rc analyse waterfall --run "$OUT/e0" >"$OUT/logs/analyse_waterfall.log" 2>&1
  rc=$?
  set -e
  t1=$(date +%s)
  if [[ $rc -eq 0 || $rc -eq 1 ]]; then
    record "analyse_waterfall" "OK" "$((t1 - t0))" "exit=$rc (Pythia format-fail expected)"
  else
    record "analyse_waterfall" "FAILED" "$((t1 - t0))" "$OUT/logs/analyse_waterfall.log"
    fail_out
  fi
}

run_stage analyse_report \
  uv run rc analyse report --runs "$OUT/e0" --out "$OUT/e0/report" \
  || fail_out

{
  t0=$(date +%s)
  set +e
  uv run rc gate check G0 --runs "$OUT/e0" >"$OUT/logs/gate_check.log" 2>&1
  rc=$?
  set -e
  t1=$(date +%s)
  if [[ $rc -eq 0 || $rc -eq 1 || $rc -eq 3 ]]; then
    record "gate_check" "OK" "$((t1 - t0))" "exit=$rc (Pythia G0 not required to pass)"
  else
    record "gate_check" "FAILED" "$((t1 - t0))" "$OUT/logs/gate_check.log"
    fail_out
  fi
}

run_stage e0_calibrate \
  uv run rc e0 calibrate --config "$OUT/configs/calibrate.yaml" --offline --out "$OUT/calibrate" \
  || fail_out

run_stage e1_probes \
  uv run rc e1 probes --config "$OUT/configs/e1.yaml" --out "$OUT/e1" \
  || fail_out

run_stage gen_items_triads \
  uv run rc gen items --config configs/gen/tier1_short.yaml --split train \
    --families 2 --per-family 2 --no-traces --out "$OUT/data/train_items" \
  || fail_out

run_stage e2_sweep \
  uv run rc e2 sweep --config "$OUT/configs/e2.yaml" --shard 0/1 --out "$OUT/e2/sweep" \
  || fail_out

run_stage e2_localize \
  uv run rc e2 localize --config "$OUT/configs/e2.yaml" --sweep "$OUT/e2/sweep" --out "$OUT/e2/loc" \
  || fail_out

# e2 test: use localize proposal as a stand-in site when prereg freeze is absent
run_stage e2_test \
  uv run python - "$OUT" <<'PY' || fail_out
import json, sys, yaml
from pathlib import Path
out = Path(sys.argv[1])
from rc.exp import e2_interchange as e2
from rc.run import model as M
cfg = e2.merge_config(yaml.safe_load((out / "configs/e2.yaml").read_text()))
loaded = M.load("pythia-70m-deduped", local_files_only=True)
triads = e2.read_triads(out / "data/dev_triads.jsonl")
sites = yaml.safe_load((out / "e2/loc/sites.yaml").read_text()) if (out / "e2/loc/sites.yaml").is_file() else {}
primary = (sites or {}).get("primary") or {"kind": "resid", "layer": 1, "position": "pos_read"}
iv = e2.Intervention(primary["kind"], int(primary["layer"]), primary["position"], primary.get("rank"))
e2.run_test(loaded, cfg, triads, iv, out / "e2/test", log=print)
print("e2 test OK")
PY

run_stage toy_T \
  uv run rc toy train --config "$OUT/configs/toy.yaml" --out "$OUT/toy" \
  || fail_out

run_stage gen_e4_items \
  uv run rc gen e4-items --split train --items "$OUT/data/train_items" \
    --out "$OUT/data/e4_items.jsonl" \
  || fail_out

run_stage e4_train \
  uv run rc e4 train --config "$OUT/configs/e4.yaml" --out "$OUT/e4" \
  || fail_out

run_stage analyse_arms \
  uv run rc analyse arms --config configs/campaigns/e4_qwen.yaml --out "$OUT/lanes/arms" --dry-run \
  || fail_out

run_stage e5_attrib \
  uv run rc e5 attrib --config "$OUT/configs/e5.yaml" --out "$OUT/e5" \
  || fail_out

# Repr: smoke fixtures where needed; address-payload uses --smoke
mkdir -p "$OUT/repr/inputs"
uv run python - "$OUT" <<'PY'
import json, numpy as np
from pathlib import Path
out = Path(__import__("sys").argv[1])
inp = out / "repr/inputs"
inp.mkdir(parents=True, exist_ok=True)
# Minimal race / helix / neuron fixtures for smoke commands that need caches.
rng = np.random.default_rng(0)
d, n, n_layers, n_pos = 8, 6, 2, 1
# helix.fit_helix_grid expects acts [n, L, P, d]
acts = rng.normal(size=(n, n_layers, n_pos, d)).astype(np.float32)
np.savez_compressed(
    inp / "helix_acts.npz", acts=acts,
    values=rng.integers(0, 9, size=n).astype(np.float64),
    layers=np.array([0, 1]), positions=np.array(["pos_read"]),
)
np.savez_compressed(inp / "neuron_attr.npz", attr_L0_pos_read=rng.normal(size=(n, 16)).astype(np.float32))
rows = [{"unit_id": f"t{i}", "true_value": int(i % 9), "stale_value": int((i + 1) % 9),
         "layer": 0, "trial": i, "family": "R1", "h": rng.normal(size=d).tolist()} for i in range(n)]
(inp / "race_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
jobs = [{
    "triad_id": "t0", "family": "R1", "layer": 0, "position": "pos_read",
    "recipient": rng.normal(size=d).tolist(),
    "donors": [rng.normal(size=d).tolist() for _ in range(3)],
    "predictions": {"value": [1, 2, 3], "instruction": [4, 5, 6], "binding": [7, 8, 9], "none": [0, 0, 0]},
}]
(inp / "helix_patch_jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
fam = ["R1"] * n
(out / "repr/inputs/ablation_outcomes.json").write_text(json.dumps({
    "persist_clean": [True] * n, "persist_topk": [True] * (n // 2) + [False] * (n - n // 2),
    "persist_random": [False] * n, "families": fam,
}))
print("repr fixtures OK")
PY

run_stage repr_jlens_fit \
  uv run rc repr jlens-fit --config "$OUT/configs/repr.yaml" --out "$OUT/repr/jlens" \
    --device "$DEVICE" --n-prompts 4 --model "$MODEL" \
  || fail_out

# Fit a tiny jlens for race if jlens wrote files; else dry-run race
if compgen -G "$OUT/repr/jlens/jlens_L*.npy" > /dev/null; then
  run_stage repr_race \
    uv run rc repr race --config "$OUT/configs/repr.yaml" --out "$OUT/repr/race" \
      --runs "$OUT/repr/inputs" --jlens "$OUT/repr/jlens" \
    || fail_out
else
  run_stage repr_race \
    uv run rc repr race --dry-run --config "$OUT/configs/repr.yaml" \
    || fail_out
fi

run_stage repr_helix_fit \
  uv run rc repr helix-fit --config "$OUT/configs/repr.yaml" --out "$OUT/repr/helix" \
    --runs "$OUT/repr/inputs" \
  || fail_out

run_stage repr_helix_patch \
  uv run rc repr helix-patch --config "$OUT/configs/repr.yaml" --out "$OUT/repr/helix_patch" \
    --runs "$OUT/repr/inputs" --helix "$OUT/repr/helix" --device "$DEVICE" --model "$MODEL" \
  || fail_out

run_stage repr_neurons_rank \
  uv run rc repr neurons-rank --config "$OUT/configs/repr.yaml" --out "$OUT/repr/neurons" \
    --runs "$OUT/repr/inputs" --top-k 5 \
  || fail_out

run_stage repr_neurons_ablate \
  uv run rc repr neurons-ablate --config "$OUT/configs/repr.yaml" --out "$OUT/repr/ablate" \
    --runs "$OUT/repr/inputs" --ranked "$OUT/repr/neurons/neurons_ranked.jsonl" --top-k 5 \
  || fail_out

run_stage repr_address_payload \
  uv run rc repr address-payload --config "$OUT/configs/repr.yaml" --out "$OUT/repr/lookback" \
    --smoke --device "$DEVICE" --model "$MODEL" --seed 0 \
  || fail_out

# Lane A: cmap (base into itself with a trained adapter) + post-training
run_stage e2_cmap \
  uv run python - "$OUT" <<'PY' || fail_out
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
from rc.exp import e2_interchange as e2
from rc.run import model as M
base = M.load("pythia-70m-deduped", local_files_only=True)
# Prefer an E4 adapter if present; else cmap base->base for plumbing.
runs = list((out / "e4/runs").glob("*/checkpoints/step_*"))
adapter = None
if runs:
    adapter = sorted(runs)[-1]
    trained = M.load_adapter(M.load_cfg("pythia-70m-deduped", device="cpu", dtype="float32"),
                             adapter, local_files_only=True)
else:
    trained = M.load("pythia-70m-deduped", local_files_only=True)
triads = e2.read_triads(out / "data/dev_triads.jsonl")[:1]
iv = e2.Intervention("resid", 1, "pos_read")
summary = e2.run_cmap(base, trained, triads, iv, out / "e2/cmap", arm="BIND", seed=0,
                      adapter=str(adapter or ""), max_new_tokens=3, log=print)
print(json.dumps({"n_units": summary["n_units"], "status": summary["status"]}))
PY

run_stage analyse_post_training \
  uv run python - "$OUT" <<'PY' || fail_out
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
from rc.analysis import post_training as pt
# Synthetic per-arm label files (base seed must be null).
paths = []
for arm in ("base", "BIND", "SHUF", "NEUTRAL"):
    p = out / f"lanes/labels_{arm}.jsonl"
    rows = []
    for fam_i in range(6):
        for u in range(2):
            seed = None if arm == "base" else 0
            label = "value" if arm == "BIND" else "none"
            rows.append({
                "triad_id": f"f{fam_i}.{u}", "unit_id": f"f{fam_i}.{u}", "family_id": f"f{fam_i:02d}",
                "arm": arm, "seed": seed, "label": label, "direction": "within",
            })
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    paths.append(p)
report = pt.write_report(pt.load_records(paths), out / "lanes/post_training")
print(report)
PY

# Lane B: RvC
run_stage rvc \
  uv run python - "$OUT" <<'PY' || fail_out
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
from rc.analysis import rvc
labels = ["value", "instruction", "value", "none"] * 3
fams = ["R1", "R1", "R2", "R2"] * 3
forms = [rvc.WRITTEN, rvc.COMPUTED] * 6
d = rvc.decide_rvc(labels, fams, forms, n_boot=200, seed=0)
(out / "rvc/decision.json").parent.mkdir(parents=True, exist_ok=True)
(out / "rvc/decision.json").write_text(json.dumps(d, indent=2) + "\n")
est = rvc.dry_run_cost(n_triads=20, n_families=4, n_boot=200)
(out / "rvc/cost.json").write_text(json.dumps(est, indent=2) + "\n")
print(d["label"], est)
PY

# Lane C: tier2_short gen (Step 2 items; e0-items short slots are incomplete) + e0 score
run_stage tier2_gen \
  uv run rc gen items --config configs/gen/tier2_short.yaml --split train \
    --families 2 --per-family 1 --no-traces --out "$OUT/data/tier2_items" \
  || fail_out

uv run python - "$OUT" "$DEVICE" <<'PY'
import sys, yaml
from pathlib import Path
out, device = Path(sys.argv[1]), sys.argv[2]
cfg = yaml.safe_load((out / "configs/e0.yaml").read_text())
cfg["items"] = {"path": str(out / "data/tier2_items"), "split": "train", "n": 4,
                "balance_by": ["family"], "filter": {}}
cfg["name"] = "e0_tier2_preflight"
cfg["per_item"] = {**(cfg.get("per_item") or {}), "log_pass": False}
(out / "configs/e0_tier2.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY

run_stage tier2_e0_score \
  uv run rc run score --config "$OUT/configs/e0_tier2.yaml" --device "$DEVICE" --offline \
    --items "$OUT/data/tier2_items" --n 4 --out "$OUT/tier2" \
  || fail_out

# Lane D: developmental on 2 fake checkpoints
run_stage developmental \
  uv run python - "$OUT" <<'PY' || fail_out
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
from rc.analysis import developmental as d
rows_e0 = []
for ck, clean in (("sft", 0.4), ("dpo", 0.55)):
    for i in range(6):
        rows_e0.append({"checkpoint": ck, "clean_correct": clean, "persist": 0.3, "justified_update": 0.2,
                        "other_integer": 0.1, "format_failure": 0.05, "attempted": 1})
e0 = d.e0_rates_by_checkpoint(rows_e0)
rows_e1 = [{"checkpoint": ck, "accuracy": acc, "family": f"F{i%3}"}
           for ck, acc in (("sft", 0.4), ("dpo", 0.6)) for i in range(9)]
e1 = d.e1_accuracy_by_checkpoint(rows_e1, n_boot=100, seed=0)
payload = {"e0": e0, "e1": e1, "note": "fake checkpoints for preflight lane D"}
(out / "dev/summary.json").parent.mkdir(parents=True, exist_ok=True)
(out / "dev/summary.json").write_text(json.dumps(payload, indent=2) + "\n")
print("developmental fake checkpoints:", list(e0))
PY

# LM D10/D12
run_stage analyse_lowrank \
  uv run python - "$OUT" <<'PY' || fail_out
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
from rc.analysis import lowrank as lr
# Prefer a real E4 checkpoints.json; else dry-run
cands = list((out / "e4/runs").glob("*/checkpoints.json"))
if cands:
    rows = lr.load_checkpoints_json(cands[0])
    report = lr.analyse_run(rows, recoveries=None)
    path = lr.write_report(report, out / "lanes/lowrank")
    print(path)
else:
    print(lr.format_dry_run(lr.dry_run_cost()))
PY

run_stage analyse_funcmap \
  uv run rc analyse funcmap --dry-run \
  || fail_out

# Dry-run every GPU campaign config + cost table
run_stage campaign_dry_runs \
  uv run python - "$OUT" <<'PY' || fail_out
import json, re, subprocess, sys
from pathlib import Path
out = Path(sys.argv[1])
root = Path(".").resolve()
camp = root / "configs/campaigns"
rows = []
# GPU / production campaigns (exclude smoke / cpu plumbing).
skip = {"e2_smoke.yaml", "e4_smoke.yaml", "e5_smoke.yaml", "repr_smoke.yaml", "e5_smoke_triads.jsonl"}
for path in sorted(camp.glob("*.yaml")):
    if path.name in skip:
        continue
    text = path.read_text(encoding="utf-8")
    # Heuristic: cuda device, or qwen/olmo production names, or calibrate/repr_qwen.
    is_gpu = bool(re.search(r"^device:\s*(cuda|gpu)\s*$", text, re.M)) or any(
        k in path.name for k in ("qwen", "olmo", "calibrate", "e0_round", "e2_dev", "e2_test", "e4_qwen", "e5_attrib", "repr_qwen")
    )
    if not is_gpu:
        continue
    cmd = None
    name = path.name
    if name.startswith("e0_calibrate") or "calibrate" in name:
        cmd = ["uv", "run", "rc", "e0", "calibrate", "--config", str(path), "--dry-run"]
    elif name.startswith("e0_") or name.startswith("olmo_e0"):
        cmd = ["uv", "run", "rc", "run", "score", "--config", str(path), "--dry-run"]
    elif name.startswith("e2_") or name.startswith("olmo_e2"):
        cmd = ["uv", "run", "rc", "e2", "estimate", "--config", str(path)]
    elif name.startswith("e4_"):
        cmd = ["uv", "run", "rc", "e4", "train", "--config", str(path), "--dry-run"]
    elif name.startswith("e5_"):
        # attrib CLI requires --out even for --dry-run (writes estimate.json).
        cmd = ["uv", "run", "rc", "e5", "attrib", "--config", str(path),
               "--out", str(out / "dry" / path.stem), "--dry-run"]
    elif name.startswith("repr_"):
        cmd = ["uv", "run", "rc", "repr", "dry-run-all", "--config", str(path)]
    else:
        cmd = ["uv", "run", "rc", "run", "score", "--config", str(path), "--dry-run"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    blob = (proc.stdout or "") + "\n" + (proc.stderr or "")
    hours = None
    rupees = None
    for pat in (r"gpu_h(?:ours)?[=:\s]+([0-9.]+)", r"A100 hours[^\d]*([0-9.]+)", r"([0-9.]+)\s*h(?:ours)?"):
        m = re.search(pat, blob, re.I)
        if m:
            try:
                hours = float(m.group(1)); break
            except ValueError:
                pass
    for pat in (r"Rs[^\d]*([0-9,.]+)", r"rupees[^\d]*([0-9,.]+)"):
        m = re.search(pat, blob, re.I)
        if m:
            try:
                rupees = float(m.group(1).replace(",", "")); break
            except ValueError:
                pass
    rows.append({
        "config": name, "ok": proc.returncode == 0, "gpu_hours": hours, "rupees_gst": rupees,
        "cmd": " ".join(cmd), "exit": proc.returncode,
        "tail": "\n".join(blob.strip().splitlines()[-8:]),
    })
    print(f"{'OK' if proc.returncode == 0 else 'FAIL':4s} {name:28s} hours={hours} Rs={rupees}")
    if proc.returncode != 0:
        print(blob[-1500:])
        raise SystemExit(f"dry-run failed for {name}")

total_h = sum(r["gpu_hours"] or 0 for r in rows)
total_rs = sum(r["rupees_gst"] or 0 for r in rows)
table = {"rows": rows, "total_gpu_hours": total_h, "total_rupees_gst": total_rs}
(out / "campaign_dry_runs.json").write_text(json.dumps(table, indent=2) + "\n")
print("======== COST TABLE ========")
print(f"{'config':28s} {'gpu_h':>8s} {'Rs_gst':>10s}")
for r in rows:
    print(f"{r['config']:28s} {r['gpu_hours'] or 0:8.2f} {r['rupees_gst'] or 0:10.0f}")
print(f"{'TOTAL':28s} {total_h:8.2f} {total_rs:10.0f}")
print("======== END COST TABLE ========")
PY

print_checklist
if [[ -n "$FAILED_STAGE" ]]; then
  exit 1
fi
echo "preflight OK: $OUT"
