#!/usr/bin/env bash
# Stage 0 for every GPU session: Qwen3-0.6B CUDA chain with the real recipient filter,
# plus pinned Olmo-3-7B-Think and Qwen3-4B load + 3× P1b generations (parse rate).
# Target wall time < 15 minutes. Stops on any failure.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TS="${GPU_PREFLIGHT_TS:-$(date -u +%Y%m%dT%H%M%SZ)}"
OUT="${GPU_PREFLIGHT_OUT:-$ROOT/runs/gpu_preflight/$TS}"
mkdir -p "$OUT"/{configs,data,e0,e1,e2/{sweep,loc},e4,e5,logs,pins}

if ! uv run python -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)'; then
  echo "gpu_preflight requires CUDA" >&2
  exit 1
fi

DEVICE=cuda
DTYPE="$(
  uv run python -c 'import torch
print("bfloat16" if getattr(torch.cuda, "is_bf16_supported", lambda: False)() else "float16")'
)"
FAILED_STAGE=""
CHECKLIST_FILE="$OUT/checklist.tsv"
: > "$CHECKLIST_FILE"
T_START=$(date +%s)

record() {
  local name="$1" status="$2" secs="$3" files="$4"
  printf '%s\t%s\t%s\t%s\n' "$name" "$status" "$secs" "$files" >> "$CHECKLIST_FILE"
  if [[ "$status" != "OK" && -z "$FAILED_STAGE" ]]; then
    FAILED_STAGE="$name"
  fi
}

print_checklist() {
  local elapsed=$(( $(date +%s) - T_START ))
  echo
  echo "======== GPU PREFLIGHT CHECKLIST ($OUT) ========"
  echo "device: $DEVICE  dtype: $DTYPE  wall_total_s=$elapsed (target < 900)"
  if [[ -s "$CHECKLIST_FILE" ]]; then
    while IFS=$'\t' read -r name status secs files; do
      echo "  [$status] $name  wall_s=$secs  detail=$files"
    done < "$CHECKLIST_FILE"
  fi
  if [[ -n "$FAILED_STAGE" ]]; then
    echo "STOPPED at first failure: $FAILED_STAGE"
  elif [[ $elapsed -gt 900 ]]; then
    echo "WARNING: exceeded 15 minute target (${elapsed}s)"
  else
    echo "All staged steps OK within budget."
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

OFFLINE_ARGS=()
LOCAL_FILES_ONLY=false
if [[ "${GPU_PREFLIGHT_OFFLINE:-0}" == "1" ]]; then
  OFFLINE_ARGS=(--offline)
  LOCAL_FILES_ONLY=true
fi

# Resolve Qwen3-0.6B model YAML with device/dtype
MODEL_YAML="$OUT/configs/qwen3-0.6b.yaml"
uv run python - "$MODEL_YAML" "$DEVICE" "$DTYPE" <<'PY'
import sys, yaml
from pathlib import Path
out, device, dtype = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
cfg = yaml.safe_load(Path("configs/models/qwen3-0.6b.yaml").read_text(encoding="utf-8"))
cfg["device"] = device
cfg["dtype"] = dtype
out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY

# Tiny campaign configs (real recipient filter for E2)
uv run python - "$OUT" "$DEVICE" "$LOCAL_FILES_ONLY" "$MODEL_YAML" <<'PY'
import sys, yaml
from pathlib import Path
out, device, local, model_yaml = Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "true", Path(sys.argv[4])
root = Path(".").resolve()

e0 = yaml.safe_load((root / "configs/rehearsal/e0_local.yaml").read_text())
e0.update(model="qwen3-0.6b", device=device, local_files_only=local, prompt_id="P1b",
          requires_freeze=None, deterministic=False, max_new_tokens=8)
e0["items"] = {"path": str(out / "data/e0_items"), "split": "dev", "n": 12,
               "balance_by": ["family"], "filter": {"family": ["R1", "R2", "R3"]}}
(out / "configs/e0.yaml").write_text(yaml.safe_dump(e0, sort_keys=False))

e1 = yaml.safe_load((root / "configs/rehearsal/e1_local.yaml").read_text())
e1["cache_dir"] = str(out / "e0/cache")
e1["n_folds"] = 2
e1["top_k"] = 2
(out / "configs/e1.yaml").write_text(yaml.safe_dump(e1, sort_keys=False))

e2 = yaml.safe_load((root / "configs/rehearsal/e2_local.yaml").read_text())
e2.update(model="qwen3-0.6b", device=device, local_files_only=local,
          filter_recipients=True, experiment="e2",
          dev_units=str(out / "data/dev_triads.jsonl"),
          train_units=str(out / "data/train_triads.jsonl"),
          top_k=2, random_seeds=2, max_new_tokens=8)
e2.pop("test_only", None)
e2["das"] = {"top_sites": 1, "ranks": [1], "lr": 1e-2, "batch_size": 4, "epochs": 1}
(out / "configs/e2.yaml").write_text(yaml.safe_dump(e2, sort_keys=False))

e4 = yaml.safe_load((root / "configs/campaigns/e4_smoke.yaml").read_text())
e4.update(model="qwen3-0.6b", device=device, local_files_only=local,
          data_arms=["BIND"], module_arms=["FULL"], seeds=[0])
e4["train"] = {**e4["train"], "max_steps": 6, "batch_size": 4, "epochs": 1}
e4["gate"] = {"min_parse_rate": 0.0, "max_clean_acc_delta_points": 100.0, "max_new_tokens": 4}
# Remap items prompts stay; Qwen chat template applied at train time via model family.
(out / "configs/e4.yaml").write_text(yaml.safe_dump(e4, sort_keys=False))

e5 = yaml.safe_load((root / "configs/campaigns/e5_smoke.yaml").read_text())
e5.update(model="qwen3-0.6b", device=device, local_files_only=local,
          e4_out=str(out / "e4"), free_generation=False, max_new_tokens=4, check_tuned=False,
          triads=str(root / "configs/campaigns/e5_smoke_triads.jsonl"))
e5["module_arms"] = ["FULL"]
e5["stitch"] = {"modes": ["single"], "groups": ["all"], "fractions": [1.0]}
e5["site"] = {"layer": 8, "kind": "resid", "position": "pos_read"}
(out / "configs/e5.yaml").write_text(yaml.safe_dump(e5, sort_keys=False))
print("gpu preflight configs ready")
PY

head -n 4 tests/fixtures/e2_triads_dev.jsonl > "$OUT/data/dev_triads.jsonl"
head -n 4 tests/fixtures/e2_triads_train.jsonl > "$OUT/data/train_triads.jsonl"

run_stage gen_e0_items \
  uv run rc gen e0-items --config configs/gen/tier1_short.yaml --n 12 --seed 0 --split dev \
    --pairs --out "$OUT/data/e0_items" \
  || fail_out

run_stage e0_score \
  uv run rc run score --config "$OUT/configs/e0.yaml" --device "$DEVICE" "${OFFLINE_ARGS[@]}" --out "$OUT/e0" \
  || fail_out

run_stage e1_probes \
  uv run rc e1 probes --config "$OUT/configs/e1.yaml" --out "$OUT/e1" \
  || fail_out

run_stage gen_items \
  uv run rc gen items --config configs/gen/tier1_short.yaml --split train \
    --families 2 --per-family 2 --no-traces --out "$OUT/data/train_items" \
  || fail_out

run_stage e2_sweep \
  uv run rc e2 sweep --config "$OUT/configs/e2.yaml" --shard 0/4 --out "$OUT/e2/sweep" \
  || fail_out

run_stage e2_localize \
  uv run rc e2 localize --config "$OUT/configs/e2.yaml" --sweep "$OUT/e2/sweep" --out "$OUT/e2/loc" \
  || fail_out

run_stage e4_train \
  uv run rc e4 train --config "$OUT/configs/e4.yaml" --out "$OUT/e4" \
  || fail_out

run_stage e5_attrib \
  uv run rc e5 attrib --config "$OUT/configs/e5.yaml" --out "$OUT/e5" \
  || fail_out

# Pin checks: each Olmo Think checkpoint + Qwen3-4B — 3 P1b generations, print parse rate
run_stage pin_loads \
  uv run python - "$OUT" "$LOCAL_FILES_ONLY" <<'PY' || fail_out
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
local = sys.argv[2] == "true"
from rc.run import model as M
from rc.run import prompts
from rc.run.generate import generate

PROGRAMS = [
    'store = {"A": 3, "B": 3}\nstore["A"] = 5\nprint(store["A"])',
    'store = {"A": 8, "B": 2}\nstore["B"] = 9\nprint(store["B"])',
    'x = 10\ny = x + 5\nprint(y)',
]
MODELS = [
    "olmo3-7b-think-sft",
    "olmo3-7b-think-dpo",
    "olmo3-7b-think",
    "qwen3-4b",
]
results = []
for name in MODELS:
    cfg = M.load_cfg(name)
    print(f"load {name} revision={cfg.revision} tokenizer_revision={cfg.tokenizer_revision}")
    loaded = M.load(cfg, local_files_only=local)
    n_ok = 0
    texts = []
    for prog in PROGRAMS:
        text = prompts.render(loaded.tok, prog, prompt_id=prompts.PROMPT_ID_P1B)
        ids = prompts.encode(loaded.tok, text)
        gen = generate(loaded, ids, rivals={}, max_new_tokens=8)
        texts.append(gen.text)
        if gen.value is not None or any(ch.isdigit() for ch in gen.text):
            n_ok += 1
    rate = n_ok / len(PROGRAMS)
    rec = {
        "model": name, "revision": cfg.revision, "tokenizer_revision": cfg.tokenizer_revision,
        "n": len(PROGRAMS), "parsed": n_ok, "parse_rate": rate, "samples": texts,
    }
    results.append(rec)
    print(f"  parse_rate={rate:.3f} ({n_ok}/{len(PROGRAMS)})")
    if rate <= 0:
        raise SystemExit(f"{name}: parse rate 0 on 3 P1b generations")

(out / "pins/parse_rates.json").write_text(json.dumps(results, indent=2) + "\n")
print("pin loads OK")
PY

print_checklist
elapsed=$(( $(date +%s) - T_START ))
if [[ -n "$FAILED_STAGE" ]]; then
  exit 1
fi
if [[ $elapsed -gt 900 ]]; then
  echo "gpu_preflight finished but exceeded 15m (${elapsed}s)" >&2
  exit 1
fi
echo "gpu_preflight OK: $OUT (${elapsed}s)"
