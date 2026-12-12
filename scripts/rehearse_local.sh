#!/usr/bin/env bash
# Local / Colab dress rehearsal on Qwen/Qwen3-0.6B (same family/tokenizer/chat template as Qwen3-4B).
# Runs E0 -> E1 -> E2 -> E4 (4 arms) -> E5 in order into runs/rehearsal/<timestamp>/.
# Stops at the first failure, then prints a checklist.
#
# Env:
#   REHEARSE_DEVICE   force device (cuda|mps|cpu); else cuda > mps > cpu
#   REHEARSE_ONLINE=1 drop --offline so Hugging Face weights download on first use (Colab)
#   REHEARSE_OUT / REHEARSE_TS  output dir / timestamp overrides
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TS="${REHEARSE_TS:-$(date -u +%Y%m%dT%H%M%SZ)}"
OUT="${REHEARSE_OUT:-$ROOT/runs/rehearsal/$TS}"
mkdir -p "$OUT"/{configs,data,e0,e1,e2/sweep,e2/loc,e4,e5,logs}

if [[ -n "${REHEARSE_DEVICE:-}" ]]; then
  DEVICE="$REHEARSE_DEVICE"
else
  DEVICE="$(
    uv run python -c 'import torch
if torch.cuda.is_available():
    print("cuda")
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    print("mps")
else:
    print("cpu")'
  )"
fi

# CUDA: bfloat16 when supported (A100+); else float16 (e.g. Colab T4). MPS/CPU stay float32.
if [[ "$DEVICE" == "cuda" ]]; then
  DTYPE="$(
    uv run python -c 'import torch
print("bfloat16" if torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)() else "float16")'
  )"
else
  DTYPE="float32"
fi

# Default: --offline (local HF cache). REHEARSE_ONLINE=1 allows first-use download (Colab).
OFFLINE_ARGS=(--offline)
if [[ "${REHEARSE_ONLINE:-}" == "1" ]]; then
  OFFLINE_ARGS=()
fi

MODEL_YAML="$OUT/configs/qwen3-0.6b.yaml"
PARSE_RATE="n/a"
LORA_TARGETS="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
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
  echo "======== REHEARSAL CHECKLIST ($OUT) ========"
  echo "device: $DEVICE"
  echo "dtype: $DTYPE"
  echo "online: ${REHEARSE_ONLINE:-0} (1 drops --offline)"
  echo "enable_thinking: false"
  echo "score_end_of_turn_token: <|im_end|>"
  echo "deterministic: false (rehearsal)"
  echo "LoRA target modules (Qwen): $LORA_TARGETS"
  echo "parse success rate: $PARSE_RATE (must be > 0.90; format-failure < 10%)"
  if [[ -s "$CHECKLIST_FILE" ]]; then
    while IFS=$'\t' read -r name status secs files; do
      echo "  [$status] $name  wall_s=$secs  files=$files"
    done < "$CHECKLIST_FILE"
  fi
  echo "files under $OUT:"
  find "$OUT" -type f | sort | sed 's/^/  /' | head -n 80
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

# Resolved model YAML (e4/e5 read device/dtype from the model file).
uv run python - "$MODEL_YAML" "$DEVICE" "$DTYPE" <<'PY'
import sys
from pathlib import Path
import yaml
out, device, dtype = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
cfg = yaml.safe_load(Path("configs/models/qwen3-0.6b.yaml").read_text(encoding="utf-8"))
cfg["device"] = device
cfg["dtype"] = dtype
cfg.setdefault("rehearsal", {})
cfg["rehearsal"]["deterministic"] = False
cfg["rehearsal"]["dtype_on_mps_cpu"] = "float32"
cfg["rehearsal"]["dtype_on_cuda"] = "bfloat16_if_supported_else_float16"
cfg["rehearsal"]["resolved_device"] = device
cfg["rehearsal"]["resolved_dtype"] = dtype
out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY

uv run python - "$OUT/manifest.json" "$DEVICE" "$DTYPE" "${REHEARSE_ONLINE:-0}" <<'PY'
import json, platform, sys, time
from pathlib import Path
path, device, dtype, online = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
path.write_text(json.dumps({
    "command": "rehearse_local",
    "model": "qwen3-0.6b",
    "device": device,
    "dtype": dtype,
    "online": online == "1",
    "enable_thinking": False,
    "deterministic": False,
    "score_end_of_turn_token": "<|im_end|>",
    "host": platform.node(),
    "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "note": "cuda: bfloat16 if torch.cuda.is_bf16_supported() else float16; mps/cpu: float32",
}, indent=2) + "\n", encoding="utf-8")
PY

LOCAL_FILES_ONLY=true
if [[ "${REHEARSE_ONLINE:-}" == "1" ]]; then
  LOCAL_FILES_ONLY=false
fi

fill_placeholders() {
  local src="$1" dst="$2"
  sed \
    -e "s|PLACEHOLDER_MODEL_YAML|$MODEL_YAML|g" \
    -e "s|PLACEHOLDER_E0_ITEMS|$OUT/data/e0_items|g" \
    -e "s|PLACEHOLDER_CACHE_DIR|$OUT/e0/cache|g" \
    -e "s|PLACEHOLDER_DEV_TRIADS|$OUT/data/dev_triads.jsonl|g" \
    -e "s|PLACEHOLDER_TRAIN_TRIADS|$OUT/data/train_triads.jsonl|g" \
    -e "s|PLACEHOLDER_E4_ITEMS|$OUT/data/e4_items.jsonl|g" \
    -e "s|PLACEHOLDER_E4_BIND_OUT|$OUT/e4/FULL-BIND|g" \
    -e "s|PLACEHOLDER_E5_TRIADS|$OUT/data/e5_triads.jsonl|g" \
    -e "s|^device:.*|device: $DEVICE|" \
    -e "s|^local_files_only:.*|local_files_only: $LOCAL_FILES_ONLY|" \
    "$src" > "$dst"
}

for f in e0_local e1_local e2_local e4_full_bind e4_full_shuf e4_full_neutral e4_qk_bind e5_local; do
  fill_placeholders "configs/rehearsal/${f}.yaml" "$OUT/configs/${f}.yaml"
done

run_stage prep_e0_items \
  uv run rc gen e0-items --n 30 --seed 0 --split dev --out "$OUT/data/e0_items" \
  || fail_out

run_stage prep_train_step2 \
  uv run rc gen items --config configs/gen/tier1.yaml --split train \
    --families 8 --per-family 4 --no-traces --out "$OUT/data/train_step2" \
  || fail_out

run_stage prep_e4_items \
  uv run rc gen e4-items --split train --items "$OUT/data/train_step2" \
    --out "$OUT/data/e4_items_all.jsonl" \
  || fail_out

uv run python - "$OUT/data/e4_items_all.jsonl" "$OUT/data/e4_items.jsonl" <<'PY'
import sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
lines = [ln for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
dst.write_text("\n".join(lines[:64]) + ("\n" if lines else ""), encoding="utf-8")
print(f"kept {min(64, len(lines))} of {len(lines)} E4 items")
PY

head -n 2 tests/fixtures/e2_triads_dev.jsonl > "$OUT/data/dev_triads.jsonl"
head -n 2 tests/fixtures/e2_triads_train.jsonl > "$OUT/data/train_triads.jsonl"
head -n 2 configs/campaigns/e5_smoke_triads.jsonl > "$OUT/data/e5_triads.jsonl"

run_stage e0 \
  uv run rc run score --config "$OUT/configs/e0_local.yaml" --device "$DEVICE" "${OFFLINE_ARGS[@]}" \
    --out "$OUT/e0" \
  || fail_out

PARSE_RATE="$(
  uv run python - "$OUT/e0" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
rate = None
for c in list(p.glob("**/summary.json")) + list(p.glob("**/waterfall.json")):
    d = json.loads(c.read_text(encoding="utf-8"))
    if isinstance(d, dict) and "parse_rate" in d:
        rate = float(d["parse_rate"]); break
    if isinstance(d, dict) and "format_failure_rate" in d:
        rate = 1.0 - float(d["format_failure_rate"]); break
if rate is None:
    n = ok = 0
    for rpath in p.rglob("*.jsonl"):
        if rpath.name.startswith("reject"):
            continue
        for line in rpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            n += 1
            row = json.loads(line)
            parsed = (row.get("gen_label") != "format_failure") if "gen_label" in row else row.get("parsed")
            if parsed is None:
                parsed = row.get("scorable")
            gen = row.get("generation")
            if parsed is None and isinstance(gen, dict):
                parsed = gen.get("parsed")
            if parsed:
                ok += 1
    rate = (ok / n) if n else None
print(f"{rate:.4f}" if rate is not None else "n/a")
PY
)" || PARSE_RATE="n/a"

run_stage e1 \
  uv run rc e1 probes --config "$OUT/configs/e1_local.yaml" --out "$OUT/e1" \
  || fail_out

run_stage e2_sweep \
  uv run rc e2 sweep --config "$OUT/configs/e2_local.yaml" --shard 0/10 --out "$OUT/e2/sweep" \
  || fail_out

run_stage e2_localize \
  uv run rc e2 localize --config "$OUT/configs/e2_local.yaml" \
    --sweep "$OUT/e2/sweep" --out "$OUT/e2/loc" \
  || fail_out

for arm in full_bind full_shuf full_neutral qk_bind; do
  case "$arm" in
    full_bind) dest="$OUT/e4/FULL-BIND" ;;
    full_shuf) dest="$OUT/e4/FULL-SHUF" ;;
    full_neutral) dest="$OUT/e4/FULL-NEUTRAL" ;;
    qk_bind) dest="$OUT/e4/QK-BIND" ;;
  esac
  run_stage "e4_${arm}" \
    uv run rc e4 train --config "$OUT/configs/e4_${arm}.yaml" --out "$dest" \
    || fail_out
done

LORA_TARGETS="$(
  uv run python - <<'PY'
from rc.exp.e4_train import ARM_PARTS, FAMILY_MODULES
mods = FAMILY_MODULES["qwen3"]
print(",".join(mods[p].split(".")[-1] for p in ARM_PARTS["FULL"]))
PY
)"

run_stage e5 \
  uv run rc e5 attrib --config "$OUT/configs/e5_local.yaml" --out "$OUT/e5" \
  || fail_out

# ---------------------------------------------------------------------------
# HOOK: rc repr stages (another lane adds them). Leave this block in place.
# ---------------------------------------------------------------------------
# REPR_HOOK_BEGIN
mkdir -p "$OUT/repr"
cp configs/campaigns/repr_smoke.yaml "$OUT/configs/repr.yaml"
# Dry-run costing only in rehearsal (no extra GPU); live fits use E0/E2 caches.
run_stage repr_jlens_fit \
  uv run rc repr jlens-fit --dry-run --config "$OUT/configs/repr.yaml" \
  || fail_out
run_stage repr_race \
  uv run rc repr race --dry-run --config "$OUT/configs/repr.yaml" \
  || fail_out
run_stage repr_helix_fit \
  uv run rc repr helix-fit --dry-run --config "$OUT/configs/repr.yaml" \
  || fail_out
run_stage repr_helix_patch \
  uv run rc repr helix-patch --dry-run --config "$OUT/configs/repr.yaml" \
  || fail_out
run_stage repr_neurons_rank \
  uv run rc repr neurons-rank --dry-run --config "$OUT/configs/repr.yaml" \
  || fail_out
run_stage repr_neurons_ablate \
  uv run rc repr neurons-ablate --dry-run --config "$OUT/configs/repr.yaml" \
  || fail_out
# REPR_HOOK_END

print_checklist
if [[ -n "$FAILED_STAGE" ]]; then
  exit 1
fi
