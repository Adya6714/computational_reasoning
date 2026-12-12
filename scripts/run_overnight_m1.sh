#!/usr/bin/env bash
# Overnight M1 runner (single 24 GB GPU, repo at /home/cr_v3).
#
# Order: K4 (fixed cross-key pool) → exec_status mechanism shrink option (a) →
#        wave-2 I2 (jlens) → I3 (neurons) → E2 prediction-controls localize.
#
#   bash scripts/run_overnight_m1.sh
#
# Appends all output to /home/fo.log. On each failure writes FAIL:<step> to
# /home/M1N_DONE and continues. Skips a step when its out dir already has
# SHA256SUMS. Passes --resume where the command supports it. At the end tars
# every produced run dir plus the log to /home/m1_overnight.tar.gz (excludes
# cache) and writes OK or the failed-step list to /home/M1N_DONE.
#
# Does not freeze anything. No edits to prereg/ledger.jsonl or decisions/.
# Continue after failures (do not set -e).
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

FO_LOG="${FO_LOG:-/home/fo.log}"
DONE="${DONE:-/home/M1N_DONE}"
TAR_OUT="${TAR_OUT:-/home/m1_overnight.tar.gz}"
DEVICE="${DEVICE:-cuda}"
E0_RESULTS="${E0_RESULTS:-store/runs/e0_v3_qwen}"
ITEMS="${ITEMS:-store/dev_v3}"
E0_CACHE="${E0_CACHE:-store/runs/e0_v3_qwen}"
# 24 GB headroom for Qwen3-4B bf16 (~8 GB weights).
E2_MAX_ROWS="${E2_MAX_ROWS:-24}"
K4_OUT="${K4_OUT:-store/runs/e2_conflict_k4_cross_key}"
EXEC_OUT="${EXEC_OUT:-store/runs/exec_status_mech_qwen3_4b_opt_a}"
I2_OUT="${I2_OUT:-store/runs/repr_i2_jlens}"
I3_PREP_OUT="${I3_PREP_OUT:-store/runs/repr_i3_prep}"
I3_RANK_OUT="${I3_RANK_OUT:-store/runs/repr_i3_rank}"
I3_ABLATE_OUT="${I3_ABLATE_OUT:-store/runs/repr_i3_ablate}"
E2_SWEEP_OUT="${E2_SWEEP_OUT:-store/runs/e2_dev_sweep_m1}"
E2_LOC_OUT="${E2_LOC_OUT:-store/runs/e2_dev_loc_pred_m1}"

FAILED=()
PRODUCED=()

mkdir -p "$(dirname "$FO_LOG")" "$(dirname "$DONE")"
: >>"$FO_LOG"
printf 'overnight start %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$FO_LOG"
printf 'running\n' >"$DONE"

have_sums() {
  [[ -f "$1/SHA256SUMS" ]]
}

note_fail() {
  local step="$1"
  FAILED+=("$step")
  printf 'FAIL:%s\n' "$step" >"$DONE"
  echo "FAIL:$step" | tee -a "$FO_LOG" >&2
}

run_step() {
  local step="$1"
  local out="$2"
  shift 2
  echo "== $step ==" | tee -a "$FO_LOG"
  if have_sums "$out"; then
    echo "skip $step: $out/SHA256SUMS exists" | tee -a "$FO_LOG"
    PRODUCED+=("$out")
    return 0
  fi
  "$@" >>"$FO_LOG" 2>&1
  local code=$?
  if [[ "$code" -ne 0 ]]; then
    note_fail "$step"
    return 0
  fi
  if [[ -d "$out" ]]; then
    PRODUCED+=("$out")
    if [[ ! -f "$out/SHA256SUMS" ]]; then
      # Repr stages write manifests without SHA256SUMS; add one so skips work on rerun.
      (cd "$out" && find . -type f ! -name SHA256SUMS -print0 \
        | sort -z \
        | xargs -0 sha256sum >SHA256SUMS) >>"$FO_LOG" 2>&1 || true
    fi
  fi
}

# --- 1. K4 (fixed) -----------------------------------------------------------
run_step k4 "$K4_OUT" \
  uv run rc e2 conflict-k4-cross-key \
    --config configs/campaigns/e2_conflict.yaml \
    --e0-results "$E0_RESULTS" \
    --items "$ITEMS" \
    --behaviour all \
    --layers 19-24 \
    --max-items 300 \
    --n-hosts 150 \
    --pool store/dev_v3_cross_key \
    --pool-seed 401 \
    --device "$DEVICE" \
    --resume \
    --out "$K4_OUT"

# --- 2. exec_status mechanism shrink option (a) ------------------------------
# From configs/campaigns/exec_status_mech_qwen3_4b.yaml comments:
#   layers 16-27, sites resid,attn, loci condition,assign,
#   directions live_into_dead, n-pairs 120, heads none
if [[ ! -d store/exec_status_v3 ]]; then
  echo "== gen exec_status_v3 ==" | tee -a "$FO_LOG"
  uv run rc gen exec-status \
    --config configs/gen/exec_status_v3.yaml \
    --set v3 --n-per-tier 80 --seed 401 \
    --out store/exec_status_v3 >>"$FO_LOG" 2>&1
  if [[ $? -ne 0 ]]; then
    note_fail "exec_status_gen"
  fi
fi

run_step exec_status_opt_a "$EXEC_OUT" \
  uv run rc exec-status run \
    --config configs/campaigns/exec_status_mech_qwen3_4b.yaml \
    --device "$DEVICE" \
    --out "$EXEC_OUT" \
    --layers 16-27 \
    --sites resid,attn \
    --loci condition,assign \
    --directions live_into_dead \
    --n-pairs 120 \
    --heads none

# --- 3. Wave-2 I2 (J-lens fit) -----------------------------------------------
run_step i2_jlens "$I2_OUT" \
  uv run rc repr jlens-fit \
    --config configs/campaigns/repr_qwen3_4b.yaml \
    --device "$DEVICE" \
    --n-prompts 64 \
    --out "$I2_OUT"

# --- 4. Wave-2 I3 (neuron attribution) ---------------------------------------
if [[ -d "$E0_CACHE" ]]; then
  # prep-neurons writes neuron_attr.npz next to the E0 run (not under --out).
  run_step i3_prep "$I3_PREP_OUT" \
    uv run rc repr prep-neurons \
      --config configs/campaigns/repr_qwen3_4b.yaml \
      --runs "$E0_CACHE" \
      --device "$DEVICE" \
      --n-items 200 \
      --out "$I3_PREP_OUT"

  ATTR="$E0_CACHE/neuron_attr.npz"
  if [[ -f "$ATTR" ]]; then
    run_step i3_rank "$I3_RANK_OUT" \
      uv run rc repr neurons-rank \
        --config configs/campaigns/repr_qwen3_4b.yaml \
        --runs "$E0_CACHE" \
        --out "$I3_RANK_OUT"

    if [[ -f "$I3_RANK_OUT/neurons_ranked.jsonl" ]]; then
      run_step i3_ablate "$I3_ABLATE_OUT" \
        uv run rc repr neurons-ablate \
          --config configs/campaigns/repr_qwen3_4b.yaml \
          --runs "$E0_CACHE" \
          --ranked "$I3_RANK_OUT/neurons_ranked.jsonl" \
          --device "$DEVICE" \
          --out "$I3_ABLATE_OUT"
    else
      note_fail "i3_rank_missing"
    fi
  else
    note_fail "i3_prep_attr"
  fi
else
  echo "skip i3: E0_CACHE $E0_CACHE missing" | tee -a "$FO_LOG"
  note_fail "i3_no_cache"
fi

# --- 5. E2 prediction-controls localize (wave-2) -----------------------------
# Shrink max_rows for 24 GB via a local overlay config.
E2_CFG_DIR="${TMPDIR:-/tmp}/m1_overnight_cfg"
mkdir -p "$E2_CFG_DIR"
E2_CFG="$E2_CFG_DIR/e2_dev_sweep_m1.yaml"
python - <<PY >>"$FO_LOG" 2>&1
from pathlib import Path
import yaml
src = Path("configs/campaigns/e2_dev_sweep.yaml")
cfg = yaml.safe_load(src.read_text())
cfg["max_rows"] = int("${E2_MAX_ROWS}")
cfg["device"] = "${DEVICE}"
# Keep prediction controls on (wave-2 default).
cfg.setdefault("prediction_controls", True)
Path("${E2_CFG}").write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f"wrote ${E2_CFG} max_rows={cfg['max_rows']}")
PY

run_step e2_sweep "$E2_SWEEP_OUT" \
  uv run rc e2 sweep \
    --config "$E2_CFG" \
    --shard 0/1 \
    --out "$E2_SWEEP_OUT"

if have_sums "$E2_SWEEP_OUT" || [[ -d "$E2_SWEEP_OUT/rows" ]]; then
  run_step e2_pred_controls "$E2_LOC_OUT" \
    uv run rc e2 localize \
      --config "$E2_CFG" \
      --sweep "$E2_SWEEP_OUT" \
      --out "$E2_LOC_OUT"
else
  note_fail "e2_sweep_missing"
fi

# --- Archive -----------------------------------------------------------------
ARCHIVE_LIST=("$FO_LOG")
for d in "${PRODUCED[@]:-}"; do
  [[ -d "$d" ]] && ARCHIVE_LIST+=("$d")
done
# Always try to include known outs even if SHA256SUMS write failed mid-step.
for d in "$K4_OUT" "$EXEC_OUT" "$I2_OUT" "$I3_PREP_OUT" "$I3_RANK_OUT" "$I3_ABLATE_OUT" \
         "$E2_SWEEP_OUT" "$E2_LOC_OUT" store/dev_v3_cross_key; do
  [[ -d "$d" ]] || continue
  skip=0
  for existing in "${ARCHIVE_LIST[@]:-}"; do
    [[ "$existing" == "$d" ]] && skip=1 && break
  done
  [[ "$skip" -eq 0 ]] && ARCHIVE_LIST+=("$d")
done

echo "== tar ${TAR_OUT} ==" | tee -a "$FO_LOG"
tar -czf "$TAR_OUT" \
  --exclude='*/cache/*' \
  --exclude='**/cache/**' \
  --exclude='*.pt' \
  --exclude='*.bin' \
  --exclude='**/huggingface/**' \
  "${ARCHIVE_LIST[@]}" >>"$FO_LOG" 2>&1
if [[ $? -ne 0 ]]; then
  note_fail "tar"
fi

if [[ ${#FAILED[@]} -eq 0 ]]; then
  printf 'OK\n' >"$DONE"
  echo "overnight finished OK" | tee -a "$FO_LOG"
else
  IFS=,
  printf 'FAIL:%s\n' "${FAILED[*]}" >"$DONE"
  echo "overnight finished with failures: ${FAILED[*]}" | tee -a "$FO_LOG"
fi
printf 'overnight end %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$FO_LOG"
