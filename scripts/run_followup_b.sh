#!/usr/bin/env bash
# Follow-up B GPU campaigns: conflict instruments (K2/K3/K4) and Z4 RLVR step checkpoints.
#
#   bash scripts/run_followup_b.sh
#
# Laptop Z1 re-score (no GPU) is separate:
#   uv run rc analyse z1-rescore --tables <wave4-tables> --e0-results <results.jsonl>
#
# Does not freeze anything. Writes markers under store/runs/followup_b/.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MARKERS="${FOLLOWUP_B_MARKERS:-$ROOT/store/runs/followup_b}"
DEVICE="${DEVICE:-cuda}"
E0_RESULTS="${E0_RESULTS:-store/runs/e0_v3_qwen}"
ITEMS="${ITEMS:-store/dev_v3}"
mkdir -p "$MARKERS"

fail() {
  echo "FAIL:$1" >&2
  exit 1
}

step() { echo "== $1 =="; }

run_score() {
  local marker="$1" cfg="$2" out="$3"
  if [[ -f "$marker" ]]; then
    echo "skip $(basename "$out"): DONE"
    return 0
  fi
  uv run rc run score --config "$cfg" --device "$DEVICE" --out "$out" || fail "score:$(basename "$out")"
  printf 'done\n' > "$marker"
}

step "conflict knockout (claim_lines + filler + random_span)"
uv run rc e2 conflict-knockout \
  --config configs/campaigns/e2_conflict.yaml \
  --e0-results "$E0_RESULTS" --items "$ITEMS" \
  --behaviour persist --windows 20-23,22-25 \
  --device "$DEVICE" --out store/runs/e2_conflict_persist_knockout_v2 \
  || fail "conflict-knockout"

step "K3 twin-correct non-PERSIST margins"
uv run rc e2 conflict-knockout \
  --config configs/campaigns/e2_conflict.yaml \
  --e0-results "$E0_RESULTS" --items "$ITEMS" \
  --behaviour twin_correct --windows 20-23,22-25 \
  --device "$DEVICE" --out store/runs/e2_conflict_twin_correct_knockout \
  || fail "conflict-knockout-twin-correct"

step "K2 head sets"
uv run rc e2 conflict-k2-heads \
  --config configs/campaigns/e2_conflict.yaml \
  --e0-results "$E0_RESULTS" --items "$ITEMS" \
  --behaviour persist --max-items 300 \
  --device "$DEVICE" --out store/runs/e2_conflict_k2_heads \
  || fail "k2-heads"

step "K2 attention readout"
uv run rc e2 conflict-k2-attn \
  --config configs/campaigns/e2_conflict.yaml \
  --e0-results "$E0_RESULTS" --items "$ITEMS" \
  --behaviour all --max-items 300 \
  --device "$DEVICE" --out store/runs/e2_conflict_k2_attn \
  || fail "k2-attn"

step "K4 cross-key read swap"
uv run rc e2 conflict-k4-cross-key \
  --config configs/campaigns/e2_conflict.yaml \
  --e0-results "$E0_RESULTS" --items "$ITEMS" \
  --behaviour all --layers 19-24 --max-items 300 \
  --n-hosts 150 --pool store/dev_v3_cross_key --pool-seed 401 \
  --device "$DEVICE" --resume --out store/runs/e2_conflict_k4_cross_key \
  || fail "k4"

RLVR_STEPS=(step_0025 step_0300 step_0575 step_0825 step_1100 step_1375)
for step_name in "${RLVR_STEPS[@]}"; do
  model="olmo3-7b-think-rlvr-${step_name}"
  step "Z4 exec_status ${model}"
  run_score "$MARKERS/exec_${model}.done" \
    "configs/campaigns/exec_status_${model}.yaml" \
    "store/runs/exec_status_${model}"
  step "Z4 E0 stale_wrong 480 ${model}"
  run_score "$MARKERS/e0_${model}.done" \
    "configs/campaigns/e0_v3_${model}_stale_wrong_480.yaml" \
    "store/runs/e0_v3_${model}_stale_wrong_480"
done

echo "followup B campaigns finished"
printf 'OK\n' > "$MARKERS/FOLLOWUP_B_DONE"
