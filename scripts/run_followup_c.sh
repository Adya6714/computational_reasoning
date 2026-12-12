#!/usr/bin/env bash
# Follow-up C: D3 cache/probes, S1 steering, D5 fetch-vs-veto, D6 transplant (Qwen3-4B first).
#
#   bash scripts/run_followup_c.sh
#
# CPU smoke / estimates (no GPU):
#   uv run rc exec-status repr-smoke --out store/runs/exec_status_repr_smoke
#   uv run rc exec-status repr-plan
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DEVICE="${DEVICE:-cuda}"
CFG="${CFG:-configs/campaigns/exec_status_repr_qwen3_4b.yaml}"
SHORT_ITEMS="${SHORT_ITEMS:-store/exec_status_short}"
V3_ITEMS="${V3_ITEMS:-store/exec_status_v3}"
MARKERS="${FOLLOWUP_C_MARKERS:-$ROOT/store/runs/followup_c}"
mkdir -p "$MARKERS"

fail() { echo "FAIL:$1" >&2; exit 1; }
step() { echo "== $1 =="; }

step "D3 cache short"
uv run rc exec-status d3-cache --config "$CFG" --items "$SHORT_ITEMS" --set short \
  --device "$DEVICE" --out store/runs/exec_status_d3_cache_short || fail d3-cache-short

step "D3 cache v3"
uv run rc exec-status d3-cache --config "$CFG" --items "$V3_ITEMS" --set v3 \
  --device "$DEVICE" --out store/runs/exec_status_d3_cache_v3 \
  --results "${V3_RESULTS:-store/runs/exec_status_qwen3-4b}" || fail d3-cache-v3

step "D3 probes"
uv run rc exec-status d3-probe \
  --short-cache store/runs/exec_status_d3_cache_short \
  --v3-cache store/runs/exec_status_d3_cache_v3 \
  --short-items "$SHORT_ITEMS" --v3-items "$V3_ITEMS" \
  --v3-results "${V3_RESULTS:-store/runs/exec_status_qwen3-4b}" \
  --position assign --out store/runs/exec_status_d3_probes || fail d3-probe

step "S1 steering (DEAD held-out)"
uv run rc exec-status s1-steer --config "$CFG" --items "$V3_ITEMS" \
  --cache store/runs/exec_status_d3_cache_v3 --behaviour dead \
  --direction dom --device "$DEVICE" --out store/runs/exec_status_s1_steer || fail s1

step "D5 fetch vs veto"
uv run rc exec-status d5-fetch-veto --config "$CFG" --items "$V3_ITEMS" --set v3 \
  --device "$DEVICE" --out store/runs/exec_status_d5_fetch_veto || fail d5

step "D6 transplant"
uv run rc exec-status d6-transplant --config "$CFG" \
  --short-items "$SHORT_ITEMS" --v3-items "$V3_ITEMS" \
  --device "$DEVICE" --out store/runs/exec_status_d6_transplant || fail d6

printf 'OK\n' > "$MARKERS/FOLLOWUP_C_DONE"
echo "followup C finished"
