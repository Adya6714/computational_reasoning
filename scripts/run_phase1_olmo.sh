#!/usr/bin/env bash
# Phase 1 Olmo batch (repo at /home/cr_a; Olmo checkpoints likely in HF cache).
#
# Steps: L1 → W1 → R1 (Olmo DPO/RLVR). Single end flag: never marks done mid-run.
#
#   bash scripts/run_phase1_olmo.sh
#
# Log /home/p1o.log, per-step status in /home/P1O_STATUS, tar /home/p1o.tar.gz,
# then write END to /home/P1O_END.
#
# Does not freeze anything. No edits to prereg/ledger.jsonl or decisions/.
# Continue after failures (do not set -e).
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

P1O_LOG="${P1O_LOG:-/home/p1o.log}"
STATUS="${STATUS:-/home/P1O_STATUS}"
TAR_OUT="${TAR_OUT:-/home/p1o.tar.gz}"
END_FLAG="${END_FLAG:-/home/P1O_END}"
DEVICE="${DEVICE:-cuda}"
CFG="${CFG:-configs/campaigns/phase1_olmo.yaml}"

L1_OUT="${L1_OUT:-store/runs/phase1_l1}"
W1_OUT="${W1_OUT:-store/runs/phase1_w1}"
R1_OUT="${R1_OUT:-store/runs/phase1_r1_olmo}"

FAILED=()
PRODUCED=()

mkdir -p "$(dirname "$P1O_LOG")" "$(dirname "$STATUS")" "$(dirname "$END_FLAG")"
: >"$STATUS"
: >>"$P1O_LOG"
printf 'phase1_olmo start %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$P1O_LOG"
printf 'running\n' >"$STATUS"
rm -f "$END_FLAG"

have_sums() {
  [[ -f "$1/SHA256SUMS" ]]
}

note_status() {
  local step="$1"
  local state="$2"
  printf '%s %s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$step" "$state" | tee -a "$STATUS" | tee -a "$P1O_LOG"
}

note_fail() {
  local step="$1"
  FAILED+=("$step")
  note_status "$step" "FAIL"
}

run_step() {
  local step="$1"
  local out="$2"
  shift 2
  echo "== $step ==" | tee -a "$P1O_LOG"
  note_status "$step" "start"
  if have_sums "$out"; then
    echo "skip $step: $out/SHA256SUMS exists" | tee -a "$P1O_LOG"
    note_status "$step" "skip"
    PRODUCED+=("$out")
    return 0
  fi
  "$@" >>"$P1O_LOG" 2>&1
  local code=$?
  if [[ "$code" -ne 0 ]]; then
    note_fail "$step"
    return 0
  fi
  if [[ -d "$out" ]]; then
    PRODUCED+=("$out")
    if [[ ! -f "$out/SHA256SUMS" ]]; then
      (cd "$out" && find . -type f ! -name SHA256SUMS -print0 \
        | sort -z \
        | xargs -0 sha256sum >SHA256SUMS) >>"$P1O_LOG" 2>&1 || true
    fi
  fi
  note_status "$step" "ok"
}

if [[ ! -d store/exec_status_v3 ]]; then
  echo "== gen exec_status_v3 ==" | tee -a "$P1O_LOG"
  uv run rc gen exec-status \
    --config configs/gen/exec_status_v3_t0t3.yaml \
    --set v3 --n-per-tier 80 --seed 401 \
    --out store/exec_status_v3 >>"$P1O_LOG" 2>&1 || note_fail "exec_status_v3_gen"
fi

uv run rc phase1 plan L1 >>"$P1O_LOG" 2>&1 || true
uv run rc phase1 plan W1 >>"$P1O_LOG" 2>&1 || true
uv run rc phase1 plan R1 >>"$P1O_LOG" 2>&1 || true

run_step l1 "$L1_OUT" \
  uv run rc phase1 l1 --config "$CFG" --device "$DEVICE" --resume --out "$L1_OUT"

# W1 is CPU-only; uses L1 fetch heads when present.
FETCH_ARG=()
if [[ -f "$L1_OUT/cpu_smoke/fetch_heads.json" ]]; then
  FETCH_ARG=(--fetch-heads "$L1_OUT/cpu_smoke/fetch_heads.json")
elif [[ -f "$L1_OUT/fetch_heads.json" ]]; then
  FETCH_ARG=(--fetch-heads "$L1_OUT/fetch_heads.json")
fi

run_step w1 "$W1_OUT" \
  uv run rc phase1 w1 --config "$CFG" --resume --out "$W1_OUT" "${FETCH_ARG[@]+"${FETCH_ARG[@]}"}"

run_step r1_olmo "$R1_OUT" \
  uv run rc phase1 r1 --config "$CFG" --models olmo --device "$DEVICE" --resume --out "$R1_OUT"

TAR_LIST=()
for d in "${PRODUCED[@]+"${PRODUCED[@]}"}"; do
  [[ -d "$d" ]] && TAR_LIST+=("$d")
done
TAR_LIST+=("$P1O_LOG" "$STATUS")
echo "== tar ${TAR_OUT} ==" | tee -a "$P1O_LOG"
tar -czf "$TAR_OUT" \
  --exclude='**/cache/**' \
  --exclude='**/*.safetensors' \
  --exclude='**/checkpoints/**' \
  "${TAR_LIST[@]}" >>"$P1O_LOG" 2>&1 || note_fail "tar"

if [[ "${#FAILED[@]}" -eq 0 ]]; then
  printf 'OK %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"$END_FLAG"
else
  printf 'FAIL %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"$END_FLAG"
  printf '%s\n' "${FAILED[@]}" >>"$END_FLAG"
fi
note_status "END" "$(head -n1 "$END_FLAG")"
echo "phase1_olmo finished: $(cat "$END_FLAG")" | tee -a "$P1O_LOG"
