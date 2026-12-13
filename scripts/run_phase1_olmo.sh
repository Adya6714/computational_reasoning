#!/usr/bin/env bash
# Phase 1 Olmo batch (repo at /home/cr_a; Olmo checkpoints likely in HF cache).
#
# Default: l1 → l1n3 → w1 → w1b → r1_olmo → r1nl_olmo
# STEPS order is respected. W1 requires real L1 or L1n3 fetch_heads (never cpu_smoke).
# W1b requires a finished W1 (SHA256SUMS + flagged.json); never consumes stale flags.
#
#   bash scripts/run_phase1_olmo.sh
#   STEPS="l1 l1n3 w1 w1b" bash scripts/run_phase1_olmo.sh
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
STEPS="${STEPS:-l1 l1n3 w1 w1b r1_olmo r1nl_olmo}"

L1_OUT="${L1_OUT:-store/runs/phase1_l1}"
L1N3_OUT="${L1N3_OUT:-store/runs/phase1_l1n3}"
W1_OUT="${W1_OUT:-store/runs/phase1_w1}"
W1B_OUT="${W1B_OUT:-store/runs/phase1_w1b}"
R1_OUT="${R1_OUT:-store/runs/phase1_r1_olmo}"
R1NL_OUT="${R1NL_OUT:-store/runs/phase1_r1nl_olmo}"

FAILED=()
PRODUCED=()

mkdir -p "$(dirname "$P1O_LOG")" "$(dirname "$STATUS")" "$(dirname "$END_FLAG")"
: >"$STATUS"
: >>"$P1O_LOG"
printf 'phase1_olmo start %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$P1O_LOG"
printf 'STEPS=%s\n' "$STEPS" | tee -a "$P1O_LOG"
printf 'running\n' >"$STATUS"
rm -f "$END_FLAG"

# Historical F5 labels: env or portable store path. Never a Mac-only hardcoded CSV.
NEED_F5=0
for _s in $STEPS; do
  case "$_s" in l1|l1n3|w1b) NEED_F5=1 ;; esac
done
if [[ "$NEED_F5" == 1 ]]; then
  if [[ -n "${F5_TRAJECTORIES:-}" && -f "$F5_TRAJECTORIES" ]]; then
    printf 'F5_TRAJECTORIES=%s\n' "$F5_TRAJECTORIES" | tee -a "$P1O_LOG"
  elif [[ -f "$ROOT/store/f5/t_f5_item_trajectories.csv" ]]; then
    export F5_TRAJECTORIES="$ROOT/store/f5/t_f5_item_trajectories.csv"
    printf 'F5_TRAJECTORIES=%s\n' "$F5_TRAJECTORIES" | tee -a "$P1O_LOG"
  else
    echo "FAIL: L1/L1n3/W1b need F5_TRAJECTORIES or store/f5/t_f5_item_trajectories.csv" | tee -a "$P1O_LOG"
    echo "END FAIL missing_f5" >"$END_FLAG"
    exit 1
  fi
fi

echo "== disk /home ==" | tee -a "$P1O_LOG"
df -h /home 2>/dev/null | tee -a "$P1O_LOG" || df -h / | tee -a "$P1O_LOG" || true
echo "== GPU memory ==" | tee -a "$P1O_LOG"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader | tee -a "$P1O_LOG" || true
else
  echo "nvidia-smi not available" | tee -a "$P1O_LOG"
fi

have_sums() {
  [[ -f "$1/SHA256SUMS" ]]
}

want_step() {
  local step="$1"
  for s in $STEPS; do
    [[ "$s" == "$step" ]] && return 0
  done
  return 1
}

result_ok() {
  local step="$1"
  local out="$2"
  local rows="$out/rows.parquet"
  if [[ ! -f "$rows" ]]; then
    echo "FAIL $step: missing $rows" | tee -a "$P1O_LOG"
    return 1
  fi
  if [[ ! -f "$out/SHA256SUMS" ]]; then
    echo "FAIL $step: missing SHA256SUMS (incomplete finish)" | tee -a "$P1O_LOG"
    return 1
  fi
  local n
  n="$(uv run python -c "import pandas as pd; print(len(pd.read_parquet('$rows')))" 2>/dev/null || echo 0)"
  if [[ "${n:-0}" -lt 1 ]]; then
    echo "FAIL $step: empty $rows (n=$n)" | tee -a "$P1O_LOG"
    return 1
  fi
  if [[ "$step" == "l1" || "$step" == "l1n3" ]]; then
    if [[ ! -f "$out/fetch_heads.json" ]]; then
      echo "FAIL $step: missing fetch_heads.json" | tee -a "$P1O_LOG"
      return 1
    fi
    local nh
    nh="$(uv run python -c "import json; d=json.load(open('$out/fetch_heads.json')); print(len(d.get('heads') or []))" 2>/dev/null || echo 0)"
    if [[ "${nh:-0}" -lt 1 ]]; then
      echo "FAIL $step: empty fetch_heads.json" | tee -a "$P1O_LOG"
      return 1
    fi
  fi
  if [[ "$step" == "w1" ]]; then
    if [[ ! -f "$out/flagged.json" ]]; then
      echo "FAIL w1: missing flagged.json" | tee -a "$P1O_LOG"
      return 1
    fi
  fi
  if [[ "$step" == "w1b" ]]; then
    if [[ ! -f "$out/revert_plan.json" ]]; then
      echo "FAIL w1b: missing revert_plan.json" | tee -a "$P1O_LOG"
      return 1
    fi
    if ! uv run python -c "
import json, pandas as pd, sys
plan=json.load(open('$out/revert_plan.json'))
st=plan.get('intervention_status')
if st not in ('ok','no_flags'):
    raise SystemExit(f'bad status {st}')
df=pd.read_parquet('$out/rows.parquet')
if st=='ok':
    rev=df[df.arm=='reverted_to_dpo']
    if rev.empty or rev['log_odds'].isna().any():
        raise SystemExit('invalid reverted measurements')
    if list(plan.get('requested') or []) != list(plan.get('applied') or []):
        raise SystemExit('requested!=applied')
" >>"$P1O_LOG" 2>&1; then
      echo "FAIL w1b: intervention validation failed" | tee -a "$P1O_LOG"
      return 1
    fi
  fi
  echo "result_ok $step rows=$n" | tee -a "$P1O_LOG"
  return 0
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
  if ! want_step "$step"; then
    echo "skip $step: not in STEPS=$STEPS" | tee -a "$P1O_LOG"
    note_status "$step" "skip_steps"
    return 0
  fi
  echo "== $step ==" | tee -a "$P1O_LOG"
  note_status "$step" "start"
  if have_sums "$out"; then
    echo "skip $step: $out/SHA256SUMS exists" | tee -a "$P1O_LOG"
    if ! result_ok "$step" "$out"; then
      note_fail "$step"
      return 0
    fi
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
  if ! result_ok "$step" "$out"; then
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

uv run rc phase1 plan all >>"$P1O_LOG" 2>&1 || true

echo "== preflight olmo snapshots (steps=$STEPS) ==" | tee -a "$P1O_LOG"
if ! uv run rc phase1 preflight olmo --steps "$STEPS" --out store/runs/phase1_preflight_olmo.json >>"$P1O_LOG" 2>&1; then
  echo "FAIL preflight: incomplete or missing Olmo snapshots for STEPS" | tee -a "$P1O_LOG"
  note_fail "preflight"
  printf 'FAIL %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"$END_FLAG"
  printf '%s\n' "${FAILED[@]}" >>"$END_FLAG"
  note_status "END" "$(head -n1 "$END_FLAG")"
  echo "phase1_olmo finished: $(cat "$END_FLAG")" | tee -a "$P1O_LOG"
  exit 0
fi

for step in $STEPS; do
  case "$step" in
    l1)
      run_step l1 "$L1_OUT" \
        uv run rc phase1 l1 --config "$CFG" --device "$DEVICE" --resume --out "$L1_OUT"
      ;;
    l1n3)
      run_step l1n3 "$L1N3_OUT" \
        uv run rc phase1 l1n3 --config "$CFG" --device "$DEVICE" --resume --out "$L1N3_OUT"
      ;;
    w1)
      if ! want_step w1; then
        continue
      fi
      # Real L1 or L1n3 heads only — never cpu_smoke / Qwen G1 fallback.
      FETCH_ARG=()
      if have_sums "$L1_OUT" && [[ -f "$L1_OUT/fetch_heads.json" ]]; then
        FETCH_ARG=(--fetch-heads "$L1_OUT/fetch_heads.json")
      elif have_sums "$L1N3_OUT" && [[ -f "$L1N3_OUT/fetch_heads.json" ]]; then
        FETCH_ARG=(--fetch-heads "$L1N3_OUT/fetch_heads.json")
      else
        echo "FAIL w1: need finished L1 or L1n3 with fetch_heads.json" | tee -a "$P1O_LOG"
        note_fail "w1"
        continue
      fi
      run_step w1 "$W1_OUT" \
        uv run rc phase1 w1 --config "$CFG" --resume --out "$W1_OUT" "${FETCH_ARG[@]}"
      ;;
    w1b)
      if ! want_step w1b; then
        continue
      fi
      if ! have_sums "$W1_OUT" || [[ ! -f "$W1_OUT/flagged.json" ]]; then
        echo "FAIL w1b: requires successful W1 at $W1_OUT (SHA256SUMS+flagged.json)" | tee -a "$P1O_LOG"
        note_fail "w1b"
        continue
      fi
      # Refuse if W1 is in FAILED list this run.
      for f in "${FAILED[@]+"${FAILED[@]}"}"; do
        if [[ "$f" == "w1" ]]; then
          echo "FAIL w1b: W1 failed earlier this run; refusing stale flagged.json" | tee -a "$P1O_LOG"
          note_fail "w1b"
          continue 2
        fi
      done
      run_step w1b "$W1B_OUT" \
        uv run rc phase1 w1b --config "$CFG" --device "$DEVICE" --resume --out "$W1B_OUT" --w1-out "$W1_OUT"
      ;;
    r1_olmo)
      run_step r1_olmo "$R1_OUT" \
        uv run rc phase1 r1 --config "$CFG" --models olmo --device "$DEVICE" --resume --out "$R1_OUT"
      ;;
    r1nl_olmo)
      run_step r1nl_olmo "$R1NL_OUT" \
        uv run rc phase1 r1nl --config "$CFG" --models olmo --device "$DEVICE" --resume --out "$R1NL_OUT"
      ;;
    *)
      echo "FAIL unknown STEPS entry: $step" | tee -a "$P1O_LOG"
      note_fail "$step"
      ;;
  esac
done

# Do NOT archive the live log while redirecting tar stderr into it (tar: file changed as we read it).
TAR_LIST=()
for d in "${PRODUCED[@]+"${PRODUCED[@]}"}"; do
  [[ -d "$d" ]] && TAR_LIST+=("$d")
done
LOG_SNAP="${P1O_LOG}.snapshot"
cp -f "$P1O_LOG" "$LOG_SNAP"
TAR_LIST+=("$LOG_SNAP" "$STATUS")
TAR_DIAG="${TAR_OUT}.tar.log"
echo "== tar ${TAR_OUT} (diag -> ${TAR_DIAG}; log snapshot ${LOG_SNAP}) ==" | tee -a "$P1O_LOG"
set +e
tar -czf "$TAR_OUT" \
  --exclude='**/cache/**' \
  --exclude='**/*.safetensors' \
  --exclude='**/checkpoints/**' \
  "${TAR_LIST[@]}" >"$TAR_DIAG" 2>&1
TAR_RC=$?
set -uo pipefail
cat "$TAR_DIAG" >>"$P1O_LOG" || true
if [[ "$TAR_RC" -ne 0 ]]; then
  echo "FAIL tar: exit=$TAR_RC (see ${TAR_DIAG})" | tee -a "$P1O_LOG"
  note_fail "tar"
fi

if [[ "${#FAILED[@]}" -eq 0 ]]; then
  printf 'OK %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"$END_FLAG"
else
  printf 'FAIL %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"$END_FLAG"
  printf '%s\n' "${FAILED[@]}" >>"$END_FLAG"
fi
note_status "END" "$(head -n1 "$END_FLAG")"
echo "phase1_olmo finished: $(cat "$END_FLAG")" | tee -a "$P1O_LOG"
