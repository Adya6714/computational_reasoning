#!/usr/bin/env bash
# Phase 1 Qwen batch (repo at /home/cr_v3; Qwen3-4B cached).
#
# Default order runs light/control steps before AG/G1b (heavy):
#   g2 → g2n1 → r1_qwen → r1nl_qwen → g1 → g1b → ag
# STEPS env order is respected (run_step only fires when named in STEPS).
#
# Documented batches:
#   STEPS="g2 g2n1 r1_qwen r1nl_qwen"          # cheap controls first
#   STEPS="g1 g1b"                             # mediation
#   STEPS="ag"                                 # AG alone (80GB recommended)
#   bash scripts/run_phase1_qwen.sh            # full default order
#
# Log /home/p1q.log, per-step status in /home/P1Q_STATUS, tar /home/p1q.tar.gz
# (exclude caches; large graphs summarised), then write END to /home/P1Q_END.
#
# Detached worktree note: /home/cr_v3 may be detached — update with
#   git fetch origin && git checkout --detach origin/rc-v1.1
#
# Does not freeze anything. No edits to prereg/ledger.jsonl or decisions/.
# Continue after failures (do not set -e).
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

P1Q_LOG="${P1Q_LOG:-/home/p1q.log}"
STATUS="${STATUS:-/home/P1Q_STATUS}"
TAR_OUT="${TAR_OUT:-/home/p1q.tar.gz}"
END_FLAG="${END_FLAG:-/home/P1Q_END}"
DEVICE="${DEVICE:-cuda}"
CFG="${CFG:-configs/campaigns/phase1_qwen.yaml}"
STEPS="${STEPS:-g2 g2n1 r1_qwen r1nl_qwen g1 g1b ag}"

AG_OUT="${AG_OUT:-store/runs/phase1_ag}"
G1_OUT="${G1_OUT:-store/runs/phase1_g1}"
G1B_OUT="${G1B_OUT:-store/runs/phase1_g1b}"
G2_OUT="${G2_OUT:-store/runs/phase1_g2}"
G2N1_OUT="${G2N1_OUT:-store/runs/phase1_g2n1}"
R1_OUT="${R1_OUT:-store/runs/phase1_r1_qwen}"
R1NL_OUT="${R1NL_OUT:-store/runs/phase1_r1nl_qwen}"

FAILED=()
PRODUCED=()

mkdir -p "$(dirname "$P1Q_LOG")" "$(dirname "$STATUS")" "$(dirname "$END_FLAG")"
: >"$STATUS"
: >>"$P1Q_LOG"
printf 'phase1_qwen start %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$P1Q_LOG"
printf 'STEPS=%s\n' "$STEPS" | tee -a "$P1Q_LOG"
printf 'running\n' >"$STATUS"
# Clear any stale END from a previous incomplete attempt only if we are starting fresh.
rm -f "$END_FLAG"

echo "== disk /home ==" | tee -a "$P1Q_LOG"
df -h /home 2>/dev/null | tee -a "$P1Q_LOG" || df -h / | tee -a "$P1Q_LOG" || true
echo "== GPU memory ==" | tee -a "$P1Q_LOG"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader | tee -a "$P1Q_LOG" || true
else
  echo "nvidia-smi not available" | tee -a "$P1Q_LOG"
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

# Result gate: missing/empty rows.parquet (or AG graphs/index.json) → FAIL.
result_ok() {
  local step="$1"
  local out="$2"
  local rows="$out/rows.parquet"
  if [[ ! -f "$rows" ]]; then
    echo "FAIL $step: missing $rows" | tee -a "$P1Q_LOG"
    return 1
  fi
  if [[ ! -f "$out/SHA256SUMS" ]]; then
    echo "FAIL $step: missing SHA256SUMS (incomplete finish)" | tee -a "$P1Q_LOG"
    return 1
  fi
  local n
  n="$(uv run python -c "import pandas as pd; print(len(pd.read_parquet('$rows')))" 2>/dev/null || echo 0)"
  if [[ "${n:-0}" -lt 1 ]]; then
    echo "FAIL $step: empty $rows (n=$n)" | tee -a "$P1Q_LOG"
    return 1
  fi
  if [[ "$step" == "ag" ]]; then
    if [[ ! -f "$out/graphs/index.json" ]]; then
      echo "FAIL ag: missing graphs/index.json" | tee -a "$P1Q_LOG"
      return 1
    fi
  fi
  echo "result_ok $step rows=$n" | tee -a "$P1Q_LOG"
  return 0
}

note_status() {
  local step="$1"
  local state="$2"
  printf '%s %s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$step" "$state" | tee -a "$STATUS" | tee -a "$P1Q_LOG"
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
    echo "skip $step: not in STEPS=$STEPS" | tee -a "$P1Q_LOG"
    note_status "$step" "skip_steps"
    return 0
  fi
  echo "== $step ==" | tee -a "$P1Q_LOG"
  note_status "$step" "start"
  if have_sums "$out"; then
    echo "skip $step: $out/SHA256SUMS exists" | tee -a "$P1Q_LOG"
    if ! result_ok "$step" "$out"; then
      note_fail "$step"
      return 0
    fi
    note_status "$step" "skip"
    PRODUCED+=("$out")
    return 0
  fi
  # AG: install circuit-tracer pin (transcoders already verified in preflight).
  if [[ "$step" == "ag" ]]; then
    echo "== install circuit-tracer==0.5.5 ==" | tee -a "$P1Q_LOG"
    uv pip install "circuit-tracer==0.5.5" >>"$P1Q_LOG" 2>&1 || {
      echo "FAIL ag: circuit-tracer install failed" | tee -a "$P1Q_LOG"
      note_fail "$step"
      return 0
    }
  fi
  "$@" >>"$P1Q_LOG" 2>&1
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
        | xargs -0 sha256sum >SHA256SUMS) >>"$P1Q_LOG" 2>&1 || true
    fi
  fi
  note_status "$step" "ok"
}

# Ensure exec_status stores exist (generator is CPU).
if [[ ! -d store/exec_status_v3 ]]; then
  echo "== gen exec_status_v3 ==" | tee -a "$P1Q_LOG"
  uv run rc gen exec-status \
    --config configs/gen/exec_status_v3_t0t3.yaml \
    --set v3 --n-per-tier 80 --seed 401 \
    --out store/exec_status_v3 >>"$P1Q_LOG" 2>&1 || note_fail "exec_status_v3_gen"
fi
if [[ ! -d store/exec_status_short ]]; then
  echo "== gen exec_status_short ==" | tee -a "$P1Q_LOG"
  uv run rc gen exec-status \
    --config configs/gen/exec_status.yaml \
    --set short --n-per-tier 80 --seed 401 \
    --out store/exec_status_short >>"$P1Q_LOG" 2>&1 || note_fail "exec_status_short_gen"
fi

# Dry-run plans first (always; cheap).
uv run rc phase1 plan all >>"$P1Q_LOG" 2>&1 || true

# Dependency-aware preflight: only snapshots needed by selected STEPS.
echo "== preflight qwen snapshots (steps=$STEPS) ==" | tee -a "$P1Q_LOG"
if ! uv run rc phase1 preflight qwen --steps "$STEPS" --out store/runs/phase1_preflight_qwen.json >>"$P1Q_LOG" 2>&1; then
  echo "FAIL preflight: incomplete or missing Qwen/transcoder snapshots for STEPS" | tee -a "$P1Q_LOG"
  note_fail "preflight"
  printf 'FAIL %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"$END_FLAG"
  printf '%s\n' "${FAILED[@]}" >>"$END_FLAG"
  note_status "END" "$(head -n1 "$END_FLAG")"
  echo "phase1_qwen finished: $(cat "$END_FLAG")" | tee -a "$P1Q_LOG"
  exit 0
fi

# Execute in STEPS order (default puts G2/R1 before AG/G1b).
for step in $STEPS; do
  case "$step" in
    g2) run_step g2 "$G2_OUT" \
          uv run rc phase1 g2 --config "$CFG" --device "$DEVICE" --resume --out "$G2_OUT" ;;
    g2n1) run_step g2n1 "$G2N1_OUT" \
          uv run rc phase1 g2n1 --config "$CFG" --device "$DEVICE" --resume --out "$G2N1_OUT" ;;
    r1_qwen) run_step r1_qwen "$R1_OUT" \
          uv run rc phase1 r1 --config "$CFG" --models qwen --device "$DEVICE" --resume --out "$R1_OUT" ;;
    r1nl_qwen) run_step r1nl_qwen "$R1NL_OUT" \
          uv run rc phase1 r1nl --config "$CFG" --models qwen --device "$DEVICE" --resume --out "$R1NL_OUT" ;;
    g1) run_step g1 "$G1_OUT" \
          uv run rc phase1 g1 --config "$CFG" --device "$DEVICE" --resume --out "$G1_OUT" ;;
    g1b) run_step g1b "$G1B_OUT" \
          uv run rc phase1 g1b --config "$CFG" --device "$DEVICE" --resume --out "$G1B_OUT" ;;
    ag) run_step ag "$AG_OUT" \
          uv run rc phase1 ag --config "$CFG" --device "$DEVICE" --resume --out "$AG_OUT" ;;
    *)
      echo "FAIL unknown STEPS entry: $step" | tee -a "$P1Q_LOG"
      note_fail "$step"
      ;;
  esac
done

# Tar produced run dirs (exclude HF caches and large raw graph blobs; keep summaries).
# Do NOT archive the live log while redirecting tar stderr into it (tar: file changed as we read it).
TAR_LIST=()
for d in "${PRODUCED[@]+"${PRODUCED[@]}"}"; do
  [[ -d "$d" ]] && TAR_LIST+=("$d")
done
LOG_SNAP="${P1Q_LOG}.snapshot"
cp -f "$P1Q_LOG" "$LOG_SNAP"
TAR_LIST+=("$LOG_SNAP" "$STATUS")
TAR_DIAG="${TAR_OUT}.tar.log"
echo "== tar ${TAR_OUT} (diag -> ${TAR_DIAG}; log snapshot ${LOG_SNAP}) ==" | tee -a "$P1Q_LOG"
set +e
tar -czf "$TAR_OUT" \
  --exclude='**/cache/**' \
  --exclude='**/*.pt' \
  --exclude='**/graphs/*.pt' \
  --exclude='**/transcoders/**' \
  "${TAR_LIST[@]}" >"$TAR_DIAG" 2>&1
TAR_RC=$?
set -uo pipefail
cat "$TAR_DIAG" >>"$P1Q_LOG" || true
if [[ "$TAR_RC" -ne 0 ]]; then
  echo "FAIL tar: exit=$TAR_RC (see ${TAR_DIAG})" | tee -a "$P1Q_LOG"
  note_fail "tar"
fi

# Single end flag — only written here, never mid-run.
if [[ "${#FAILED[@]}" -eq 0 ]]; then
  printf 'OK %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"$END_FLAG"
else
  printf 'FAIL %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"$END_FLAG"
  printf '%s\n' "${FAILED[@]}" >>"$END_FLAG"
fi
note_status "END" "$(head -n1 "$END_FLAG")"
echo "phase1_qwen finished: $(cat "$END_FLAG")" | tee -a "$P1Q_LOG"
