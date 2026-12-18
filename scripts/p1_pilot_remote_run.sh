#!/usr/bin/env bash
# Remote P1 pilot runner (executed inside tmux on JarvisLabs).
# Uploaded by scripts/launch_p1_pilot_jarvis.sh - avoid nesting this in ssh/jl quoting.
set -euo pipefail

REPO="${P1_REPO:-/home/cr_a}"
PYTHON="${P1_PYTHON:-/home/cr_a/.venv/bin/python}"
OUT="${P1_OUT:-/tmp/p1_pilot/runs/p1_pilot_a}"
TMP="${P1_TMP:-/tmp/p1_pilot}"
PANEL="${P1_PANEL:-research/p1/outputs/datasets/panel_a}"
PRED="${P1_PRED:-research/p1/outputs/predictors}"
HF_CACHE="${P1_HF_CACHE:-/home/.cache/huggingface/hub}"
STATE="${OUT}/STATE"
LOG="${TMP}/logs"

mkdir -p "$OUT" "$STATE" "$LOG" "$TMP"
cd "$REPO"

export HF_HOME="${HF_CACHE%/hub}"
export TRANSFORMERS_CACHE="$HF_CACHE"
export TMPDIR="$TMP"
export RC_P1_REQUIRE_REAL=1
# Preserve absolute session clock written by the Mac launcher (if present).
if [[ -f "$OUT/global_deadline.json" ]]; then
  export RC_P1_SESSION_STARTED_UNIX
  RC_P1_SESSION_STARTED_UNIX="$(python3 -c "import json; print(json.load(open('$OUT/global_deadline.json'))['started_unix'])")"
fi

mark() {
  local name="$1"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$STATE/${name}"
  echo "$name" > "$STATE/current_stage.txt"
  echo "[$(date -u +%H:%M:%SZ)] marker $name" | tee -a "$LOG/runner.log"
}

fail() {
  local msg="$1"
  echo "$msg" | tee "$STATE/FAILED" | tee -a "$LOG/runner.log"
  echo "FAILED" > "$STATE/current_stage.txt"
  exit 1
}

mark "RUNNING"

if [[ -f "$STATE/preflight.done" ]]; then
  echo "skipping preflight (already done)" | tee -a "$LOG/runner.log"
else
  mark "preflight"
  if ! "$PYTHON" -m rc.exp.phase1.p1_pilot_cli preflight \
    --panel "$PANEL" --out "$OUT" --predictor-dir "$PRED" \
    2>&1 | tee "$LOG/preflight.log"; then
    fail "preflight failed"
  fi
  mark "preflight.done"
fi

# Refuse new inference if global inference deadline already passed.
"$PYTHON" - "$OUT" <<'PY' || fail "inference deadline already exceeded before sft_dpo"
import json, sys, time
from pathlib import Path
p = Path(sys.argv[1]) / "global_deadline.json"
if p.exists():
    d = json.loads(p.read_text())
    if time.time() > float(d["inference_deadline_unix"]):
        sys.exit(1)
PY

mark "sft"
if ! "$PYTHON" -m rc.exp.phase1.p1_pilot_cli run \
  --panel "$PANEL" --out "$OUT" --predictor-dir "$PRED" \
  --stage sft_dpo --require-real --device cuda --tmp-root "$TMP" \
  2>&1 | tee "$LOG/sft_dpo.log"; then
  fail "sft_dpo failed"
fi
# Split markers for watcher visibility (SFT file exists after stage).
[[ -f "$OUT/stage_sft_dpo/SFT.jsonl" ]] && mark "sft.done"
[[ -f "$OUT/stage_sft_dpo/DPO.jsonl" ]] && mark "dpo.done"
[[ -f "$OUT/dpo_margins.csv" ]] && mark "margins.done"

mark "lock"
if ! "$PYTHON" -m rc.exp.phase1.p1_pilot_cli run \
  --panel "$PANEL" --out "$OUT" --predictor-dir "$PRED" \
  --stage lock_predictions \
  2>&1 | tee "$LOG/lock_predictions.log"; then
  fail "lock_predictions failed"
fi
mark "lock.done"

mark "final"
if ! "$PYTHON" -m rc.exp.phase1.p1_pilot_cli run \
  --panel "$PANEL" --out "$OUT" --predictor-dir "$PRED" \
  --stage final_score --require-real --device cuda --tmp-root "$TMP" \
  2>&1 | tee "$LOG/final_score.log"; then
  fail "final_score failed"
fi
mark "final.done"

# Do NOT start production.
echo "PILOT_COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee "$STATE/READY" | tee -a "$LOG/runner.log"
echo "READY" > "$STATE/current_stage.txt"
