#!/usr/bin/env bash
# Remote P1 Panel B production runner (tmux on JarvisLabs).
# 1000 main pairs, distractors 2-5. Never pooled with Panel A. Pilot never scored.
set -euo pipefail

REPO="${P1_REPO:-/home/cr_a}"
PYTHON="${P1_PYTHON:-/home/cr_a/.venv/bin/python}"
OUT="${P1_OUT:-/tmp/p1_prod_b/runs/p1_panel_b}"
TMP="${P1_TMP:-/tmp/p1_prod_b}"
PANEL="${P1_PANEL:-research/p1/outputs/datasets/panel_b}"
PRED="${P1_PRED:-research/p1/outputs/predictors}"
HF_CACHE="${P1_HF_CACHE:-/home/.cache/huggingface/hub}"
BUDGET_RUPEES="${BUDGET_RUPEES:-150}"
STATE="${OUT}/STATE"
LOG="${TMP}/logs"

mkdir -p "$OUT" "$STATE" "$LOG" "$TMP"
cd "$REPO"

export HF_HOME="${HF_CACHE%/hub}"
export TRANSFORMERS_CACHE="$HF_CACHE"
export TMPDIR="$TMP"
export RC_P1_REQUIRE_REAL=1
export BUDGET_RUPEES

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
  if ! "$PYTHON" -m rc.exp.phase1.p1_panel_b_cli preflight \
    --panel "$PANEL" --out "$OUT" --predictor-dir "$PRED" \
    --budget-rupees "$BUDGET_RUPEES" \
    2>&1 | tee "$LOG/preflight.log"; then
    fail "preflight failed"
  fi
  mark "preflight.done"
fi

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
if ! "$PYTHON" -m rc.exp.phase1.p1_panel_b_cli run \
  --panel "$PANEL" --out "$OUT" --predictor-dir "$PRED" \
  --stage sft_dpo --require-real --device cuda --tmp-root "$TMP" \
  --budget-rupees "$BUDGET_RUPEES" \
  2>&1 | tee "$LOG/sft_dpo.log"; then
  fail "sft_dpo failed"
fi
[[ -f "$OUT/stage_sft_dpo/SFT.jsonl" ]] && mark "sft.done"
[[ -f "$OUT/stage_sft_dpo/DPO.jsonl" ]] && mark "dpo.done"
[[ -f "$OUT/dpo_margins.csv" ]] && mark "margins.done"

mark "lock"
if ! "$PYTHON" -m rc.exp.phase1.p1_panel_b_cli run \
  --panel "$PANEL" --out "$OUT" --predictor-dir "$PRED" \
  --stage lock_predictions --budget-rupees "$BUDGET_RUPEES" \
  2>&1 | tee "$LOG/lock_predictions.log"; then
  fail "lock_predictions failed"
fi
mark "lock.done"

mark "final"
if ! "$PYTHON" -m rc.exp.phase1.p1_panel_b_cli run \
  --panel "$PANEL" --out "$OUT" --predictor-dir "$PRED" \
  --stage final_score --require-real --device cuda --tmp-root "$TMP" \
  --budget-rupees "$BUDGET_RUPEES" \
  2>&1 | tee "$LOG/final_score.log"; then
  fail "final_score failed"
fi
mark "final.done"

echo "PANEL_B_PRODUCTION_COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee "$STATE/READY" | tee -a "$LOG/runner.log"
echo "READY" > "$STATE/current_stage.txt"
