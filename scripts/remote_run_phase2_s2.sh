#!/usr/bin/env bash
# Remote S2 scientific interchange worker (JarvisLabs tmux).
set -euo pipefail

REPO="${P1_REPO:-/home/cr_a}"
PYTHON="${P1_PYTHON:-/home/cr_a/.venv/bin/python}"
OUT="${P1_OUT:-/home/cr_a/phase2_s2/runs/s2}"
TMP="${P1_TMP:-/tmp/phase2_s2}"
HF_CACHE="${P1_HF_CACHE:-/home/.cache/huggingface/hub}"
CHECKPOINT="${CHECKPOINT:-SFT}"
BUDGET="${BUDGET_RUPEES:-350}"
S1_SEL="${S1_DISCOVERY_SELECTION:-}"
ALLOW_CONF="${ALLOW_CONFIRMATORY:-0}"
N_PAIRS="${N_PAIRS:-40}"
STATE="${OUT}/STATE"
LOG="${TMP}/logs"

[[ -x "$PYTHON" ]] || { echo "error: missing $PYTHON" >&2; exit 1; }
mkdir -p "$OUT" "$STATE" "$LOG" "$TMP"
cd "$REPO"
export HF_HOME="${HF_CACHE%/hub}" TRANSFORMERS_CACHE="$HF_CACHE" TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TMPDIR="$TMP"

mark() { date -u +%Y-%m-%dT%H:%M:%SZ > "$STATE/$1"; echo "$1" > "$STATE/current_stage.txt"; }
fail() { echo "$1" | tee "$STATE/FAILED"; echo FAILED > "$STATE/current_stage.txt"; exit 1; }

mark RUNNING
if [[ -f "$STATE/READY" && "${ALLOW_OVERWRITE_READY:-0}" != "1" ]]; then
  fail "refusing overwrite READY at $OUT"
fi

mark deps
"$PYTHON" - <<'PY' || fail "deps failed"
import importlib, sys
for n in ("torch","transformers","numpy","sklearn"):
    importlib.import_module(n)
print("deps OK", sys.executable)
PY
mark deps.done

CONF_ARGS=()
if [[ "$ALLOW_CONF" == "1" ]]; then
  [[ -n "$S1_SEL" && -f "$S1_SEL" ]] || fail "confirmatory S2 requires S1_DISCOVERY_SELECTION file"
  CONF_ARGS=(--allow-confirmatory --s1-discovery-selection "$S1_SEL")
else
  CONF_ARGS=(--no-allow-confirmatory)
fi

mark s2_science
"$PYTHON" -m rc phase2 s2-science-production \
  --out "$OUT" \
  --checkpoint "$CHECKPOINT" \
  --device cuda \
  --n-pairs "$N_PAIRS" \
  --budget-rupees "$BUDGET" \
  "${CONF_ARGS[@]}" \
  || fail "s2-science-production failed"
mark s2_science.done

mark READY
echo READY > "$STATE/current_stage.txt"
echo "S2 complete at $OUT"
