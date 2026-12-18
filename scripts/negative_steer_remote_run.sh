#!/usr/bin/env bash
# Remote negative-steer runner (tmux on JarvisLabs). Uploaded by launch_negative_steer_jarvis.sh.
set -euo pipefail

REPO="${P1_REPO:-/home/cr_a}"
PYTHON="${P1_PYTHON:-/home/cr_a/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "error: project python missing or not executable: $PYTHON" >&2
  exit 1
fi
# Never fall back to system python3 for project imports.

OUT="${P1_OUT:-/tmp/negative_steer/runs/negative_steer}"
TMP="${P1_TMP:-/tmp/negative_steer}"
HF_CACHE="${P1_HF_CACHE:-/home/.cache/huggingface/hub}"
ITEMS="${P1_ITEMS:-store/exec_status_v3}"
STATE="${OUT}/STATE"
LOG="${TMP}/logs"
BUDGET="${BUDGET_RUPEES:-40}"

mkdir -p "$OUT" "$STATE" "$LOG" "$TMP"
cd "$REPO"

export HF_HOME="${HF_CACHE%/hub}"
export TRANSFORMERS_CACHE="$HF_CACHE"
export TMPDIR="$TMP"
export RC_P1_REQUIRE_REAL=1

if [[ -f "$OUT/global_deadline.json" ]]; then
  export RC_P1_SESSION_STARTED_UNIX
  RC_P1_SESSION_STARTED_UNIX="$("$PYTHON" -c "import json; print(json.load(open('$OUT/global_deadline.json'))['started_unix'])")"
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

# Dependency preflight under the project interpreter (fail before model load).
mark "deps"
if ! "$PYTHON" - <<'PY'
import importlib, sys
print("interpreter", sys.executable)
required = ["zstandard", "typer", "pandas", "pyarrow", "numpy", "yaml", "torch", "transformers"]
missing = []
for name in required:
    try:
        importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001
        missing.append(f"{name}: {exc}")
if missing:
    raise SystemExit("dependency preflight failed: " + "; ".join(missing))
print("dependency preflight OK")
PY
then
  fail "dependency preflight failed under $PYTHON"
fi
mark "deps.done"


# Ensure exec_status_v3 exists (deterministic generator; fail closed on error)
if [[ ! -d "$ITEMS" ]]; then
  mark "gen_items"
  if ! "$PYTHON" -m rc gen exec-status \
    --config configs/gen/exec_status_v3_t0t3.yaml \
    --set v3 --n-per-tier 80 \
    --out "$ITEMS" \
    2>&1 | tee "$LOG/gen_items.log"; then
    fail "exec_status_v3 generation failed"
  fi
  mark "gen_items.done"
fi

if [[ -f "$STATE/preflight.done" ]]; then
  echo "skipping preflight (already done)" | tee -a "$LOG/runner.log"
else
  mark "preflight"
  if ! "$PYTHON" -m rc.exp.phase1.negative_steer_cli preflight \
    --out "$OUT" --budget-rupees "$BUDGET" --items "$ITEMS" \
    2>&1 | tee "$LOG/preflight.log"; then
    fail "preflight failed"
  fi
  mark "preflight.done"
fi

"$PYTHON" - "$OUT" <<'PY' || fail "inference deadline already exceeded"
import json, sys, time
from pathlib import Path
p = Path(sys.argv[1]) / "global_deadline.json"
if p.exists():
    d = json.loads(p.read_text())
    if time.time() > float(d["inference_deadline_unix"]):
        sys.exit(1)
PY

mark "compute"
if ! "$PYTHON" -m rc.exp.phase1.negative_steer_cli run \
  --out "$OUT" --require-real --device cuda --resume \
  --budget-rupees "$BUDGET" --items "$ITEMS" --tmp-root "$TMP" \
  2>&1 | tee "$LOG/compute.log"; then
  fail "negative_steer compute failed"
fi
mark "compute.done"

(
  cd "$OUT"
  find . -type f ! -name SHA256SUMS ! -path './STATE/*' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
)

echo "NEGATIVE_STEER_COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee "$STATE/READY" | tee -a "$LOG/runner.log"
echo "READY" > "$STATE/current_stage.txt"
