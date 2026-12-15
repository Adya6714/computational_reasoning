#!/usr/bin/env bash
# Remote S1 production worker (JarvisLabs tmux). Uploaded by launch_phase2_s1_jarvis.sh.
# Project venv only. Offline weights. Durable outputs under P1_OUT (/home), not /tmp-only.
set -euo pipefail

REPO="${P1_REPO:-/home/cr_a}"
PYTHON="${P1_PYTHON:-/home/cr_a/.venv/bin/python}"
OUT="${P1_OUT:-/home/cr_a/phase2_s1/runs/pilot}"
TMP="${P1_TMP:-/tmp/phase2_s1}"
HF_CACHE="${P1_HF_CACHE:-/home/.cache/huggingface/hub}"
MANIFEST_REL="${MANIFEST_REL:-manifest.json}"
CHECKPOINTS="${CHECKPOINTS:-SFT,DPO,RLVR,final}"
BUDGET="${BUDGET_RUPEES:-40}"
DESIGN="${DESIGN:-pilot}"
EXPECTED_CACHE_ENTRIES="${EXPECTED_CACHE_ENTRIES:-72}"
PILOT_HOME_FLOOR_BYTES="${PILOT_HOME_FLOOR_BYTES:-$((1 * 1024 * 1024 * 1024))}"
PILOT_CACHE_SAFETY_MARGIN_BYTES="${PILOT_CACHE_SAFETY_MARGIN_BYTES:-$((256 * 1024 * 1024))}"
if [[ -z "${MIN_REMOTE_HOME_FREE_BYTES:-}" ]]; then
  if [[ "${DESIGN:-pilot}" == "pilot" ]]; then
    MIN_REMOTE_HOME_FREE_BYTES="${PILOT_HOME_FLOOR_BYTES}"
  else
    MIN_REMOTE_HOME_FREE_BYTES=$((5 * 1024 * 1024 * 1024))
  fi
fi
STATE="${OUT}/STATE"
LOG="${TMP}/logs"

if [[ ! -x "$PYTHON" ]]; then
  echo "error: project python missing: $PYTHON" >&2
  exit 1
fi

mkdir -p "$OUT" "$STATE" "$LOG" "$TMP"
cd "$REPO"

export HF_HOME="${HF_CACHE%/hub}"
export TRANSFORMERS_CACHE="$HF_CACHE"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TMPDIR="$TMP"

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

# Contamination: do not overwrite a finished scientific run in this OUT dir.
if [[ -f "$STATE/READY" && "${ALLOW_OVERWRITE_READY:-0}" != "1" ]]; then
  fail "refusing to overwrite finished run at $OUT (STATE/READY exists); use unique RUN_ID"
fi

mark "deps"
"$PYTHON" - <<PY || fail "dependency / disk preflight failed"
import importlib, shutil, sys
from pathlib import Path
print("interpreter", sys.executable)
missing = []
for name in ("zstandard", "typer", "pandas", "numpy", "yaml", "torch", "transformers", "sklearn"):
    try:
        importlib.import_module(name)
    except Exception as exc:
        missing.append(f"{name}: {exc}")
if missing:
    raise SystemExit("; ".join(missing))
from rc.exp.phase2.storage_estimate import pilot_home_free_requirement
req = pilot_home_free_requirement(
    safety_margin_bytes=int("${PILOT_CACHE_SAFETY_MARGIN_BYTES}"),
    absolute_floor_bytes=int("${PILOT_HOME_FLOOR_BYTES}"),
)
# Env override wins if larger; never below computed requirement for pilot.
need_home = max(int("${MIN_REMOTE_HOME_FREE_BYTES}"), int(req["required_home_free_bytes"]) if "${DESIGN}" == "pilot" else int("${MIN_REMOTE_HOME_FREE_BYTES}"))
print("cache_bytes_estimate", req["cache_bytes_estimate"])
print("safety_margin_bytes", req["safety_margin_bytes"])
print("required_home_free_bytes", need_home)
print("durable_root", req["durable_root"], "temporary_root", req["temporary_root"])
for label, path, need in (
    ("/tmp", Path("/tmp"), 2 * 1024**3),
    ("/home", Path("/home"), need_home),
):
    free = shutil.disk_usage(path).free
    print(label, "free_bytes", free, "need", need)
    if free < need:
        raise SystemExit(f"{label} free disk too low: {free} < {need}")
print("deps OK")
PY
mark "deps.done"

MANIFEST="$OUT/$MANIFEST_REL"
[[ -f "$MANIFEST" ]] || fail "missing manifest $MANIFEST"

mark "offline_all_checkpoints"
"$PYTHON" -m rc phase2 s1-preflight-checkpoints \
  --checkpoints "$CHECKPOINTS" \
  --manifest "$MANIFEST" \
  --out "$OUT/preflight_checkpoints.json" \
  || fail "all-checkpoint offline preflight failed"
mark "offline_all_checkpoints.done"

if [[ -f "$OUT/global_deadline.json" ]]; then
  "$PYTHON" - <<PY || fail "past inference deadline before extract"
import json, time
d = json.load(open("$OUT/global_deadline.json"))
remain = d["inference_deadline_unix"] - time.time()
print("inference_remaining_s", int(remain))
print("planning_rate", d.get("rupees_per_hour_planning_conservative") or d.get("rupees_per_hour_gst_inclusive"))
print("storage_rupees_est", d.get("storage_rupees_est"))
print("provisioning_rupees_est", d.get("provisioning_rupees_est"))
if remain < 60:
    raise SystemExit("inference deadline exhausted")
PY
fi

mark "extract"
"$PYTHON" -m rc phase2 s1-production-extract \
  --manifest "$MANIFEST" \
  --out "$OUT" \
  --device cuda \
  --design "$DESIGN" \
  --checkpoints "$CHECKPOINTS" \
  --budget-rupees "$BUDGET" \
  --deadline "$OUT/global_deadline.json" \
  --resume || fail "s1-production-extract failed"
mark "extract.done"

mark "probe_plumbing"
"$PYTHON" -m rc phase2 s1-probe-plumbing \
  --run-dir "$OUT" \
  --manifest "$MANIFEST" \
  --checkpoint SFT \
  --layer 0 \
  --site use \
  || fail "probe plumbing failed"
mark "probe_plumbing.done"

mark "activation_verify"
"$PYTHON" -m rc phase2 s1-verify-activations \
  --run-dir "$OUT" \
  --manifest "$MANIFEST" \
  --checkpoints "$CHECKPOINTS" \
  --expected-entries "$EXPECTED_CACHE_ENTRIES" \
  || fail "activation archive verification failed (need all expected entries)"
mark "activation_verify.done"

mark "archive_verify"
"$PYTHON" -m rc phase2 s1-archive \
  --run-dir "$OUT" \
  --manifest "$MANIFEST" \
  --checkpoints "$CHECKPOINTS" \
  --expected-entries "$EXPECTED_CACHE_ENTRIES" \
  || fail "archive verify failed"
mark "archive_verify.done"

mark "READY"
date -u +%Y-%m-%dT%H:%M:%SZ > "$STATE/READY"
echo "S1 remote run complete" | tee -a "$LOG/runner.log"
