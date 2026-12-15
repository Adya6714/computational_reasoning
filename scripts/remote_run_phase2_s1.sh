#!/usr/bin/env bash
# Remote S1 production worker (JarvisLabs tmux). Uploaded by launch_phase2_s1_jarvis.sh.
# Project venv only. Offline weights. Durable outputs under P1_OUT (/home), not /tmp-only.
set -euo pipefail

REPO="${P1_REPO:-/home/cr_a}"
PYTHON="${P1_PYTHON:-/home/cr_a/.venv/bin/python}"
OUT="${P1_OUT:-/home/cr_a/phase2_s1/runs/s1}"
TMP="${P1_TMP:-/tmp/phase2_s1}"
HF_CACHE="${P1_HF_CACHE:-/home/.cache/huggingface/hub}"
MANIFEST_REL="${MANIFEST_REL:-manifest.json}"
CHECKPOINTS="${CHECKPOINTS:-SFT,DPO,RLVR,final}"
BUDGET="${BUDGET_RUPEES:-40}"
DESIGN="${DESIGN:-pilot}"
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

mark "deps"
"$PYTHON" - <<'PY' || fail "dependency preflight failed"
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
for label, path in (("/tmp", Path("/tmp")), ("/home", Path("/home"))):
    free = shutil.disk_usage(path).free
    print(label, "free_bytes", free)
    if free < 5 * 1024**3:
        raise SystemExit(f"{label} free disk too low: {free}")
print("deps OK")
PY
mark "deps.done"

mark "offline_snapshot"
"$PYTHON" - <<'PY' || fail "offline snapshot / tokenizer / arch check failed"
from rc.exp.phase2.checkpoints import CHECKPOINT_PINS, assert_pins_match_backend
from rc.exp.phase1.snapshot_resolve import resolve_model_yaml_snapshot
from transformers import AutoConfig, AutoTokenizer

pins = assert_pins_match_backend()
print("pins", pins)
spec = CHECKPOINT_PINS["SFT"]
snap = resolve_model_yaml_snapshot(spec["model"], allow_download=False)
tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
cfg = AutoConfig.from_pretrained(str(snap), local_files_only=True)
assert tok is not None and int(cfg.num_hidden_layers) >= 1 and int(cfg.hidden_size) >= 1
print("snapshot_ok", snap, "layers", cfg.num_hidden_layers, "d", cfg.hidden_size)
PY
mark "offline_snapshot.done"

if [[ -f "$OUT/global_deadline.json" ]]; then
  "$PYTHON" - <<PY || fail "past inference deadline"
import json, time
d = json.load(open("$OUT/global_deadline.json"))
remain = d["inference_deadline_unix"] - time.time()
print("inference_remaining_s", int(remain))
if remain < 60:
    raise SystemExit("inference deadline exhausted")
PY
fi

MANIFEST="$OUT/$MANIFEST_REL"
[[ -f "$MANIFEST" ]] || fail "missing manifest $MANIFEST"

mark "extract"
"$PYTHON" -m rc phase2 s1-production-extract \
  --manifest "$MANIFEST" \
  --out "$OUT" \
  --device cuda \
  --design "$DESIGN" \
  --checkpoints "$CHECKPOINTS" \
  --budget-rupees "$BUDGET" \
  --resume || fail "s1-production-extract failed"
mark "extract.done"

mark "archive_verify"
"$PYTHON" -m rc phase2 s1-archive --run-dir "$OUT" || fail "archive verify failed"
mark "archive_verify.done"

mark "READY"
date -u +%Y-%m-%dT%H:%M:%SZ > "$STATE/READY"
echo "S1 remote run complete" | tee -a "$LOG/runner.log"
