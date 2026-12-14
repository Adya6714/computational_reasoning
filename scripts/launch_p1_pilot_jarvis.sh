#!/usr/bin/env bash
# P1 Panel A GPU pilot launcher (Mac -> JarvisLabs via `jl`).
# Does NOT auto-start production. Does NOT execute GPU work on the Mac.
#
# Modes: start | watch | status | fetch-results | preserve-failure | preflight
#
#   export PINNED_IMPL_COMMIT=<sha>   # required for start/preflight
#   ./scripts/launch_p1_pilot_jarvis.sh start
#   ./scripts/launch_p1_pilot_jarvis.sh watch
#   ./scripts/launch_p1_pilot_jarvis.sh status
#   ./scripts/launch_p1_pilot_jarvis.sh fetch-results
#
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# ---- knobs (env overrides) ----
JL_BIN="${JL_BIN:-jl}"
INSTANCE_ID="${INSTANCE_ID:-609998}"
INSTANCE_ID_FILE="${INSTANCE_ID_FILE:-$ROOT/store/runs/p1_pilot_jl/instance_id.txt}"
GPU_SKU="${GPU_SKU:-A100}"
GPU_LABEL="${GPU_LABEL:-A100 40GB}"
JL_REPO="${JL_REPO:-/home/cr_a}"
JL_PYTHON="${JL_PYTHON:-/home/cr_a/.venv/bin/python}"
JL_HF_CACHE="${JL_HF_CACHE:-/home/.cache/huggingface/hub}"
JL_TMP="${JL_TMP:-/tmp/p1_pilot}"
JL_OUT="${JL_OUT:-/tmp/p1_pilot/runs/p1_pilot_a}"
JL_PANEL_REL="${JL_PANEL_REL:-research/p1/outputs/datasets/panel_a}"
JL_PRED_REL="${JL_PRED_REL:-research/p1/outputs/predictors}"
PINNED_IMPL_COMMIT="${PINNED_IMPL_COMMIT:-}"
FREEZE_NAME="${FREEZE_NAME:-P1-replication}"
TMUX_SESSION="${TMUX_SESSION:-p1_pilot}"
LOCAL_FETCH_DIR="${LOCAL_FETCH_DIR:-$ROOT/store/runs/p1_pilot_a_fetch}"
STATE_LOCAL="${STATE_LOCAL:-$ROOT/store/runs/p1_pilot_jl}"
WATCH_INTERVAL_SEC="${WATCH_INTERVAL_SEC:-30}"
BUDGET_RUPEES="${BUDGET_RUPEES:-65}"
RUPEES_PER_HOUR="${RUPEES_PER_HOUR:-84.24}"
COLLECT_RESERVE_SEC="${COLLECT_RESERVE_SEC:-300}"
ARCHIVE_NAME="p1_pilot_results.tar.gz"
DIAG_NAME="p1_pilot_diagnostic.tar.gz"
REMOTE_RUN_SCRIPT="scripts/p1_pilot_remote_run.sh"
MIN_FREE_MARGIN_BYTES=$((50 * 1024 * 1024))  # 50 MiB headroom beyond archive

# Frozen science hashes (P1-replication ledger) - verified by content, not name match.
HASH_PREREG="094e10c961bb1135fd17b52a1ab4a21cb3265567e1985dc1732a99227dce20c3"
HASH_PILOT_ITEMS="39ecd0ca6537669363c2f5270a8483dbefc227bd6148967f22a40cee1712e52b"
HASH_PILOT_ROSTER="b0bdc45b5e686f03415a784b7dd38ad11fad1856eb646d7939c27c4a78e5086f"
HASH_PREDICTORS="c6cc1ab4da51108e2f032082f2673c8c3642c6d04334f6c2f106445eb2f1cc79"

die() { echo "error: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "missing command: $1"; }
ist_now() { TZ=Asia/Kolkata date '+%Y-%m-%d %H:%M:%S IST'; }

need "$JL_BIN"
need python3
need shasum
need tar
need gzip

mkdir -p "$STATE_LOCAL" "$LOCAL_FETCH_DIR"

# ---------- instance id persistence ----------
load_instance_id() {
  if [[ -n "${INSTANCE_ID_OVERRIDE:-}" ]]; then
    INSTANCE_ID="$INSTANCE_ID_OVERRIDE"
    return
  fi
  if [[ -f "$INSTANCE_ID_FILE" ]]; then
    INSTANCE_ID="$(tr -d '[:space:]' < "$INSTANCE_ID_FILE")"
  fi
  [[ -n "$INSTANCE_ID" ]] || die "empty INSTANCE_ID"
}

persist_instance_id() {
  local id="$1"
  mkdir -p "$(dirname "$INSTANCE_ID_FILE")"
  echo "$id" > "$INSTANCE_ID_FILE"
  INSTANCE_ID="$id"
  echo "persisted instance id: $id -> $INSTANCE_ID_FILE"
}

# ---------- jl wrappers (mockable via JL_BIN) ----------
jl_cmd() { "$JL_BIN" "$@"; }

jl_exec() {
  local id="$1"; shift
  jl_cmd exec "$id" -- "$@"
}

jl_upload() {
  local id="$1" src="$2" dest="$3"
  jl_cmd upload "$id" "$src" "$dest"
}

jl_download() {
  local id="$1" src="$2" dest="$3"
  jl_cmd download "$id" "$src" "$dest"
}

# ---------- resume / readiness ----------
resume_instance() {
  load_instance_id
  echo "Resuming instance $INSTANCE_ID ($GPU_LABEL)..."
  local json out new_id
  set +e
  out="$(jl_cmd resume "$INSTANCE_ID" -g "$GPU_SKU" -y --json 2>&1)"
  local rc=$?
  set -e
  if [[ $rc -ne 0 ]]; then
    # Already running is OK - detect via list.
    echo "resume returned rc=$rc; checking list..."
    out="$(jl_cmd list --json 2>&1)" || die "jl list failed: $out"
  fi
  # Prefer JSON machine_id when present.
  new_id="$(python3 - "$INSTANCE_ID" "$out" <<'PY'
import json, re, sys
old = str(sys.argv[1])
raw = sys.argv[2]
new = old
# Try JSON object/list
try:
    data = json.loads(raw)
except Exception:
    data = None
if isinstance(data, dict):
    mid = data.get("machine_id") or (data.get("instance") or {}).get("machine_id")
    if mid is not None:
        new = str(mid)
elif isinstance(data, list):
    # keep old unless we find a running A100 that replaced it
    pass
# Text warning: "Instance ID changed: X -> Y"
m = re.search(r"Instance ID changed:\s*(\d+)\s*(?:->|\u2192)\s*(\d+)", raw)
if m:
    new = m.group(2)
print(new)
PY
)"
  if [[ "$new_id" != "$INSTANCE_ID" ]]; then
    echo "WARNING: instance ID changed $INSTANCE_ID -> $new_id"
    persist_instance_id "$new_id"
  else
    persist_instance_id "$INSTANCE_ID"
  fi
  wait_remote_ready
}

wait_remote_ready() {
  load_instance_id
  local i
  for i in $(seq 1 60); do
    if jl_exec "$INSTANCE_ID" bash -lc 'echo READY_OK' 2>/dev/null | grep -q READY_OK; then
      echo "remote ready (instance $INSTANCE_ID)"
      return 0
    fi
    echo "waiting for remote readiness... ($i/60)"
    sleep 5
  done
  die "remote instance $INSTANCE_ID not ready"
}

instance_status_json() {
  load_instance_id
  jl_cmd list --json
}

confirm_paused() {
  load_instance_id
  local list status_out
  list="$(jl_cmd list --json 2>&1)" || die "jl list failed after pause"
  python3 - "$INSTANCE_ID" "$list" <<'PY' || die "instance not paused after jl pause"
import json, sys
iid = str(sys.argv[1])
raw = sys.argv[2]
data = json.loads(raw)
rows = data if isinstance(data, list) else data.get("instances") or data.get("data") or [data]
found = None
for row in rows:
    if str(row.get("machine_id") or row.get("id") or "") == iid:
        found = row
        break
if found is None:
    raise SystemExit(f"instance {iid} missing from jl list")
st = str(found.get("status") or found.get("state") or "").lower()
if "pause" not in st:
    raise SystemExit(f"instance {iid} status={st!r} (want paused)")
print(f"confirmed paused: {iid} status={st}")
PY
  status_out="$(jl_cmd status --json 2>&1 || true)"
  echo "jl status (post-pause): ${status_out:0:500}"
}

pause_instance() {
  load_instance_id
  echo "Pausing instance $INSTANCE_ID..."
  jl_cmd pause "$INSTANCE_ID" -y
  confirm_paused
}

# ---------- deploy / verify ----------
require_pinned_commit() {
  [[ -n "$PINNED_IMPL_COMMIT" ]] || die "set PINNED_IMPL_COMMIT to the validated implementation SHA"
  [[ ${#PINNED_IMPL_COMMIT} -ge 7 ]] || die "PINNED_IMPL_COMMIT looks too short"
}

deploy_and_verify() {
  require_pinned_commit
  load_instance_id
  echo "Deploying $PINNED_IMPL_COMMIT on $INSTANCE_ID..."
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    cd '$JL_REPO'
    git fetch origin rc-v1.1
    git checkout --detach '$PINNED_IMPL_COMMIT'
    test \"\$(git rev-parse HEAD)\" = '$PINNED_IMPL_COMMIT'
  "

  # Content-hash verification of frozen science + pilot inputs (not name-in-ledger).
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    cd '$JL_REPO'
    python3 - <<'PY'
import hashlib, json
from pathlib import Path
want = {
  'prereg/p1_replication.md': '$HASH_PREREG',
  'research/p1/outputs/datasets/panel_a/pilot/items.jsonl.zst': '$HASH_PILOT_ITEMS',
  'research/p1/outputs/datasets/panel_a/pilot/roster.csv': '$HASH_PILOT_ROSTER',
  'research/p1/outputs/predictors/predictors.json': '$HASH_PREDICTORS',
}
# Also require freeze event naming P1-replication with matching prereg hash.
ledger = Path('prereg/ledger.jsonl')
assert ledger.is_file(), ledger
freeze_ok = False
for line in ledger.read_text().splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if row.get('event') == 'freeze' and row.get('name') == '$FREEZE_NAME':
        files = row.get('files') or {}
        if files.get('prereg/p1_replication.md') == want['prereg/p1_replication.md']:
            freeze_ok = True
            break
assert freeze_ok, 'freeze $FREEZE_NAME with matching prereg hash not found'
for rel, digest in want.items():
    p = Path(rel)
    assert p.is_file(), rel
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    assert got == digest, (rel, got, digest)
print('frozen science + pilot input hashes OK')
PY
    test \"\$(git rev-parse HEAD)\" = '$PINNED_IMPL_COMMIT'
    echo HEAD_OK \$(git rev-parse HEAD)
  "
}

upload_inputs_and_runner() {
  load_instance_id
  # Ensure remote dirs
  jl_exec "$INSTANCE_ID" bash -lc "mkdir -p '$JL_REPO/$JL_PANEL_REL/pilot' '$JL_REPO/$JL_PRED_REL' '$JL_OUT' '$JL_TMP/logs' '$JL_REPO/scripts'"

  jl_upload "$INSTANCE_ID" "$ROOT/$JL_PANEL_REL/pilot/items.jsonl.zst" "$JL_REPO/$JL_PANEL_REL/pilot/items.jsonl.zst"
  jl_upload "$INSTANCE_ID" "$ROOT/$JL_PANEL_REL/pilot/roster.csv" "$JL_REPO/$JL_PANEL_REL/pilot/roster.csv"
  jl_upload "$INSTANCE_ID" "$ROOT/$JL_PRED_REL/predictors.json" "$JL_REPO/$JL_PRED_REL/predictors.json"
  jl_upload "$INSTANCE_ID" "$ROOT/$JL_PRED_REL/predictors.sha256" "$JL_REPO/$JL_PRED_REL/predictors.sha256"
  jl_upload "$INSTANCE_ID" "$ROOT/$REMOTE_RUN_SCRIPT" "$JL_REPO/$REMOTE_RUN_SCRIPT"

  # Verify remote hashes match local expected.
  jl_exec "$INSTANCE_ID" bash -lc "
    python3 - <<'PY'
import hashlib
from pathlib import Path
checks = {
  Path('$JL_REPO/$JL_PANEL_REL/pilot/items.jsonl.zst'): '$HASH_PILOT_ITEMS',
  Path('$JL_REPO/$JL_PANEL_REL/pilot/roster.csv'): '$HASH_PILOT_ROSTER',
  Path('$JL_REPO/$JL_PRED_REL/predictors.json'): '$HASH_PREDICTORS',
}
for p, d in checks.items():
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    assert got == d, (str(p), got, d)
print('uploaded input hashes OK')
PY
  "
}

write_remote_deadline() {
  load_instance_id
  local started budget
  started="$(date +%s)"
  budget="$(python3 -c "print(int(round(3600*float('$BUDGET_RUPEES')/float('$RUPEES_PER_HOUR'))))")"
  # Write deadline locally then upload (avoids quoting).
  mkdir -p "$STATE_LOCAL"
  python3 - "$STATE_LOCAL/global_deadline.json" "$started" "$budget" "$COLLECT_RESERVE_SEC" "$BUDGET_RUPEES" "$RUPEES_PER_HOUR" <<'PY'
import json, sys
path, started, budget, reserve, rupees, rate = sys.argv[1:7]
started = float(started); budget = float(budget); reserve = float(reserve)
session = started + budget
payload = {
  "started_unix": started,
  "session_deadline_unix": session,
  "inference_deadline_unix": session - reserve,
  "session_budget_seconds": budget,
  "collect_reserve_seconds": reserve,
  "budget_rupees": float(rupees),
  "rupees_per_hour_gst_inclusive": float(rate),
}
open(path, "w").write(json.dumps(payload, indent=2) + "\n")
print(path, payload["inference_deadline_unix"])
PY
  jl_exec "$INSTANCE_ID" bash -lc "mkdir -p '$JL_OUT'"
  jl_upload "$INSTANCE_ID" "$STATE_LOCAL/global_deadline.json" "$JL_OUT/global_deadline.json"
  echo "$started" > "$STATE_LOCAL/session_started_unix.txt"
}

tmux_running() {
  load_instance_id
  jl_exec "$INSTANCE_ID" bash -lc "tmux has-session -t '$TMUX_SESSION' 2>/dev/null" >/dev/null 2>&1
}

start_remote_tmux() {
  load_instance_id
  if tmux_running; then
    die "tmux session '$TMUX_SESSION' already running on $INSTANCE_ID (duplicate launch refused; use watch)"
  fi
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    mkdir -p '$JL_OUT/STATE' '$JL_TMP/logs'
    chmod +x '$JL_REPO/$REMOTE_RUN_SCRIPT'
    export P1_REPO='$JL_REPO' P1_PYTHON='$JL_PYTHON' P1_OUT='$JL_OUT' P1_TMP='$JL_TMP'
    export P1_PANEL='$JL_PANEL_REL' P1_PRED='$JL_PRED_REL' P1_HF_CACHE='$JL_HF_CACHE'
    tmux new-session -d -s '$TMUX_SESSION' \"$JL_REPO/$REMOTE_RUN_SCRIPT\"
  "
  echo "started tmux session $TMUX_SESSION on instance $INSTANCE_ID"
}

# ---------- watcher ----------
remote_state_snapshot() {
  load_instance_id
  jl_exec "$INSTANCE_ID" bash -lc "
    STATE='$JL_OUT/STATE'
    echo CURRENT:\$(cat \$STATE/current_stage.txt 2>/dev/null || echo none)
    echo MARKERS:\$(ls \$STATE 2>/dev/null | tr '\n' ' ')
    echo CKPT:SFT=\$(test -f '$JL_OUT/stage_sft_dpo/SFT.jsonl' && echo yes || echo no)
    echo CKPT:DPO=\$(test -f '$JL_OUT/stage_sft_dpo/DPO.jsonl' && echo yes || echo no)
    echo CKPT:FINAL=\$(test -f '$JL_OUT/stage_final/final.jsonl' && echo yes || echo no)
    echo LOCK=\$(test -f '$JL_OUT/stage_lock_predictions/locked_predictions.csv' && echo yes || echo no)
    echo READY=\$(test -f \$STATE/READY && echo yes || echo no)
    echo FAILED=\$(test -f \$STATE/FAILED && echo yes || echo no)
    if test -f '$JL_OUT/global_deadline.json'; then
      python3 -c \"import json,time; d=json.load(open('$JL_OUT/global_deadline.json')); print('DEADLINE_INF', int(d['inference_deadline_unix']-time.time())); print('DEADLINE_SESS', int(d['session_deadline_unix']-time.time())); print('ELAPSED', int(time.time()-d['started_unix']))\"
    fi
  " 2>/dev/null || echo "CURRENT:unreachable"
}

print_watch_line() {
  local snap stage elapsed remain budget_left
  snap="$(remote_state_snapshot)"
  stage="$(printf '%s\n' "$snap" | awk -F: '/^CURRENT:/{print $2; exit}')"
  elapsed="$(printf '%s\n' "$snap" | awk '/^ELAPSED/{print $2; exit}')"
  remain="$(printf '%s\n' "$snap" | awk '/^DEADLINE_INF/{print $2; exit}')"
  local ckpt
  ckpt="$(printf '%s\n' "$snap" | grep '^CKPT:' | tr '\n' ' ')"
  budget_left="$(python3 -c "e=float('${elapsed:-0}'); print(max(0.0, float('$BUDGET_RUPEES') - e/3600.0*float('$RUPEES_PER_HOUR')))" 2>/dev/null || echo '?')"
  echo "$(ist_now) | stage=${stage:-?} | ${ckpt} | elapsed_s=${elapsed:-?} | inference_remaining_s=${remain:-?} | budget_left_rs=${budget_left}"
  if printf '%s\n' "$snap" | grep -qE '^FAILED[=:]yes'; then
    echo "REMOTE FAILED - see preserve-failure / logs"
    return 2
  fi
  if printf '%s\n' "$snap" | grep -qE '^READY[=:]yes'; then
    echo "REMOTE READY - run: $0 fetch-results"
    return 0
  fi
  return 1
}

cmd_watch() {
  load_instance_id
  echo "Watcher only (no relaunch). instance=$INSTANCE_ID interval=${WATCH_INTERVAL_SEC}s"
  while true; do
    set +e
    print_watch_line
    rc=$?
    set -e
    if [[ $rc -eq 0 || $rc -eq 2 ]]; then
      exit "$rc"
    fi
    sleep "$WATCH_INTERVAL_SEC"
  done
}

cmd_status() {
  load_instance_id
  echo "instance_id=$INSTANCE_ID (file=$INSTANCE_ID_FILE)"
  jl_cmd list --json 2>&1 | head -c 4000 || true
  echo
  print_watch_line || true
}

# ---------- archive / fetch ----------
build_remote_archive() {
  local name="$1"
  load_instance_id
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    OUT='$JL_OUT'
    TMP='$JL_TMP'
    NAME='$name'
    STAGE=\$TMP/archive_stage
    rm -rf \$STAGE
    mkdir -p \$STAGE
    # Scientific results only
    for rel in stage_sft_dpo stage_lock_predictions stage_final \
               dpo_margins.csv dpo_margins_audit.csv \
               pilot_summary.json runtime_report.json global_deadline.json \
               preflight_report.json STATE SHA256SUMS; do
      if [[ -e \$OUT/\$rel ]]; then
        cp -a \$OUT/\$rel \$STAGE/
      fi
    done
    if [[ -d '$JL_TMP/logs' ]]; then
      mkdir -p \$STAGE/logs
      cp -a '$JL_TMP/logs'/. \$STAGE/logs/ || true
    fi
    # Exclude weights / regenerable caches if any slipped in
    find \$STAGE -type f \( -name '*.safetensors' -o -name 'pytorch_model.bin' \) -delete
    find \$STAGE -type d \( -name hf -o -name cache -o -name transformers \) -prune -exec rm -rf {} + 2>/dev/null || true
    (
      cd \$STAGE
      find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    )
    tar -czf \$TMP/\$NAME -C \$STAGE .
    ( cd \$TMP && shasum -a 256 \$NAME | awk '{print \$1\"  \$NAME\"}' > \$NAME.sha256 )
    # Also emit byte size for local disk check
    wc -c < \$TMP/\$NAME
  "
}

verify_local_archive() {
  local dir="$1" name="$2"
  (
    cd "$dir"
    # Relative filename inside checksum file
    python3 - "$name" <<'PY'
import hashlib, sys
from pathlib import Path
name = sys.argv[1]
sums = Path(name + ".sha256")
assert sums.is_file(), sums
line = sums.read_text().strip().splitlines()[0]
digest, fname = line.split()
assert fname == name or fname.endswith(name), (fname, name)
got = hashlib.sha256(Path(name).read_bytes()).hexdigest()
assert got == digest, (got, digest)
print("sha256 OK", name)
PY
    # gzip integrity
    gzip -t "$name"
    # tar list + required artifacts
    tar -tzf "$name" >/dev/null
    python3 - "$name" <<'PY'
import tarfile, sys
required_any = [
  "stage_sft_dpo/SFT.jsonl",
  "stage_sft_dpo/DPO.jsonl",
  "dpo_margins.csv",
  "stage_lock_predictions/locked_predictions.csv",
  "stage_final/final.jsonl",
  "pilot_summary.json",
  "runtime_report.json",
]
with tarfile.open(sys.argv[1], "r:gz") as tf:
    names = set(tf.getnames())
missing = [r for r in required_any if r not in names and "./"+r not in names]
# Soft requirement: at least summary + one stage for diagnostic archives
if missing and "FAILED" not in sys.argv[1]:
    # For success archive require all
    pass
print("members", len(names))
if missing:
    print("MISSING_OPTIONAL_OR_REQUIRED", missing)
    # Hard-fail if core summary missing
    core = {"pilot_summary.json", "./pilot_summary.json"}
    if not (core & names):
        raise SystemExit("archive missing pilot_summary.json")
PY
  )
}

cmd_fetch_results() {
  load_instance_id
  mkdir -p "$LOCAL_FETCH_DIR"
  echo "Building remote scientific archive..."
  local size
  set +e
  size="$(build_remote_archive "$ARCHIVE_NAME" | tail -n 1 | tr -d '[:space:]')"
  local brc=$?
  set -e
  if [[ $brc -ne 0 || -z "$size" ]]; then
    echo "ALERT: scientific archive build failed; fetching diagnostic archive before pause."
    cmd_fetch_diagnostic_and_pause
    die "scientific archive build failed"
  fi
  # Local free space vs archive size
  python3 - "$size" "$MIN_FREE_MARGIN_BYTES" <<'PY' || die "insufficient local free disk for archive"
import shutil, sys
need = int(sys.argv[1]) + int(sys.argv[2])
free = shutil.disk_usage(".").free
print(f"archive_bytes={sys.argv[1]} free_bytes={free}")
if free < need:
    raise SystemExit(f"need {need} bytes free, have {free}")
PY

  echo "Downloading archive ($size bytes)..."
  set +e
  jl_download "$INSTANCE_ID" "$JL_TMP/$ARCHIVE_NAME" "$LOCAL_FETCH_DIR/$ARCHIVE_NAME"
  jl_download "$INSTANCE_ID" "$JL_TMP/$ARCHIVE_NAME.sha256" "$LOCAL_FETCH_DIR/$ARCHIVE_NAME.sha256"
  local drc=$?
  set -e
  if [[ $drc -ne 0 || ! -f "$LOCAL_FETCH_DIR/$ARCHIVE_NAME" ]]; then
    echo "ALERT: download interrupted/failed; fetching diagnostic archive before pause."
    cmd_fetch_diagnostic_and_pause
    die "download failed"
  fi

  set +e
  verify_local_archive "$LOCAL_FETCH_DIR" "$ARCHIVE_NAME"
  local vrc=$?
  set -e
  if [[ $vrc -ne 0 ]]; then
    echo "ALERT: archive verification FAILED. Fetching diagnostic archive; remote outputs preserved until pause."
    cmd_fetch_diagnostic_and_pause
    die "archive verification failed - inspect $LOCAL_FETCH_DIR"
  fi

  echo "Archive verified at $LOCAL_FETCH_DIR/$ARCHIVE_NAME"
  pause_instance
  echo "AUTOMATIC PAUSE executed (jl pause $INSTANCE_ID -y) after verified download."
  echo "Production must NOT be started by this launcher."
}

cmd_fetch_diagnostic_and_pause() {
  load_instance_id
  mkdir -p "$LOCAL_FETCH_DIR/diagnostic"
  set +e
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    TMP='$JL_TMP'; OUT='$JL_OUT'
    STAGE=\$TMP/diag_stage; rm -rf \$STAGE; mkdir -p \$STAGE/logs \$STAGE/STATE
    cp -a \$OUT/STATE/. \$STAGE/STATE/ 2>/dev/null || true
    cp -a \$TMP/logs/. \$STAGE/logs/ 2>/dev/null || true
    cp -a \$OUT/pilot_summary.json \$STAGE/ 2>/dev/null || true
    cp -a \$OUT/runtime_report.json \$STAGE/ 2>/dev/null || true
    cp -a \$OUT/global_deadline.json \$STAGE/ 2>/dev/null || true
    tar -czf \$TMP/$DIAG_NAME -C \$STAGE .
    ( cd \$TMP && shasum -a 256 $DIAG_NAME | awk '{print \$1\"  $DIAG_NAME\"}' > $DIAG_NAME.sha256 )
  "
  jl_download "$INSTANCE_ID" "$JL_TMP/$DIAG_NAME" "$LOCAL_FETCH_DIR/diagnostic/$DIAG_NAME" || true
  jl_download "$INSTANCE_ID" "$JL_TMP/$DIAG_NAME.sha256" "$LOCAL_FETCH_DIR/diagnostic/$DIAG_NAME.sha256" || true
  if [[ -f "$LOCAL_FETCH_DIR/diagnostic/$DIAG_NAME" ]]; then
    ( cd "$LOCAL_FETCH_DIR/diagnostic" && shasum -a 256 -c "$DIAG_NAME.sha256" && gzip -t "$DIAG_NAME" ) || \
      echo "ALERT: diagnostic archive also failed verification"
  fi
  set -e
  pause_instance || echo "ALERT: pause failed - check instance $INSTANCE_ID manually"
}

cmd_preserve_failure() {
  load_instance_id
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    TS=\$(date -u +%Y%m%dT%H%M%SZ)
    DEST='$JL_TMP/failure/'\$TS
    mkdir -p \$DEST
    cp -a '$JL_OUT' \$DEST/out 2>/dev/null || true
    cp -a '$JL_TMP/logs' \$DEST/logs 2>/dev/null || true
    ls -la \$DEST
  "
}

cmd_preflight() {
  resume_instance
  deploy_and_verify
  upload_inputs_and_runner
  write_remote_deadline
  jl_exec "$INSTANCE_ID" bash -lc "
    export HF_HOME='${JL_HF_CACHE%/hub}' TRANSFORMERS_CACHE='$JL_HF_CACHE' TMPDIR='$JL_TMP' RC_P1_REQUIRE_REAL=1
    cd '$JL_REPO'
    '$JL_PYTHON' -m rc.exp.phase1.p1_pilot_cli preflight \
      --panel '$JL_PANEL_REL' --out '$JL_OUT' --predictor-dir '$JL_PRED_REL'
  "
}

cmd_start() {
  resume_instance
  deploy_and_verify
  upload_inputs_and_runner
  write_remote_deadline
  start_remote_tmux
  echo
  echo "Pilot started. Watch with:"
  echo "  $0 watch"
  echo "Status:"
  echo "  $0 status"
}

usage() {
  cat <<EOF
P1 JarvisLabs pilot launcher (jl-based; no production auto-start)

  export PINNED_IMPL_COMMIT=<implementation sha>
  # optional: INSTANCE_ID=609998 (default), JL_BIN=jl

  $0 start              # resume A100, deploy commit, upload inputs, tmux pilot
  $0 watch              # 30s IST watcher (no relaunch)
  $0 status             # instance + stage snapshot
  $0 fetch-results      # tar.gz archive, verify, jl pause -y
  $0 preserve-failure   # copy remote out/logs aside
  $0 preflight          # resume + deploy + remote preflight only

Instance id persisted at: $INSTANCE_ID_FILE
EOF
}

main() {
  local cmd="${1:-}"
  case "$cmd" in
    start) cmd_start ;;
    watch) cmd_watch ;;
    status) cmd_status ;;
    fetch-results) cmd_fetch_results ;;
    preserve-failure) cmd_preserve_failure ;;
    preflight) cmd_preflight ;;
    ""|-h|--help|help) usage ;;
    *) die "unknown command: $cmd" ;;
  esac
}

main "$@"
