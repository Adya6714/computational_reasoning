# Generic copying control GPU launcher (Mac -> JarvisLabs via `jl`).
# Does NOT auto-start GPU unless PI invokes start / start-and-watch.
# Budget ceiling ₹40. Modes: start-and-watch | start | watch | status | fetch-results | preserve-failure | preflight
#
#   export PINNED_IMPL_COMMIT=<sha>   # required for start / start-and-watch / preflight
#   ./scripts/launch_generic_copying_jarvis.sh start-and-watch
#   ./scripts/launch_generic_copying_jarvis.sh start
#   ./scripts/launch_generic_copying_jarvis.sh watch
#   ./scripts/launch_generic_copying_jarvis.sh status
#   ./scripts/launch_generic_copying_jarvis.sh fetch-results
#
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# ---- knobs (env overrides) ----
JL_BIN="${JL_BIN:-jl}"
INSTANCE_ID="${INSTANCE_ID:-611148}"
INSTANCE_ID_FILE="${INSTANCE_ID_FILE:-$ROOT/store/runs/generic_copying_jl/instance_id.txt}"
GPU_SKU="${GPU_SKU:-A30}"
GPU_LABEL="${GPU_LABEL:-A30 24GB}"
JL_REPO="${JL_REPO:-/home/cr_a}"
JL_PYTHON="${JL_PYTHON:-/home/cr_a/.venv/bin/python}"
JL_HF_CACHE="${JL_HF_CACHE:-/home/.cache/huggingface/hub}"
JL_TMP="${JL_TMP:-/tmp/generic_copying}"
JL_OUT="${JL_OUT:-/tmp/generic_copying/runs/generic_copying}"
JL_PANEL_REL="${JL_PANEL_REL:-research/p1/outputs/datasets/panel_a}"
JL_PRED_REL="${JL_PRED_REL:-research/p1/outputs/predictors}"
PINNED_IMPL_COMMIT="${PINNED_IMPL_COMMIT:-}"
FREEZE_NAME="${FREEZE_NAME:-P1-replication}"
TMUX_SESSION="${TMUX_SESSION:-generic_copying}"
LOCAL_FETCH_DIR="${LOCAL_FETCH_DIR:-$ROOT/store/runs/generic_copying_fetch}"
STATE_LOCAL="${STATE_LOCAL:-$ROOT/store/runs/generic_copying_jl}"
WATCH_INTERVAL_SEC="${WATCH_INTERVAL_SEC:-30}"
BUDGET_RUPEES="${BUDGET_RUPEES:-40}"
RUPEES_PER_HOUR="${RUPEES_PER_HOUR:-38.88}"
COLLECT_RESERVE_SEC="${COLLECT_RESERVE_SEC:-300}"
ARCHIVE_NAME="generic_copying_results.tar.gz"
DIAG_NAME="generic_copying_diagnostic.tar.gz"
REMOTE_RUN_SCRIPT="scripts/generic_copying_remote_run.sh"
MIN_FREE_MARGIN_BYTES=$((50 * 1024 * 1024))  # 50 MiB headroom beyond archive
DOWNLOAD_RETRIES="${DOWNLOAD_RETRIES:-3}"
SESSION_STARTED_FILE="${SESSION_STARTED_FILE:-$STATE_LOCAL/session_started_unix.txt}"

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

# ---------- session billing clock (before resume; never reset mid-run) ----------
begin_session_clock() {
  # Capture billing start once for this local session dir. Do not overwrite.
  mkdir -p "$STATE_LOCAL"
  if [[ -f "$SESSION_STARTED_FILE" ]]; then
    echo "reusing session clock $(cat "$SESSION_STARTED_FILE") from $SESSION_STARTED_FILE"
    return 0
  fi
  local started
  started="$(date +%s)"
  echo "$started" > "$SESSION_STARTED_FILE"
  echo "billing start unix=$started (BEFORE resume) -> $SESSION_STARTED_FILE"
}

force_new_session_clock() {
  mkdir -p "$STATE_LOCAL"
  rm -f "$SESSION_STARTED_FILE" "$STATE_LOCAL/global_deadline.json"
  begin_session_clock
}

# ---------- resume / readiness ----------
resume_instance() {
  load_instance_id
  # Billing clock must already exist (captured before this call).
  [[ -f "$SESSION_STARTED_FILE" ]] || die "session clock missing; call begin_session_clock before resume"
  echo "Resuming instance $INSTANCE_ID ($GPU_LABEL)..."
  local out new_id
  set +e
  # Installed CLI: jl resume <id> -g A100 -y --json  (also accepts --gpu/--yes)
  out="$(jl_cmd resume "$INSTANCE_ID" -g "$GPU_SKU" -y --json 2>&1)"
  local rc=$?
  set -e
  if [[ $rc -ne 0 ]]; then
    # Already running is OK - detect via list --json.
    echo "resume returned rc=$rc; checking list --json..."
    out="$(jl_cmd list --json 2>&1)" || die "jl list failed: $out"
  fi
  # Prefer JSON machine_id; also parse CLI warning "Instance ID changed: X → Y".
  new_id="$(python3 - "$INSTANCE_ID" "$out" <<'PY'
import json, re, sys
old = str(sys.argv[1])
raw = sys.argv[2]
new = old
try:
    data = json.loads(raw)
except Exception:
    data = None
if isinstance(data, dict):
    mid = data.get("machine_id") or (data.get("instance") or {}).get("machine_id")
    if mid is not None:
        new = str(mid)
elif isinstance(data, list):
    pass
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
  echo "Deploying $PINNED_IMPL_COMMIT on $INSTANCE_ID (python=$JL_PYTHON)..."
  set +e
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    cd '$JL_REPO'
    git fetch origin rc-v1.1
    git checkout --detach '$PINNED_IMPL_COMMIT'
    test \"\$(git rev-parse HEAD)\" = '$PINNED_IMPL_COMMIT'
  "
  local deploy_rc=$?
  set -e
  if [[ $deploy_rc -ne 0 ]]; then
    handle_deploy_failure "git checkout/deploy of $PINNED_IMPL_COMMIT failed"
  fi

  # Project interpreter + dependency preflight + Qwen pin + CLI import (never system python3).
  set +e
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    cd '$JL_REPO'
    test -x '$JL_PYTHON' || { echo 'missing project python: $JL_PYTHON' >&2; exit 1; }
    test \"\$(git rev-parse HEAD)\" = '$PINNED_IMPL_COMMIT'
    '$JL_PYTHON' - <<'PY'
import importlib
import sys
from pathlib import Path

print('interpreter', sys.executable)
exe = Path(sys.executable).resolve()
want = Path('$JL_PYTHON').resolve()
assert exe == want or str(exe).endswith('/.venv/bin/python'), (exe, want)

cfg = Path('configs/models/qwen3-4b.yaml').read_text()
assert '1cfa9a7208912126459214e8b04321603b3df60c' in cfg

required = [
    'zstandard',
    'typer',
    'pandas',
    'pyarrow',
    'numpy',
    'yaml',
    'torch',
    'transformers',
]
missing = []
for name in required:
    try:
        importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001
        missing.append(f'{name}: {exc}')
if missing:
    raise SystemExit('dependency preflight failed: ' + '; '.join(missing))

importlib.import_module('rc.exp.phase1.generic_copying_cli')
print('mech deploy checks OK: project venv + deps + qwen pin + CLI import')
PY
    echo HEAD_OK \$(git rev-parse HEAD)
    echo PYTHON_OK '$JL_PYTHON'
  "
  local verify_rc=$?
  set -e
  if [[ $verify_rc -ne 0 ]]; then
    handle_deploy_failure "deploy validation / dependency preflight failed under $JL_PYTHON"
  fi
}

remote_has_scientific_outputs() {
  load_instance_id
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    OUT='$JL_OUT'
    test -f \$OUT/rows.parquet && test -f \$OUT/summary.json
  " >/dev/null 2>&1
}

handle_deploy_failure() {
  local reason="$1"
  echo "ALERT: deploy/validation failed before inference: $reason"
  set +e
  if remote_has_scientific_outputs; then
    echo "ALERT: scientific outputs already present — preserving (no automatic pause)."
    cmd_fetch_diagnostic || true
    alert_preserve_no_pause "deploy failed but scientific outputs exist"
    set -e
    die "deploy failed with existing scientific outputs (no pause): $reason"
  fi
  cmd_fetch_diagnostic || true
  pause_instance
  set -e
  echo "AUTOMATIC PAUSE executed after deploy failure with no scientific outputs."
  die "start aborted: $reason; GPU paused"
}

upload_inputs_and_runner() {
  load_instance_id
  # Mech: only remote runner + output dirs (no Panel A/B inputs).
  jl_exec "$INSTANCE_ID" bash -lc "mkdir -p '$JL_OUT' '$JL_TMP/logs' '$JL_REPO/scripts'"
  jl_upload "$INSTANCE_ID" "$ROOT/$REMOTE_RUN_SCRIPT" "$JL_REPO/$REMOTE_RUN_SCRIPT"
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    test -f '$JL_REPO/$REMOTE_RUN_SCRIPT'
    chmod +x '$JL_REPO/$REMOTE_RUN_SCRIPT'
    echo 'remote runner uploaded OK'
  "
}

write_remote_deadline() {
  load_instance_id
  local started budget
  [[ -f "$SESSION_STARTED_FILE" ]] || die "missing $SESSION_STARTED_FILE (capture billing start before resume)"
  started="$(tr -d '[:space:]' < "$SESSION_STARTED_FILE")"
  [[ -n "$started" ]] || die "empty session start timestamp"
  budget="$(python3 -c "print(int(round(3600*float('$BUDGET_RUPEES')/float('$RUPEES_PER_HOUR'))))")"
  mkdir -p "$STATE_LOCAL"
  # Write-or-reuse: never change started_unix once written for this session clock.
  python3 - "$STATE_LOCAL/global_deadline.json" "$started" "$budget" "$COLLECT_RESERVE_SEC" "$BUDGET_RUPEES" "$RUPEES_PER_HOUR" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
started = float(sys.argv[2])
budget = float(sys.argv[3])
reserve = float(sys.argv[4])
rupees = float(sys.argv[5])
rate = float(sys.argv[6])
if path.is_file():
    d = json.loads(path.read_text())
    if abs(float(d["started_unix"]) - started) < 0.5:
        print(f"reusing {path} started_unix={started}")
        raise SystemExit(0)
    raise SystemExit(
        f"refusing to reset deadline: file started_unix={d['started_unix']} != clock {started}"
    )
session = started + budget
payload = {
    "started_unix": started,
    "session_deadline_unix": session,
    "inference_deadline_unix": session - reserve,
    "session_budget_seconds": budget,
    "collect_reserve_seconds": reserve,
    "budget_rupees": rupees,
    "rupees_per_hour_gst_inclusive": rate,
}
path.write_text(json.dumps(payload, indent=2) + "\n")
print(path, "inference_deadline_unix", payload["inference_deadline_unix"])
PY
  jl_exec "$INSTANCE_ID" bash -lc "mkdir -p '$JL_OUT'"
  jl_upload "$INSTANCE_ID" "$STATE_LOCAL/global_deadline.json" "$JL_OUT/global_deadline.json"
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
    export BUDGET_RUPEES='$BUDGET_RUPEES' RUPEES_PER_HOUR='$RUPEES_PER_HOUR' P1_PYTHON='$JL_PYTHON'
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
    echo CKPT:ROWS=\$(test -f '$JL_OUT/rows.parquet' && echo yes || echo no)
    echo CKPT:SUMMARY=\$(test -f '$JL_OUT/summary.json' && echo yes || echo no)
    echo CKPT:PLAN=\$(test -f '$JL_OUT/plan.json' && echo yes || echo no)
    echo CKPT:SUMS=\$(test -f '$JL_OUT/SHA256SUMS' && echo yes || echo no)
    echo READY=\$(test -f \$STATE/READY && echo yes || echo no)
    echo FAILED=\$(test -f \$STATE/FAILED && echo yes || echo no)
    if test -f '$JL_OUT/global_deadline.json'; then
      '$JL_PYTHON' -c \"import json,time; d=json.load(open('$JL_OUT/global_deadline.json')); print('DEADLINE_INF', int(d['inference_deadline_unix']-time.time())); print('DEADLINE_SESS', int(d['session_deadline_unix']-time.time())); print('ELAPSED', int(time.time()-d['started_unix']))\"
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
  # Fail closed if required scientific members are missing (avoids empty/log-only archives
  # that previously forced manual tar recovery after successful compute).
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    OUT='$JL_OUT'
    TMP='$JL_TMP'
    NAME='$name'
    for req in rows.parquet summary.json plan.json runtime_report.json; do
      test -f \$OUT/\$req || { echo \"missing required scientific member: \$req\" >&2; exit 1; }
    done
    # Ensure a scientific SHA256SUMS exists (exclude volatile STATE markers).
    (
      cd \$OUT
      find . -type f ! -name SHA256SUMS ! -path './STATE/*' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    )
    STAGE=\$TMP/archive_stage
    rm -rf \$STAGE
    mkdir -p \$STAGE
    # Copy full OUT tree (scientific + STATE + sums); strip weights/caches if any.
    cp -a \$OUT/. \$STAGE/
    if [[ -d '$JL_TMP/logs' ]]; then
      mkdir -p \$STAGE/logs
      cp -a '$JL_TMP/logs'/. \$STAGE/logs/ || true
    fi
    find \$STAGE -type f \( -name '*.safetensors' -o -name 'pytorch_model.bin' \) -delete
    find \$STAGE -type d \( -name hf -o -name cache -o -name transformers \) -prune -exec rm -rf {} + 2>/dev/null || true
    # Rebuild archive-level sums excluding STATE (READY rewrite must not invalidate science).
    (
      cd \$STAGE
      find . -type f ! -name SHA256SUMS ! -path './STATE/*' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    )
    tar -czf \$TMP/\$NAME -C \$STAGE .
    # Relative filename in checksum (prior awk bug wrote literal \$NAME).
    ( cd \$TMP && shasum -a 256 \"\$NAME\" > \"\$NAME.sha256\" )
    # Remote self-verify before download
    ( cd \$TMP && shasum -a 256 -c \"\$NAME.sha256\" >/dev/null )
    gzip -t \$TMP/\$NAME
    test \$(wc -c < \$TMP/\$NAME) -gt 1000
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
parts = line.split()
assert len(parts) >= 1, line
digest = parts[0]
fname = parts[-1] if len(parts) > 1 else ""
got = hashlib.sha256(Path(name).read_bytes()).hexdigest()
assert got == digest, (got, digest)
if fname not in (name, "./" + name) and not str(fname).endswith(name):
    print(f"WARN: checksum filename {fname!r} != {name!r}; digest matched")
print("sha256 OK", name)
PY
    # gzip integrity
    gzip -t "$name"
    # tar list + required artifacts
    tar -tzf "$name" >/dev/null
    python3 - "$name" <<'PY'
import tarfile, sys
required_any = [
  "rows.parquet",
  "summary.json",
  "plan.json",
  "runtime_report.json",
  "SHA256SUMS",
]
with tarfile.open(sys.argv[1], "r:gz") as tf:
    names = set(tf.getnames())
missing = [r for r in required_any if r not in names and "./"+r not in names]
print("members", len(names))
if missing:
    print("MISSING_REQUIRED", missing)
    raise SystemExit("archive missing required scientific members: " + ",".join(missing))
PY
  )
}

required_scientific_members_ok() {
  local archive="$1"
  python3 - "$archive" <<'PY'
import sys, tarfile
required = [
  "rows.parquet",
  "summary.json",
  "plan.json",
  "runtime_report.json",
  "SHA256SUMS",
]
with tarfile.open(sys.argv[1], "r:gz") as tf:
    names = set(tf.getnames())
missing = [r for r in required if r not in names and "./" + r not in names]
if missing:
    print("MISSING", missing)
    raise SystemExit(1)
print("required scientific members OK")
PY
}

download_scientific_archive_once() {
  jl_download "$INSTANCE_ID" "$JL_TMP/$ARCHIVE_NAME" "$LOCAL_FETCH_DIR/$ARCHIVE_NAME"
  jl_download "$INSTANCE_ID" "$JL_TMP/$ARCHIVE_NAME.sha256" "$LOCAL_FETCH_DIR/$ARCHIVE_NAME.sha256"
  [[ -f "$LOCAL_FETCH_DIR/$ARCHIVE_NAME" ]] || return 1
  verify_local_archive "$LOCAL_FETCH_DIR" "$ARCHIVE_NAME" || return 1
  required_scientific_members_ok "$LOCAL_FETCH_DIR/$ARCHIVE_NAME" || return 1
  return 0
}

cmd_fetch_diagnostic() {
  # Diagnostic only - NEVER pauses. Scientific outputs stay on the remote host.
  load_instance_id
  mkdir -p "$LOCAL_FETCH_DIR/diagnostic"
  set +e
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    TMP='$JL_TMP'; OUT='$JL_OUT'
    STAGE=\$TMP/diag_stage; rm -rf \$STAGE; mkdir -p \$STAGE/logs \$STAGE/STATE
    cp -a \$OUT/STATE/. \$STAGE/STATE/ 2>/dev/null || true
    cp -a \$TMP/logs/. \$STAGE/logs/ 2>/dev/null || true
    cp -a \$OUT/production_summary.json \$STAGE/ 2>/dev/null || true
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
  echo "ALERT: diagnostic archive fetched only; remote scientific outputs PRESERVED (no automatic pause)."
}

alert_preserve_no_pause() {
  local reason="$1"
  echo "ALERT: $reason"
  echo "ALERT: refusing automatic jl pause - remote outputs preserved on instance $INSTANCE_ID"
  echo "ALERT: inspect $LOCAL_FETCH_DIR ; use: $0 preserve-failure"
  echo "ALERT: after manual recovery: $0 fetch-results"
}

cmd_fetch_results() {
  load_instance_id
  mkdir -p "$LOCAL_FETCH_DIR"
  echo "Building remote scientific archive..."
  local size attempt
  set +e
  size="$(build_remote_archive "$ARCHIVE_NAME" | tail -n 1 | tr -d '[:space:]')"
  local brc=$?
  set -e
  if [[ $brc -ne 0 || -z "$size" ]]; then
    cmd_fetch_diagnostic
    alert_preserve_no_pause "scientific archive build failed"
    die "scientific archive build failed (no pause)"
  fi
  python3 - "$size" "$MIN_FREE_MARGIN_BYTES" <<'PY' || die "insufficient local free disk for archive"
import shutil, sys
need = int(sys.argv[1]) + int(sys.argv[2])
free = shutil.disk_usage(".").free
print(f"archive_bytes={sys.argv[1]} free_bytes={free}")
if free < need:
    raise SystemExit(f"need {need} bytes free, have {free}")
PY

  echo "Downloading archive ($size bytes), up to $DOWNLOAD_RETRIES attempts..."
  local ok=0
  for attempt in $(seq 1 "$DOWNLOAD_RETRIES"); do
    echo "download/verify attempt $attempt/$DOWNLOAD_RETRIES"
    set +e
    download_scientific_archive_once
    local drc=$?
    set -e
    if [[ $drc -eq 0 ]]; then
      ok=1
      break
    fi
    echo "ALERT: attempt $attempt failed"
    sleep 2
  done
  if [[ $ok -ne 1 ]]; then
    cmd_fetch_diagnostic
    alert_preserve_no_pause "scientific archive download/verification failed after $DOWNLOAD_RETRIES attempts"
    die "archive verification failed - remote outputs preserved (no pause)"
  fi

  echo "Archive verified at $LOCAL_FETCH_DIR/$ARCHIVE_NAME (required scientific members present)"
  pause_instance
  echo "AUTOMATIC PAUSE executed (jl pause $INSTANCE_ID -y) after verified scientific download."
  echo "Do not start overlapping Panel B from this launcher."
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

run_remote_preflight() {
  load_instance_id
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    export HF_HOME='${JL_HF_CACHE%/hub}' TRANSFORMERS_CACHE='$JL_HF_CACHE' TMPDIR='$JL_TMP' RC_P1_REQUIRE_REAL=1
    cd '$JL_REPO'
    mkdir -p '$JL_OUT/STATE'
    export BUDGET_RUPEES='$BUDGET_RUPEES' RUPEES_PER_HOUR='$RUPEES_PER_HOUR' P1_PYTHON='$JL_PYTHON'
    '$JL_PYTHON' -m rc.exp.phase1.generic_copying_cli preflight \
      --out '$JL_OUT' \
      --budget-rupees '$BUDGET_RUPEES'
    date -u +%Y-%m-%dT%H:%M:%SZ > '$JL_OUT/STATE/preflight.done'
  "
}

cmd_fetch_preflight_report() {
  # Compact diagnostic: preflight_report.json only (no weights / full archive).
  load_instance_id
  local dest_dir="$LOCAL_FETCH_DIR/preflight"
  mkdir -p "$dest_dir"
  set +e
  jl_download "$INSTANCE_ID" "$JL_OUT/preflight_report.json" "$dest_dir/preflight_report.json"
  local dl_rc=$?
  set -e
  if [[ $dl_rc -ne 0 || ! -f "$dest_dir/preflight_report.json" ]]; then
    echo "WARN: could not download preflight_report.json (rc=$dl_rc)" >&2
    return 1
  fi
  python3 - "$dest_dir/preflight_report.json" <<'PY'
import json, sys
path = sys.argv[1]
with open(path, encoding="utf-8") as f:
    data = json.load(f)
if not isinstance(data, dict) or "ok" not in data or "checks" not in data:
    raise SystemExit(f"preflight report schema invalid: {path}")
failed = [c for c in data.get("checks") or [] if isinstance(c, dict) and not c.get("ok", True) and c.get("required", True)]
print(f"preflight_report ok={data.get('ok')} required_failures={len(failed)} path={path}")
for c in failed[:12]:
    print(f"  FAIL {c.get('name')}: {c.get('detail')}")
if data.get("ok") is True:
    raise SystemExit("downloaded preflight report claims ok=true after remote preflight failure")
PY
}

handle_early_preflight_failure() {
  # Preflight failed before any inference: fetch compact report, verify it, pause GPU.
  echo "ALERT: preflight failed before inference started (no generation yet)."
  set +e
  cmd_fetch_preflight_report
  local fetch_rc=$?
  set -e
  if [[ $fetch_rc -ne 0 ]]; then
    echo "WARN: compact preflight report fetch/verify failed; still pausing GPU." >&2
  fi
  pause_instance
  echo "AUTOMATIC PAUSE executed after early preflight failure (jl pause $INSTANCE_ID -y)."
  die "start aborted: remote preflight failed before inference; GPU paused"
}

cmd_preflight() {
  force_new_session_clock
  resume_instance
  deploy_and_verify
  upload_inputs_and_runner
  write_remote_deadline
  set +e
  run_remote_preflight
  local pf_rc=$?
  set -e
  if [[ $pf_rc -ne 0 ]]; then
    handle_early_preflight_failure
  fi
}

cmd_start() {
  force_new_session_clock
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

cmd_watch_until_terminal() {
  # Continuous watcher; returns 0=READY, 2=FAILED. Does not relaunch.
  load_instance_id
  echo "Watcher (no relaunch). instance=$INSTANCE_ID interval=${WATCH_INTERVAL_SEC}s"
  while true; do
    set +e
    print_watch_line
    local rc=$?
    set -e
    if [[ $rc -eq 0 || $rc -eq 2 ]]; then
      return "$rc"
    fi
    sleep "$WATCH_INTERVAL_SEC"
  done
}

cmd_start_and_watch() {
  # Fully unattended: clock -> resume -> deploy -> preflight -> pilot -> watch -> fetch -> pause
  require_pinned_commit
  force_new_session_clock
  resume_instance
  deploy_and_verify
  upload_inputs_and_runner
  write_remote_deadline
  set +e
  run_remote_preflight
  local pf_rc=$?
  set -e
  if [[ $pf_rc -ne 0 ]]; then
    # No inference started yet — safe to pause after compact report fetch.
    handle_early_preflight_failure
  fi
  start_remote_tmux
  set +e
  cmd_watch_until_terminal
  local wrc=$?
  set -e
  if [[ $wrc -eq 2 ]]; then
    cmd_preserve_failure || true
    cmd_fetch_diagnostic || true
    alert_preserve_no_pause "pilot FAILED on remote"
    die "start-and-watch aborted on remote FAILED (no automatic pause)"
  fi
  if [[ $wrc -ne 0 ]]; then
    die "watcher exited unexpectedly rc=$wrc"
  fi
  cmd_fetch_results
}

usage() {
  cat <<EOF
Generic copying control JarvisLabs launcher (jl-based; PI must invoke start)

  export PINNED_IMPL_COMMIT=<implementation sha>
  # optional: INSTANCE_ID=611148 (default A30), JL_BIN=jl, GPU_SKU=A30

  $0 start-and-watch    # unattended: resume..pilot..watch..verify..jl pause
  $0 start              # resume A30, deploy commit, upload inputs, tmux pilot
  $0 watch              # 30s IST watcher (no relaunch; exits on READY/FAILED)
  $0 status             # instance + stage snapshot
  $0 fetch-results      # tar.gz archive, verify, jl pause -y (only if verified)
  $0 preserve-failure   # copy remote out/logs aside
  $0 preflight          # resume + deploy + remote preflight only

Instance id persisted at: $INSTANCE_ID_FILE
EOF
}

main() {
  local cmd="${1:-}"
  case "$cmd" in
    start-and-watch) cmd_start_and_watch ;;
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
