#!/usr/bin/env bash
# Phase 2 S1 JarvisLabs launcher (patterned on generic_copying / negative_steer).
# NEVER downloads weights to Mac. NEVER auto-starts GPU unless PI sets
# ALLOW_PHASE2_GPU_START=1 and PINNED_IMPL_COMMIT, then invokes start*.
#
# Default paused instance 611230 (350GB, Olmo checkpoints) — do not resume
# from undocumented Mac sessions. Alternate paused: 609620 (150GB).
#
# Modes: status | dry-run-local | commands | preflight-check | watch |
#        start | start-and-watch | fetch-results | preserve-failure
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

JL_BIN="${JL_BIN:-jl}"
INSTANCE_ID="${INSTANCE_ID:-611230}"
INSTANCE_ID_FILE="${INSTANCE_ID_FILE:-$ROOT/store/runs/phase2_s1_jl/instance_id.txt}"
EXPECTED_INSTANCE_ID="${EXPECTED_INSTANCE_ID:-611230}"
GPU_SKU="${GPU_SKU:-A100}"
GPU_LABEL="${GPU_LABEL:-A100}"
JL_REPO="${JL_REPO:-/home/cr_a}"
JL_PYTHON="${JL_PYTHON:-/home/cr_a/.venv/bin/python}"
JL_HF_CACHE="${JL_HF_CACHE:-/home/.cache/huggingface/hub}"
# Durable scientific + activation cache on /home (survives pause); /tmp only for logs/archives.
JL_OUT="${JL_OUT:-/home/cr_a/phase2_s1/runs/s1}"
JL_TMP="${JL_TMP:-/tmp/phase2_s1}"
PINNED_IMPL_COMMIT="${PINNED_IMPL_COMMIT:-}"
TMUX_SESSION="${TMUX_SESSION:-phase2_s1}"
LOCAL_FETCH_DIR="${LOCAL_FETCH_DIR:-$ROOT/store/runs/phase2_s1_fetch}"
STATE_LOCAL="${STATE_LOCAL:-$ROOT/store/runs/phase2_s1_jl}"
WATCH_INTERVAL_SEC="${WATCH_INTERVAL_SEC:-30}"
BUDGET_RUPEES="${BUDGET_RUPEES:-40}"
RUPEES_PER_HOUR="${RUPEES_PER_HOUR:-84.24}"
COLLECT_RESERVE_SEC="${COLLECT_RESERVE_SEC:-300}"
ARCHIVE_NAME="phase2_s1_results.tar.gz"
DIAG_NAME="phase2_s1_diagnostic.tar.gz"
REMOTE_RUN_SCRIPT="scripts/remote_run_phase2_s1.sh"
MIN_FREE_MARGIN_BYTES=$((50 * 1024 * 1024))
DOWNLOAD_RETRIES="${DOWNLOAD_RETRIES:-3}"
SESSION_STARTED_FILE="${SESSION_STARTED_FILE:-$STATE_LOCAL/session_started_unix.txt}"
ALLOW_PHASE2_GPU_START="${ALLOW_PHASE2_GPU_START:-0}"
DESIGN="${DESIGN:-pilot}"
CHECKPOINTS="${CHECKPOINTS:-SFT,DPO,RLVR,final}"
MANIFEST_LOCAL="${MANIFEST_LOCAL:-$STATE_LOCAL/manifest.json}"

die() { echo "error: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "missing command: $1"; }
ist_now() { TZ=Asia/Kolkata date '+%Y-%m-%d %H:%M:%S IST'; }

need python3
need shasum
need tar
need gzip
mkdir -p "$STATE_LOCAL" "$LOCAL_FETCH_DIR"

# ---------- instance id ----------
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

detect_changed_instance_id() {
  load_instance_id
  if [[ -f "$INSTANCE_ID_FILE" ]]; then
    local got
    got="$(tr -d '[:space:]' < "$INSTANCE_ID_FILE")"
    if [[ "$got" != "$EXPECTED_INSTANCE_ID" && "$got" != "$INSTANCE_ID" ]]; then
      die "changed instance id detected: file=$got expected=$EXPECTED_INSTANCE_ID (set EXPECTED_INSTANCE_ID or INSTANCE_ID_OVERRIDE explicitly)"
    fi
  fi
  if [[ "$INSTANCE_ID" != "$EXPECTED_INSTANCE_ID" && -z "${INSTANCE_ID_OVERRIDE:-}" ]]; then
    echo "WARN: INSTANCE_ID=$INSTANCE_ID != EXPECTED_INSTANCE_ID=$EXPECTED_INSTANCE_ID"
    echo "WARN: refusing silent switch; set INSTANCE_ID_OVERRIDE=$INSTANCE_ID to confirm"
    die "changed instance id requires explicit INSTANCE_ID_OVERRIDE"
  fi
}

# ---------- jl wrappers (mockable via JL_BIN) ----------
jl_cmd() { "$JL_BIN" "$@"; }
jl_exec() { local id="$1"; shift; jl_cmd exec "$id" -- "$@"; }
jl_upload() { jl_cmd upload "$1" "$2" "$3"; }
jl_download() { jl_cmd download "$1" "$2" "$3"; }

require_gpu_gate() {
  [[ "$ALLOW_PHASE2_GPU_START" == "1" ]] || die "GPU start refused: set ALLOW_PHASE2_GPU_START=1 (PI gate)"
  [[ -n "$PINNED_IMPL_COMMIT" ]] || die "set PINNED_IMPL_COMMIT to the validated implementation SHA"
  [[ ${#PINNED_IMPL_COMMIT} -ge 7 ]] || die "PINNED_IMPL_COMMIT looks too short"
  detect_changed_instance_id
}

require_pinned_commit() {
  [[ -n "$PINNED_IMPL_COMMIT" ]] || die "set PINNED_IMPL_COMMIT"
  [[ ${#PINNED_IMPL_COMMIT} -ge 7 ]] || die "PINNED_IMPL_COMMIT looks too short"
}

local_disk_preflight() {
  python3 - <<PY || die "local disk preflight failed (Mac must not download large caches)"
import shutil
free = shutil.disk_usage(".").free
print(f"local_free_bytes={free}")
# Refuse if under 1 GiB free — no large HF caches on Mac
if free < 1 * 1024**3:
    raise SystemExit(f"local free disk too low for even archive headroom: {free}")
print("local_disk_preflight OK (no weight download on Mac)")
PY
}

force_new_session_clock() {
  mkdir -p "$STATE_LOCAL"
  date +%s > "$SESSION_STARTED_FILE"
  rm -f "$STATE_LOCAL/global_deadline.json"
  echo "session clock $(cat "$SESSION_STARTED_FILE")"
}

confirm_paused() {
  load_instance_id
  local iid="$INSTANCE_ID"
  jl_cmd list --json 2>/dev/null | python3 - "$iid" <<'PY' || die "could not confirm paused"
import json, sys
iid = sys.argv[1]
raw = sys.stdin.read()
rows = json.loads(raw) if raw.strip().startswith("[") else json.loads(raw).get("instances") or json.loads(raw).get("data") or []
if isinstance(rows, dict):
    rows = rows.get("instances") or []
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
}

pause_instance() {
  load_instance_id
  echo "Pausing instance $INSTANCE_ID..."
  jl_cmd pause "$INSTANCE_ID" -y
  confirm_paused
}

resume_instance() {
  require_gpu_gate
  load_instance_id
  persist_instance_id "$INSTANCE_ID"
  echo "Resuming instance $INSTANCE_ID (GPU_SKU=$GPU_SKU rate=$RUPEES_PER_HOUR)..."
  jl_cmd resume "$INSTANCE_ID" -y || die "jl resume failed"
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
  set +e
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    cd '$JL_REPO'
    test -x '$JL_PYTHON'
    test \"\$(git rev-parse HEAD)\" = '$PINNED_IMPL_COMMIT'
    '$JL_PYTHON' - <<'PY'
import importlib, sys
from pathlib import Path
print('interpreter', sys.executable)
assert Path(sys.executable).resolve() == Path('$JL_PYTHON').resolve() or str(Path(sys.executable)).endswith('/.venv/bin/python')
from rc.exp.phase2.checkpoints import assert_pins_match_backend
print('pins', assert_pins_match_backend())
for name in ('zstandard','typer','numpy','torch','transformers','sklearn'):
    importlib.import_module(name)
importlib.import_module('rc.exp.phase2.cli')
print('phase2 deploy checks OK')
PY
  "
  local verify_rc=$?
  set -e
  if [[ $verify_rc -ne 0 ]]; then
    handle_deploy_failure "deploy validation failed under $JL_PYTHON"
  fi
}

remote_has_scientific_outputs() {
  load_instance_id
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    OUT='$JL_OUT'
    test -f \$OUT/summary.json && test -f \$OUT/plan.json && test -f \$OUT/runtime_report.json
  " >/dev/null 2>&1
}

handle_deploy_failure() {
  local reason="$1"
  echo "ALERT: deploy/validation failed: $reason"
  set +e
  if remote_has_scientific_outputs; then
    cmd_fetch_diagnostic || true
    alert_preserve_no_pause "deploy failed but scientific outputs exist"
    set -e
    die "deploy failed with existing scientific outputs (no pause): $reason"
  fi
  cmd_fetch_diagnostic || true
  pause_instance
  set -e
  die "start aborted: $reason; GPU paused"
}

ensure_local_manifest() {
  if [[ ! -f "$MANIFEST_LOCAL" ]]; then
    command -v uv >/dev/null || die "uv required to build pilot manifest"
    mkdir -p "$(dirname "$MANIFEST_LOCAL")"
    uv run rc phase2 s1-build-manifest --source counterfactual --design "$DESIGN" --out "$MANIFEST_LOCAL"
  fi
  [[ -f "$MANIFEST_LOCAL" ]] || die "missing $MANIFEST_LOCAL"
}

upload_inputs_and_runner() {
  load_instance_id
  ensure_local_manifest
  jl_exec "$INSTANCE_ID" bash -lc "mkdir -p '$JL_OUT' '$JL_TMP/logs' '$JL_REPO/scripts' /home/cr_a/phase2_s1/cache"
  jl_upload "$INSTANCE_ID" "$ROOT/$REMOTE_RUN_SCRIPT" "$JL_REPO/$REMOTE_RUN_SCRIPT"
  jl_upload "$INSTANCE_ID" "$MANIFEST_LOCAL" "$JL_OUT/manifest.json"
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    test -f '$JL_REPO/$REMOTE_RUN_SCRIPT'
    test -f '$JL_OUT/manifest.json'
    chmod +x '$JL_REPO/$REMOTE_RUN_SCRIPT'
    echo 'remote runner + manifest uploaded OK'
  "
}

write_remote_deadline() {
  load_instance_id
  local started budget
  [[ -f "$SESSION_STARTED_FILE" ]] || die "missing $SESSION_STARTED_FILE"
  started="$(tr -d '[:space:]' < "$SESSION_STARTED_FILE")"
  budget="$(python3 -c "print(int(round(3600*float('$BUDGET_RUPEES')/float('$RUPEES_PER_HOUR'))))")"
  mkdir -p "$STATE_LOCAL"
  python3 - "$STATE_LOCAL/global_deadline.json" "$started" "$budget" "$COLLECT_RESERVE_SEC" "$BUDGET_RUPEES" "$RUPEES_PER_HOUR" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
started = float(sys.argv[2]); budget = float(sys.argv[3]); reserve = float(sys.argv[4])
rupees = float(sys.argv[5]); rate = float(sys.argv[6])
if path.is_file():
    d = json.loads(path.read_text())
    if abs(float(d["started_unix"]) - started) < 0.5:
        print(f"reusing {path}")
        raise SystemExit(0)
    raise SystemExit("refusing to reset deadline")
session = started + budget
payload = {
    "started_unix": started,
    "session_deadline_unix": session,
    "inference_deadline_unix": session - reserve,
    "session_budget_seconds": budget,
    "collect_reserve_seconds": reserve,
    "budget_rupees": rupees,
    "rupees_per_hour_gst_inclusive": rate,
    "gpu_sku": None,
}
path.write_text(json.dumps(payload, indent=2) + "\n")
print(path, "inference_deadline_unix", payload["inference_deadline_unix"])
PY
  # Inject GPU SKU into deadline file
  python3 - "$STATE_LOCAL/global_deadline.json" "$GPU_SKU" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
d = json.loads(p.read_text()); d["gpu_sku"] = sys.argv[2]
p.write_text(json.dumps(d, indent=2) + "\n")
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
    die "tmux session '$TMUX_SESSION' already running (duplicate launch refused)"
  fi
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    mkdir -p '$JL_OUT/STATE' '$JL_TMP/logs'
    chmod +x '$JL_REPO/$REMOTE_RUN_SCRIPT'
    export P1_REPO='$JL_REPO' P1_PYTHON='$JL_PYTHON' P1_OUT='$JL_OUT' P1_TMP='$JL_TMP'
    export P1_HF_CACHE='$JL_HF_CACHE' PINNED_IMPL_COMMIT='$PINNED_IMPL_COMMIT'
    export BUDGET_RUPEES='$BUDGET_RUPEES' RUPEES_PER_HOUR='$RUPEES_PER_HOUR'
    export DESIGN='$DESIGN' CHECKPOINTS='$CHECKPOINTS' MANIFEST_REL=manifest.json
    tmux new-session -d -s '$TMUX_SESSION' \"$JL_REPO/$REMOTE_RUN_SCRIPT\"
  "
  echo "started tmux session $TMUX_SESSION on $INSTANCE_ID"
}

remote_state_snapshot() {
  load_instance_id
  jl_exec "$INSTANCE_ID" bash -lc "
    STATE='$JL_OUT/STATE'
    echo CURRENT:\$(cat \$STATE/current_stage.txt 2>/dev/null || echo none)
    echo MARKERS:\$(ls \$STATE 2>/dev/null | tr '\n' ' ')
    echo CKPT:SUMMARY=\$(test -f '$JL_OUT/summary.json' && echo yes || echo no)
    echo CKPT:PLAN=\$(test -f '$JL_OUT/plan.json' && echo yes || echo no)
    echo CKPT:RUNTIME=\$(test -f '$JL_OUT/runtime_report.json' && echo yes || echo no)
    echo CKPT:CACHE=\$(test -f '$JL_OUT/cache/phase2_cache_meta.json' && echo yes || echo no)
    echo CKPT:SUMS=\$(test -f '$JL_OUT/SHA256SUMS' && echo yes || echo no)
    echo READY=\$(test -f \$STATE/READY && echo yes || echo no)
    echo FAILED=\$(test -f \$STATE/FAILED && echo yes || echo no)
    if test -f '$JL_OUT/global_deadline.json'; then
      '$JL_PYTHON' -c \"import json,time; d=json.load(open('$JL_OUT/global_deadline.json')); print('DEADLINE_INF', int(d['inference_deadline_unix']-time.time())); print('DEADLINE_SESS', int(d['session_deadline_unix']-time.time())); print('ELAPSED', int(time.time()-d['started_unix']))\"
    fi
  " 2>/dev/null || echo "CURRENT:unreachable"
}

print_watch_line() {
  local snap stage elapsed remain budget_left ckpt
  snap="$(remote_state_snapshot)"
  stage="$(printf '%s\n' "$snap" | awk -F: '/^CURRENT:/{print $2; exit}')"
  elapsed="$(printf '%s\n' "$snap" | awk '/^ELAPSED/{print $2; exit}')"
  remain="$(printf '%s\n' "$snap" | awk '/^DEADLINE_INF/{print $2; exit}')"
  ckpt="$(printf '%s\n' "$snap" | grep '^CKPT:' | tr '\n' ' ')"
  budget_left="$(python3 -c "e=float('${elapsed:-0}'); print(max(0.0, float('$BUDGET_RUPEES') - e/3600.0*float('$RUPEES_PER_HOUR')))" 2>/dev/null || echo '?')"
  echo "$(ist_now) | stage=${stage:-?} | ${ckpt} | elapsed_s=${elapsed:-?} | inference_remaining_s=${remain:-?} | budget_left_rs=${budget_left} | sku=$GPU_SKU"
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
    local rc=$?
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
  echo "GPU_SKU=$GPU_SKU RUPEES_PER_HOUR=$RUPEES_PER_HOUR BUDGET_RUPEES=$BUDGET_RUPEES"
  echo "JL_PYTHON=$JL_PYTHON JL_OUT=$JL_OUT (durable)"
  echo "PINNED_IMPL_COMMIT=${PINNED_IMPL_COMMIT:-unset}"
  echo "ALLOW_PHASE2_GPU_START=$ALLOW_PHASE2_GPU_START"
  jl_cmd list --json 2>&1 | head -c 4000 || true
  echo
  print_watch_line || true
}

build_remote_archive() {
  local name="$1"
  load_instance_id
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    OUT='$JL_OUT'; TMP='$JL_TMP'; NAME='$name'
    for req in plan.json summary.json runtime_report.json s1_production_summary.json; do
      test -f \$OUT/\$req || { echo \"missing required scientific member: \$req\" >&2; exit 1; }
    done
    test -f \$OUT/cache/phase2_cache_meta.json || { echo 'missing durable cache meta' >&2; exit 1; }
    (
      cd \$OUT
      find . -type f ! -name SHA256SUMS ! -path './STATE/*' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    )
    STAGE=\$TMP/archive_stage
    rm -rf \$STAGE; mkdir -p \$STAGE
    cp -a \$OUT/. \$STAGE/
    if [[ -d \$TMP/logs ]]; then mkdir -p \$STAGE/logs; cp -a \$TMP/logs/. \$STAGE/logs/ || true; fi
    find \$STAGE -type f \( -name '*.safetensors' -o -name 'pytorch_model.bin' \) -delete
    (
      cd \$STAGE
      find . -type f ! -name SHA256SUMS ! -path './STATE/*' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    )
    tar -czf \$TMP/\$NAME -C \$STAGE .
    ( cd \$TMP && shasum -a 256 \"\$NAME\" > \"\$NAME.sha256\" )
    ( cd \$TMP && shasum -a 256 -c \"\$NAME.sha256\" >/dev/null )
    gzip -t \$TMP/\$NAME
    test \$(wc -c < \$TMP/\$NAME) -gt 500
    wc -c < \$TMP/\$NAME
  "
}

verify_local_archive() {
  local dir="$1" name="$2"
  (
    cd "$dir"
    python3 - "$name" <<'PY'
import hashlib, sys
from pathlib import Path
name = sys.argv[1]
sums = Path(name + ".sha256")
assert sums.is_file(), sums
digest = sums.read_text().strip().splitlines()[0].split()[0]
got = hashlib.sha256(Path(name).read_bytes()).hexdigest()
assert got == digest, (got, digest)
print("sha256 OK", name)
PY
    gzip -t "$name"
    tar -tzf "$name" >/dev/null
    python3 - "$name" <<'PY'
import tarfile, sys
required = ["plan.json","summary.json","runtime_report.json","s1_production_summary.json","SHA256SUMS","cache/phase2_cache_meta.json"]
with tarfile.open(sys.argv[1], "r:gz") as tf:
    names = set(tf.getnames())
missing = [r for r in required if r not in names and "./"+r not in names]
if missing:
    raise SystemExit("archive missing: " + ",".join(missing))
print("required scientific members OK")
PY
  )
}

cmd_fetch_diagnostic() {
  load_instance_id
  mkdir -p "$LOCAL_FETCH_DIR/diagnostic"
  set +e
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    TMP='$JL_TMP'; OUT='$JL_OUT'
    STAGE=\$TMP/diag_stage; rm -rf \$STAGE; mkdir -p \$STAGE/logs \$STAGE/STATE
    cp -a \$OUT/STATE/. \$STAGE/STATE/ 2>/dev/null || true
    cp -a \$TMP/logs/. \$STAGE/logs/ 2>/dev/null || true
    cp -a \$OUT/summary.json \$STAGE/ 2>/dev/null || true
    cp -a \$OUT/runtime_report.json \$STAGE/ 2>/dev/null || true
    cp -a \$OUT/global_deadline.json \$STAGE/ 2>/dev/null || true
    tar -czf \$TMP/$DIAG_NAME -C \$STAGE .
    ( cd \$TMP && shasum -a 256 $DIAG_NAME | awk '{print \$1\"  $DIAG_NAME\"}' > $DIAG_NAME.sha256 )
  "
  jl_download "$INSTANCE_ID" "$JL_TMP/$DIAG_NAME" "$LOCAL_FETCH_DIR/diagnostic/$DIAG_NAME" || true
  jl_download "$INSTANCE_ID" "$JL_TMP/$DIAG_NAME.sha256" "$LOCAL_FETCH_DIR/diagnostic/$DIAG_NAME.sha256" || true
  set -e
  echo "ALERT: diagnostic fetched only; remote scientific outputs PRESERVED (no automatic pause)."
}

alert_preserve_no_pause() {
  local reason="$1"
  echo "ALERT: $reason"
  echo "ALERT: refusing automatic jl pause - remote outputs preserved on instance $INSTANCE_ID"
}

cmd_fetch_results() {
  load_instance_id
  local_disk_preflight
  mkdir -p "$LOCAL_FETCH_DIR"
  echo "Building remote scientific archive..."
  local size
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
  local ok=0 attempt
  for attempt in $(seq 1 "$DOWNLOAD_RETRIES"); do
    echo "download/verify attempt $attempt/$DOWNLOAD_RETRIES"
    set +e
    jl_download "$INSTANCE_ID" "$JL_TMP/$ARCHIVE_NAME" "$LOCAL_FETCH_DIR/$ARCHIVE_NAME"
    jl_download "$INSTANCE_ID" "$JL_TMP/$ARCHIVE_NAME.sha256" "$LOCAL_FETCH_DIR/$ARCHIVE_NAME.sha256"
    verify_local_archive "$LOCAL_FETCH_DIR" "$ARCHIVE_NAME"
    local drc=$?
    set -e
    if [[ $drc -eq 0 ]]; then ok=1; break; fi
    sleep 2
  done
  if [[ $ok -ne 1 ]]; then
    cmd_fetch_diagnostic
    alert_preserve_no_pause "archive verification failed"
    die "archive verification failed - remote outputs preserved (no pause)"
  fi
  echo "Archive verified at $LOCAL_FETCH_DIR/$ARCHIVE_NAME"
  pause_instance
  echo "AUTOMATIC PAUSE after verified scientific collection."
}

cmd_preserve_failure() {
  load_instance_id
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    TS=\$(date -u +%Y%m%dT%H:%M:%SZ)
    DEST='$JL_TMP/failure/'\$TS
    mkdir -p \$DEST
    cp -a '$JL_OUT' \$DEST/out 2>/dev/null || true
    cp -a '$JL_TMP/logs' \$DEST/logs 2>/dev/null || true
    ls -la \$DEST
  "
}

cmd_start() {
  require_gpu_gate
  local_disk_preflight
  need "$JL_BIN"
  force_new_session_clock
  resume_instance
  deploy_and_verify
  upload_inputs_and_runner
  write_remote_deadline
  start_remote_tmux
  echo "Pilot started. Watch: $0 watch"
}

cmd_watch_until_terminal() {
  load_instance_id
  while true; do
    set +e
    print_watch_line
    local rc=$?
    set -e
    if [[ $rc -eq 0 || $rc -eq 2 ]]; then return "$rc"; fi
    sleep "$WATCH_INTERVAL_SEC"
  done
}

cmd_start_and_watch() {
  require_gpu_gate
  local_disk_preflight
  need "$JL_BIN"
  force_new_session_clock
  resume_instance
  deploy_and_verify
  upload_inputs_and_runner
  write_remote_deadline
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
  [[ $wrc -eq 0 ]] || die "watcher exited rc=$wrc"
  cmd_fetch_results
}

cmd_preflight_check() {
  require_pinned_commit
  detect_changed_instance_id
  local_disk_preflight
  echo "preflight-check local OK"
  echo "  INSTANCE_ID=$INSTANCE_ID EXPECTED=$EXPECTED_INSTANCE_ID"
  echo "  GPU_SKU=$GPU_SKU RUPEES_PER_HOUR=$RUPEES_PER_HOUR BUDGET=$BUDGET_RUPEES"
  echo "  JL_PYTHON=$JL_PYTHON JL_OUT=$JL_OUT"
  echo "  PINNED_IMPL_COMMIT=$PINNED_IMPL_COMMIT"
  echo "  REMOTE_RUN=$REMOTE_RUN_SCRIPT"
  echo "  GPU_START gated by ALLOW_PHASE2_GPU_START (currently $ALLOW_PHASE2_GPU_START)"
  test -f "$ROOT/$REMOTE_RUN_SCRIPT" || die "missing remote runner"
  echo "OK"
}

cmd_dry_run_local() {
  command -v uv >/dev/null || die "uv required"
  uv run rc phase2 billing
  uv run rc phase2 s1-dry-run --design pilot
  uv run rc phase2 s1-build-manifest --source counterfactual --design pilot --out "$STATE_LOCAL/manifest_dry.json"
  uv run rc phase2 s1-endpoint
}

usage() {
  cat <<EOF
Phase 2 S1 JarvisLabs launcher

  export PINNED_IMPL_COMMIT=<sha>
  export ALLOW_PHASE2_GPU_START=1   # required for start*
  export GPU_SKU=A100 RUPEES_PER_HOUR=84.24 BUDGET_RUPEES=40

  $0 status
  $0 dry-run-local
  $0 preflight-check
  $0 start-and-watch    # gated; resumes GPU — PI only
  $0 start
  $0 watch
  $0 fetch-results      # verify archive then jl pause
  $0 preserve-failure

Default instance: $EXPECTED_INSTANCE_ID (paused; do not resume without PI gate)
Durable remote out: $JL_OUT
EOF
}

main() {
  local cmd="${1:-status}"
  case "$cmd" in
    status) cmd_status ;;
    dry-run-local) cmd_dry_run_local ;;
    commands) uv run rc phase2 commands ;;
    preflight-check) cmd_preflight_check ;;
    start) cmd_start ;;
    start-and-watch) cmd_start_and_watch ;;
    watch) cmd_watch ;;
    fetch-results) cmd_fetch_results ;;
    preserve-failure) cmd_preserve_failure ;;
    ""|-h|--help|help) usage ;;
    *) die "unknown mode $cmd" ;;
  esac
}

main "$@"
