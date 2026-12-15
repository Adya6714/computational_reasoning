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
# Paused lineage (resume may replace ID): 610588→610732→611148→611170→611230
GPU_SKU="${GPU_SKU:-A100}"
GPU_LABEL="${GPU_LABEL:-A100}"
JL_REPO="${JL_REPO:-/home/cr_a}"
JL_PYTHON="${JL_PYTHON:-/home/cr_a/.venv/bin/python}"
JL_HF_CACHE="${JL_HF_CACHE:-/home/.cache/huggingface/hub}"
PINNED_IMPL_COMMIT="${PINNED_IMPL_COMMIT:-}"
DESIGN="${DESIGN:-pilot}"
# Unique run id: prevents pilot/production cache contamination.
RUN_ID="${RUN_ID:-${DESIGN}_${PINNED_IMPL_COMMIT:-nopin}}"
# Durable scientific + activation cache on /home (survives pause); /tmp only for logs/archives.
JL_OUT="${JL_OUT:-/home/cr_a/phase2_s1/runs/${RUN_ID}}"
JL_TMP="${JL_TMP:-/tmp/phase2_s1/${RUN_ID}}"
TMUX_SESSION="${TMUX_SESSION:-phase2_s1_${DESIGN}}"
LOCAL_FETCH_DIR="${LOCAL_FETCH_DIR:-$ROOT/store/runs/phase2_s1_fetch/${RUN_ID}}"
STATE_LOCAL="${STATE_LOCAL:-$ROOT/store/runs/phase2_s1_jl/${RUN_ID}}"
WATCH_INTERVAL_SEC="${WATCH_INTERVAL_SEC:-30}"
BUDGET_RUPEES="${BUDGET_RUPEES:-40}"
# Conservative A100 planning rate (storage/provisioning headroom). Settlement remains ₹84.24.
RUPEES_PER_HOUR="${RUPEES_PER_HOUR:-99.40}"
STORAGE_RUPEES_EST="${STORAGE_RUPEES_EST:-2}"
PROVISIONING_RUPEES_EST="${PROVISIONING_RUPEES_EST:-1}"
COLLECT_RESERVE_SEC="${COLLECT_RESERVE_SEC:-300}"
ARCHIVE_NAME="phase2_s1_results.tar.gz"
DIAG_NAME="phase2_s1_diagnostic.tar.gz"
REMOTE_RUN_SCRIPT="scripts/remote_run_phase2_s1.sh"
MIN_FREE_MARGIN_BYTES=$((50 * 1024 * 1024))
# Engineering pilot: 1 GiB floor with explicit cache estimate + safety margin.
# Override upward for production. Durable outputs stay on /home; /tmp is temporary.
PILOT_HOME_FLOOR_BYTES="${PILOT_HOME_FLOOR_BYTES:-$((1 * 1024 * 1024 * 1024))}"
PILOT_CACHE_SAFETY_MARGIN_BYTES="${PILOT_CACHE_SAFETY_MARGIN_BYTES:-$((256 * 1024 * 1024))}"
if [[ -z "${MIN_REMOTE_HOME_FREE_BYTES:-}" ]]; then
  if [[ "${DESIGN}" == "pilot" ]]; then
    # 18 items × 4 ckpts × 16 layers × 4 sites × 4096 × 2 B / 1.6 zstd + margin
    MIN_REMOTE_HOME_FREE_BYTES="$(python3 -c "
cache=int(18*4*16*4*4096*2/1.6)
need=cache+int('${PILOT_CACHE_SAFETY_MARGIN_BYTES}')
floor=int('${PILOT_HOME_FLOOR_BYTES}')
print(max(need, floor))
")"
  else
    MIN_REMOTE_HOME_FREE_BYTES=$((5 * 1024 * 1024 * 1024))
  fi
fi
MIN_LOCAL_FREE_BYTES="${MIN_LOCAL_FREE_BYTES:-$((2 * 1024 * 1024 * 1024))}"
DOWNLOAD_RETRIES="${DOWNLOAD_RETRIES:-3}"
SESSION_STARTED_FILE="${SESSION_STARTED_FILE:-$STATE_LOCAL/session_started_unix.txt}"
ALLOW_PHASE2_GPU_START="${ALLOW_PHASE2_GPU_START:-0}"
FORCE_NEW_SESSION="${FORCE_NEW_SESSION:-0}"
CHECKPOINTS="${CHECKPOINTS:-SFT,DPO,RLVR,final}"
MANIFEST_LOCAL="${MANIFEST_LOCAL:-$STATE_LOCAL/manifest.json}"
EXPECTED_CACHE_ENTRIES="${EXPECTED_CACHE_ENTRIES:-72}"
RESUME_OLD_ID=""
EXPECTED_STORAGE_GB="${EXPECTED_STORAGE_GB:-350}"
EXPECTED_REGION="${EXPECTED_REGION:-}"
EXPECTED_INSTANCE_NAME="${EXPECTED_INSTANCE_NAME:-}"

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
  python3 - "$MIN_LOCAL_FREE_BYTES" <<'PY' || die "local disk preflight failed (Mac must not download large caches)"
import shutil, sys
need = int(sys.argv[1])
free = shutil.disk_usage(".").free
print(f"local_free_bytes={free} need={need}")
if free < need:
    raise SystemExit(f"local free disk too low: {free} < {need}")
print("local_disk_preflight OK (no weight download on Mac)")
PY
}

begin_session_clock() {
  # Capture billing start once for this run dir. Do not overwrite on interrupted resume.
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

prepare_session_clock() {
  if [[ "$FORCE_NEW_SESSION" == "1" ]]; then
    force_new_session_clock
  else
    begin_session_clock
  fi
}

confirm_paused() {
  load_instance_id
  local list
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
}

pause_instance() {
  load_instance_id
  echo "Pausing instance $INSTANCE_ID..."
  jl_cmd pause "$INSTANCE_ID" -y
  confirm_paused
}

resolve_instance_row() {
  # Args: iid gpu_sku -> prints JSON row or fails on 0/ambiguous matches.
  local iid="$1" sku="$2"
  local list
  list="$(jl_cmd list --json 2>&1)" || die "jl list failed"
  python3 - "$iid" "$sku" "$list" <<'PY'
import json, sys
iid, sku, raw = sys.argv[1], sys.argv[2], sys.argv[3]
data = json.loads(raw)
rows = data if isinstance(data, list) else data.get("instances") or data.get("data") or [data]
hits = [r for r in rows if str(r.get("machine_id") or r.get("id") or "") == iid]
if not hits:
    raise SystemExit(f"instance {iid} missing from jl list")
if len(hits) > 1:
    raise SystemExit(f"ambiguous multiple matches for instance {iid}: n={len(hits)}")
row = hits[0]
print(json.dumps(row, sort_keys=True))
PY
}

validate_running_instance() {
  local iid="$1" old_id="$2"
  local row st gpu storage name region
  row="$(resolve_instance_row "$iid" "$GPU_SKU")"
  st="$(python3 -c "import json,sys; r=json.loads(sys.argv[1]); print(str(r.get('status') or r.get('state') or '').lower())" "$row")"
  gpu="$(python3 -c "import json,sys; r=json.loads(sys.argv[1]); print(str(r.get('gpu_type') or r.get('gpu') or r.get('gpu_sku') or ''))" "$row")"
  storage="$(python3 -c "import json,sys; r=json.loads(sys.argv[1]); print(str(r.get('storage_gb') or r.get('disk') or r.get('storage') or ''))" "$row")"
  name="$(python3 -c "import json,sys; r=json.loads(sys.argv[1]); print(str(r.get('name') or r.get('machine_name') or ''))" "$row")"
  region="$(python3 -c "import json,sys; r=json.loads(sys.argv[1]); print(str(r.get('region') or r.get('zone') or ''))" "$row")"
  echo "instance row id=$iid status=$st gpu=$gpu storage=$storage name=$name region=$region"
  [[ "$st" == *run* ]] || die "instance $iid not Running (status=$st) — refusing to poll a paused/failed resume"
  # GPU SKU must match request (case-insensitive substring: A100 / A100 40GB)
  python3 - "$gpu" "$GPU_SKU" <<'PY' || die "GPU SKU mismatch"
import sys
got, want = sys.argv[1].upper(), sys.argv[2].upper()
if want not in got and got not in want:
    raise SystemExit(f"gpu mismatch got={got!r} want={want!r}")
print("gpu_ok", got, want)
PY
  if [[ -n "$EXPECTED_STORAGE_GB" && -n "$storage" ]]; then
    python3 - "$storage" "$EXPECTED_STORAGE_GB" <<'PY' || die "storage validation failed"
import sys
got, want = sys.argv[1], float(sys.argv[2])
# accept numeric or strings like "350GB"
digits="".join(ch for ch in got if ch.isdigit() or ch==".")
if digits and abs(float(digits) - want) > 1.0:
    raise SystemExit(f"storage mismatch got={got!r} want={want}")
print("storage_ok", got, want)
PY
  fi
  if [[ -n "$EXPECTED_INSTANCE_NAME" && -n "$name" && "$name" != "$EXPECTED_INSTANCE_NAME" ]]; then
    die "instance name mismatch got=$name want=$EXPECTED_INSTANCE_NAME"
  fi
  if [[ -n "$EXPECTED_REGION" && -n "$region" && "$region" != "$EXPECTED_REGION" ]]; then
    die "region mismatch got=$region want=$EXPECTED_REGION"
  fi
  # Distinguish expected resume replacement vs unrelated substitution:
  # when ID changes, require resume JSON/warning evidence (RESUME_OLD_ID set).
  if [[ -n "$old_id" && "$iid" != "$old_id" ]]; then
    [[ -n "${RESUME_REBIND_EVIDENCE:-}" ]] || die \
      "unrelated instance substitution $old_id -> $iid without resume rebind evidence"
    echo "expected resume ID replacement: $old_id -> $iid"
  fi
}

wait_remote_ready() {
  # IMPORTANT: do not load_instance_id here — resume may have set INSTANCE_ID to the
  # replacement ID in-memory before atomic persist; reloading would revert to the old paused ID.
  local i st target="${INSTANCE_ID}"
  [[ -n "$target" ]] || die "wait_remote_ready: empty INSTANCE_ID"
  for i in $(seq 1 60); do
    local row rrc
    set +e
    row="$(resolve_instance_row "$target" "$GPU_SKU" 2>/dev/null)"
    rrc=$?
    set -e
    if [[ $rrc -ne 0 ]]; then
      echo "waiting for instance list... ($i/60)"
      sleep 2
      continue
    fi
    st="$(python3 -c "import json,sys; r=json.loads(sys.argv[1]); print(str(r.get('status') or r.get('state') or '').lower())" "$row")"
    if [[ "$st" == *pause* ]]; then
      die "failed resume: instance $target still/again Paused while waiting (status=$st)"
    fi
    if [[ "$st" == *run* ]]; then
      if jl_exec "$target" bash -lc 'echo READY_OK' 2>/dev/null | grep -q READY_OK; then
        validate_running_instance "$target" "${RESUME_OLD_ID:-}"
        echo "remote ready (instance $target gpu=$GPU_SKU)"
        return 0
      fi
    fi
    echo "waiting for remote readiness status=$st... ($i/60)"
    sleep 2
  done
  die "remote instance $target not ready"
}

resume_instance() {
  require_gpu_gate
  load_instance_id
  [[ -f "$SESSION_STARTED_FILE" ]] || die "session clock missing; call prepare_session_clock before resume"
  RESUME_OLD_ID="$INSTANCE_ID"
  RESUME_REBIND_EVIDENCE=""
  echo "Resuming instance $INSTANCE_ID with GPU_SKU=$GPU_SKU (rate=$RUPEES_PER_HOUR planning)..."
  local out new_id rc
  set +e
  # Proven CLI: jl resume <id> -g A100 -y --json
  out="$(jl_cmd resume "$INSTANCE_ID" -g "$GPU_SKU" -y --json 2>&1)"
  rc=$?
  set -e
  if [[ $rc -ne 0 ]]; then
    echo "resume returned rc=$rc out=${out:0:400}"
    # Hard fail flag (tests) or explicit error without machine_id → do not poll paused forever.
    if [[ -f "${MOCK_JL_DIR:-/nonexistent}/fail_resume" ]] || \
       echo "$out" | grep -qiE 'fail_resume|unable to resume|resume failed'; then
      die "jl resume failed for $INSTANCE_ID (GPU_SKU=$GPU_SKU)"
    fi
    # Try list; if still paused under OLD id and no replacement → failed resume.
    local list_out
    list_out="$(jl_cmd list --json 2>&1)" || die "jl list failed after resume: $list_out"
    python3 - "$INSTANCE_ID" "$list_out" "$GPU_SKU" <<'PY' || die "failed resume: instance still paused / not running"
import json, sys
old, raw, sku = sys.argv[1], sys.argv[2], sys.argv[3]
data = json.loads(raw)
rows = data if isinstance(data, list) else data.get("instances") or data.get("data") or [data]
# Any Running row with matching GPU that is not old? Accept as replacement candidate.
running = []
for r in rows:
    st = str(r.get("status") or r.get("state") or "").lower()
    gpu = str(r.get("gpu_type") or r.get("gpu") or r.get("gpu_sku") or "").upper()
    mid = str(r.get("machine_id") or r.get("id") or "")
    if "run" in st and sku.upper() in gpu:
        running.append(mid)
old_row = next((r for r in rows if str(r.get("machine_id") or r.get("id") or "") == old), None)
if old_row is not None:
    st = str(old_row.get("status") or old_row.get("state") or "").lower()
    if "pause" in st and not running:
        raise SystemExit(f"old instance {old} still paused and no Running {sku} replacement")
print("list_fallback_ok", running[:3])
PY
    out="$list_out"
  fi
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
m = re.search(r"Instance ID changed:\s*(\d+)\s*(?:->|\u2192)\s*(\d+)", raw)
if m:
    if m.group(1) == old:
        new = m.group(2)
    else:
        raise SystemExit(
            f"resume warning old id {m.group(1)} != resumed {old} (unrelated substitution)"
        )
print(new)
PY
)"
  if echo "$out" | grep -q "Instance ID changed" || [[ "$new_id" != "$INSTANCE_ID" ]]; then
    RESUME_REBIND_EVIDENCE="1"
  else
    RESUME_REBIND_EVIDENCE="same_id"
  fi
  # Do NOT persist old ID before resume. Validate Running+GPU first, then persist.
  if [[ "$new_id" != "$INSTANCE_ID" ]]; then
    echo "WARNING: instance ID changed $INSTANCE_ID -> $new_id (requested GPU_SKU=$GPU_SKU)"
  fi
  INSTANCE_ID="$new_id"
  wait_remote_ready
  persist_instance_id "$INSTANCE_ID"
}

deploy_and_verify() {
  local deploy_rc verify_rc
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
  deploy_rc=$?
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
  verify_rc=$?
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
  # Budget wall-clock from conservative planning rate; storage/provisioning counted in total spend.
  budget="$(python3 -c "print(int(round(3600*max(0.0, float('$BUDGET_RUPEES')-float('$STORAGE_RUPEES_EST')-float('$PROVISIONING_RUPEES_EST'))/float('$RUPEES_PER_HOUR'))))")"
  mkdir -p "$STATE_LOCAL"
  python3 - "$STATE_LOCAL/global_deadline.json" "$started" "$budget" "$COLLECT_RESERVE_SEC" \
    "$BUDGET_RUPEES" "$RUPEES_PER_HOUR" "$GPU_SKU" "$STORAGE_RUPEES_EST" "$PROVISIONING_RUPEES_EST" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
started = float(sys.argv[2]); budget = float(sys.argv[3]); reserve = float(sys.argv[4])
rupees = float(sys.argv[5]); rate = float(sys.argv[6]); sku = sys.argv[7]
storage = float(sys.argv[8]); prov = float(sys.argv[9])
if path.is_file():
    d = json.loads(path.read_text())
    # Never reset the same run's deadline/spend when resuming an interrupted run.
    if abs(float(d["started_unix"]) - started) < 0.5:
        print(f"reusing deadline {path} started_unix={started}")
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
    "rupees_per_hour_planning_conservative": rate,
    "rupees_per_hour_gst_inclusive": rate,
    "storage_rupees_est": storage,
    "provisioning_rupees_est": prov,
    "total_spend_ceiling_rupees": rupees,
    "gpu_sku": sku,
}
path.write_text(json.dumps(payload, indent=2) + "\n")
print(path, "inference_deadline_unix", payload["inference_deadline_unix"], "budget_s", budget)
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
    export EXPECTED_CACHE_ENTRIES='$EXPECTED_CACHE_ENTRIES'
    export MIN_REMOTE_HOME_FREE_BYTES='$MIN_REMOTE_HOME_FREE_BYTES'
    export PILOT_HOME_FLOOR_BYTES='$PILOT_HOME_FLOOR_BYTES'
    export PILOT_CACHE_SAFETY_MARGIN_BYTES='$PILOT_CACHE_SAFETY_MARGIN_BYTES'
    export RUN_ID='$RUN_ID'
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
  local rc
  while true; do
    set +e
    print_watch_line
    rc=$?
    # exit codes 0/2 are intentional terminal states (not errexit failures)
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
import hashlib, tarfile, sys
from pathlib import Path
required = [
  "plan.json","summary.json","runtime_report.json","s1_production_summary.json",
  "SHA256SUMS","cache/phase2_cache_meta.json","activation_verify.json",
]
aname = sys.argv[1]
with tarfile.open(aname, "r:gz") as tf:
    names = set(tf.getnames())
missing = [r for r in required if r not in names and "./"+r not in names]
if missing:
    raise SystemExit("archive missing: " + ",".join(missing))
# Verify scientific SHA256SUMS inside the archive against member bytes.
import io, tempfile, os
with tarfile.open(aname, "r:gz") as tf:
    sums_m = tf.getmember("SHA256SUMS") if "SHA256SUMS" in names else tf.getmember("./SHA256SUMS")
    sums_f = tf.extractfile(sums_m)
    assert sums_f is not None
    lines = sums_f.read().decode().splitlines()
    bad = []
    for line in lines:
        parts = line.split()
        if len(parts) < 2:
            continue
        digest, rel = parts[0], parts[-1]
        if rel in ("SHA256SUMS", "./SHA256SUMS"):
            continue
        key = rel if rel in names else ("./"+rel if "./"+rel in names else None)
        if key is None:
            bad.append("missing:"+rel)
            continue
        bio = tf.extractfile(tf.getmember(key))
        assert bio is not None
        got = hashlib.sha256(bio.read()).hexdigest()
        if got != digest:
            bad.append("mismatch:"+rel)
    if bad:
        raise SystemExit("inner SHA256SUMS failed: " + ",".join(bad[:12]))
print("required scientific members OK; inner SHA256SUMS verified")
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
  local brc drc size attempt ok
  load_instance_id
  local_disk_preflight
  mkdir -p "$LOCAL_FETCH_DIR"
  echo "Building remote scientific archive..."
  local size
  set +e
  size="$(build_remote_archive "$ARCHIVE_NAME" | tail -n 1 | tr -d '[:space:]')"
  brc=$?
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
    drc=$?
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
  mkdir -p "$STATE_LOCAL" "$LOCAL_FETCH_DIR"
  # Refuse contamination: unique JL_OUT must not already be READY unless resume.
  prepare_session_clock
  resume_instance
  deploy_and_verify
  upload_inputs_and_runner
  write_remote_deadline
  start_remote_tmux
  echo "Pilot started. Watch: $0 watch"
  echo "RUN_ID=$RUN_ID JL_OUT=$JL_OUT INSTANCE_ID=$INSTANCE_ID GPU_SKU=$GPU_SKU"
}

cmd_watch_until_terminal() {
  # Under `set -e`, a non-zero `return` can abort the whole script before the
  # caller captures $?. Keep errexit off around status capture + return.
  load_instance_id
  local rc
  while true; do
    set +e
    print_watch_line
    rc=$?
    if [[ $rc -eq 0 || $rc -eq 2 ]]; then
      return "$rc"
    fi
    sleep "$WATCH_INTERVAL_SEC"
  done
}

cmd_start_and_watch() {
  require_gpu_gate
  local_disk_preflight
  need "$JL_BIN"
  mkdir -p "$STATE_LOCAL" "$LOCAL_FETCH_DIR"
  prepare_session_clock
  resume_instance
  deploy_and_verify
  upload_inputs_and_runner
  write_remote_deadline
  start_remote_tmux
  local wrc
  set +e
  cmd_watch_until_terminal
  wrc=$?
  set -e
  # wrc captured after predeclared local (local alone would zero $?).
  if [[ $wrc -eq 2 ]]; then
    cmd_preserve_failure || true
    cmd_fetch_diagnostic || true
    if remote_has_scientific_outputs; then
      alert_preserve_no_pause "pilot FAILED with partial scientific outputs present"
      die "start-and-watch aborted on remote FAILED (outputs preserved; no automatic pause)"
    fi
    # Failed preflight / early failure with zero scientific outputs → pause GPU.
    echo "ALERT: remote FAILED with zero scientific outputs — collecting diagnostics and pausing"
    pause_instance
    die "start-and-watch aborted on remote FAILED before scientific outputs; GPU paused"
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
  export GPU_SKU=A100 RUPEES_PER_HOUR=99.40 BUDGET_RUPEES=40
  export RUN_ID=pilot_<sha7>   # unique; prevents cache contamination
  export FORCE_NEW_SESSION=1   # only when intentionally starting a new billing clock

  $0 status
  $0 dry-run-local
  $0 preflight-check
  $0 start-and-watch    # gated; jl resume OLD -g GPU_SKU; rebind ID; watch; fetch; pause
  $0 start
  $0 watch
  $0 fetch-results      # verify archive + inner SHA256SUMS then jl pause
  $0 preserve-failure

Default paused seed ID: $EXPECTED_INSTANCE_ID (lineage …→611230)
Durable remote out: $JL_OUT
Planning rate default: ₹99.40/h (conservative); collection reserve ${COLLECT_RESERVE_SEC}s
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
