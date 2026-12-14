#!/usr/bin/env bash
# P1 Panel A GPU pilot launcher (Mac → JarvisLabs).
# Does NOT auto-start production. Does NOT download model weights by default.
# Do not execute generation on the Mac; this script orchestrates the remote host.
#
# Usage (examples):
#   ./scripts/launch_p1_pilot_jarvis.sh preflight
#   ./scripts/launch_p1_pilot_jarvis.sh run-pilot
#   ./scripts/launch_p1_pilot_jarvis.sh watch
#   ./scripts/launch_p1_pilot_jarvis.sh fetch-results
#
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# ---- configurable (env overrides) ----
JL_HOST="${JL_HOST:-}"                      # user@host or SSH alias
JL_REPO="${JL_REPO:-/home/cr_a}"
JL_PYTHON="${JL_PYTHON:-/home/cr_a/.venv/bin/python}"
JL_HF_CACHE="${JL_HF_CACHE:-/home/.cache/huggingface/hub}"
JL_TMP="${JL_TMP:-/tmp/p1_pilot}"
JL_OUT="${JL_OUT:-/tmp/p1_pilot/runs/p1_pilot_a}"
JL_PANEL_REL="${JL_PANEL_REL:-research/p1/outputs/datasets/panel_a}"
JL_PRED_REL="${JL_PRED_REL:-research/p1/outputs/predictors}"
PINNED_IMPL_COMMIT="${PINNED_IMPL_COMMIT:-}"  # set after push; verified on host
FREEZE_NAME="${FREEZE_NAME:-P1-replication}"
GPU_SKU="${GPU_SKU:-A100-40GB}"
TMUX_SESSION="${TMUX_SESSION:-p1_pilot}"
LOCAL_FETCH_DIR="${LOCAL_FETCH_DIR:-$ROOT/store/runs/p1_pilot_a_fetch}"
MIN_LOCAL_FREE_GB="${MIN_LOCAL_FREE_GB:-2}"
ARCHIVE_NAME="p1_pilot_results.tar.zst"

die() { echo "error: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "missing command: $1"; }

need ssh
need rsync
need shasum
need python3

ssh_jl() {
  [[ -n "$JL_HOST" ]] || die "set JL_HOST (e.g. export JL_HOST=user@jarvis-host)"
  ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new "$JL_HOST" "$@"
}

remote() {
  ssh_jl "cd '$JL_REPO' && $*"
}

check_local_disk() {
  local free
  free="$(python3 -c "import shutil; print(shutil.disk_usage('.').free / 1024**3)")"
  python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)" \
    "$free" "$MIN_LOCAL_FREE_GB" \
    || die "local free disk ${free} GB < ${MIN_LOCAL_FREE_GB} GB; refuse download"
}

verify_impl_commit() {
  local want got
  want="${PINNED_IMPL_COMMIT}"
  [[ -n "$want" ]] || die "set PINNED_IMPL_COMMIT to the validated implementation SHA before launch"
  got="$(remote "git rev-parse HEAD")"
  [[ "$got" == "$want" ]] || die "host HEAD $got != PINNED_IMPL_COMMIT $want"
  echo "impl commit OK: $got"
}

verify_freeze() {
  remote "$JL_PYTHON - <<'PY'
from pathlib import Path
import json
root = Path('.')
ledger = root / 'prereg' / 'ledger.jsonl'
name = '${FREEZE_NAME}'
ok = False
for line in ledger.read_text().splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if row.get('name') == name or row.get('freeze') == name:
        ok = True
        break
# Also accept tag-style entries
if not ok:
    text = ledger.read_text()
    ok = name in text
raise SystemExit(0 if ok else 1)
PY" || die "frozen protocol ${FREEZE_NAME} not found in prereg/ledger.jsonl on host"
  echo "freeze OK: $FREEZE_NAME"
}

upload_pilot_inputs() {
  echo "Uploading pilot panel + predictors (checksummed)…"
  ssh_jl "mkdir -p '$JL_REPO/$JL_PANEL_REL' '$JL_REPO/$JL_PRED_REL' '$JL_TMP' '$JL_OUT'"
  rsync -az --checksum \
    "$ROOT/$JL_PANEL_REL/pilot/" \
    "$JL_HOST:$JL_REPO/$JL_PANEL_REL/pilot/"
  rsync -az --checksum \
    "$ROOT/$JL_PRED_REL/predictors.json" \
    "$ROOT/$JL_PRED_REL/predictors.sha256" \
    "$JL_HOST:$JL_REPO/$JL_PRED_REL/"
  remote "$JL_PYTHON - <<'PY'
from pathlib import Path
from hashlib import sha256
panel = Path('${JL_PANEL_REL}/pilot')
for rel in ('items.jsonl.zst', 'roster.csv'):
    p = panel / rel
    assert p.is_file(), p
    print(rel, sha256(p.read_bytes()).hexdigest())
pred = Path('${JL_PRED_REL}/predictors.json')
print('predictors.json', sha256(pred.read_bytes()).hexdigest())
want = Path('${JL_PRED_REL}/predictors.sha256').read_text().split()[0]
got = sha256(pred.read_bytes()).hexdigest()
assert want == got, (want, got)
print('predictor checksum OK')
PY"
}

cmd_preflight() {
  verify_impl_commit
  verify_freeze
  upload_pilot_inputs
  remote "export HF_HOME='${JL_HF_CACHE%/hub}' TRANSFORMERS_CACHE='${JL_HF_CACHE}' TMPDIR='$JL_TMP' RC_P1_REQUIRE_REAL=1 && \
    mkdir -p '$JL_OUT' && \
    '$JL_PYTHON' -m rc.exp.phase1.p1_pilot_cli preflight \
      --panel '$JL_PANEL_REL' \
      --out '$JL_OUT' \
      --predictor-dir '$JL_PRED_REL'"
}

cmd_run_pilot() {
  verify_impl_commit
  verify_freeze
  upload_pilot_inputs
  # Detached tmux: three stages sequentially; preserve failures.
  remote "tmux has-session -t '$TMUX_SESSION' 2>/dev/null && echo 'tmux session exists: $TMUX_SESSION (use watch)' && exit 0; \
    mkdir -p '$JL_OUT' '$JL_TMP/logs' && \
    tmux new-session -d -s '$TMUX_SESSION' bash -lc \"
      set -euo pipefail
      cd '$JL_REPO'
      export HF_HOME='${JL_HF_CACHE%/hub}'
      export TRANSFORMERS_CACHE='${JL_HF_CACHE}'
      export TMPDIR='$JL_TMP'
      export RC_P1_REQUIRE_REAL=1
      LOG='$JL_TMP/logs'
      echo GPU_SKU=$GPU_SKU
      '$JL_PYTHON' -m rc.exp.phase1.p1_pilot_cli preflight --panel '$JL_PANEL_REL' --out '$JL_OUT' --predictor-dir '$JL_PRED_REL' \
        2>&1 | tee \"\$LOG/preflight.log\"
      '$JL_PYTHON' -m rc.exp.phase1.p1_pilot_cli run --panel '$JL_PANEL_REL' --out '$JL_OUT' --predictor-dir '$JL_PRED_REL' \
        --stage sft_dpo --require-real --tmp-root '$JL_TMP' --device cuda \
        2>&1 | tee \"\$LOG/sft_dpo.log\"
      '$JL_PYTHON' -m rc.exp.phase1.p1_pilot_cli run --panel '$JL_PANEL_REL' --out '$JL_OUT' --predictor-dir '$JL_PRED_REL' \
        --stage lock_predictions \
        2>&1 | tee \"\$LOG/lock_predictions.log\"
      '$JL_PYTHON' -m rc.exp.phase1.p1_pilot_cli run --panel '$JL_PANEL_REL' --out '$JL_OUT' --predictor-dir '$JL_PRED_REL' \
        --stage final_score --require-real --tmp-root '$JL_TMP' --device cuda \
        2>&1 | tee \"\$LOG/final_score.log\"
      echo PILOT_COMPLETE | tee \"\$LOG/complete.marker\"
      # Do NOT start production.
    \""
  echo "Started tmux session $TMUX_SESSION on $JL_HOST"
  echo "Watcher: $0 watch"
}

cmd_watch() {
  # Watcher-only: do not relaunch experiments.
  remote "tmux has-session -t '$TMUX_SESSION' 2>/dev/null || { echo 'no session $TMUX_SESSION'; ls -la '$JL_TMP/logs' 2>/dev/null || true; exit 1; }"
  echo "---- last log lines ----"
  remote "tail -n 40 '$JL_TMP/logs/'*.log 2>/dev/null || true"
  echo "---- stage markers ----"
  remote "ls -la '$JL_OUT'/stage_* 2>/dev/null || true; ls -la '$JL_TMP/logs' 2>/dev/null || true"
  echo "(attach: ssh $JL_HOST -t tmux attach -t $TMUX_SESSION)"
}

cmd_fetch_results() {
  check_local_disk
  mkdir -p "$LOCAL_FETCH_DIR"
  # Compact scientific archive: exclude weights and regenerable HF caches.
  remote "cd '$JL_OUT' && tar --exclude='*.safetensors' --exclude='hf' --exclude='cache' -cf - . \
    | zstd -T0 -19 > '$JL_TMP/$ARCHIVE_NAME' && \
    sha256sum '$JL_TMP/$ARCHIVE_NAME' > '$JL_TMP/$ARCHIVE_NAME.sha256'"
  rsync -az --progress \
    "$JL_HOST:$JL_TMP/$ARCHIVE_NAME" \
    "$JL_HOST:$JL_TMP/$ARCHIVE_NAME.sha256" \
    "$LOCAL_FETCH_DIR/"
  (
    cd "$LOCAL_FETCH_DIR"
    shasum -a 256 -c "$ARCHIVE_NAME.sha256" || die "archive SHA256 mismatch"
  )
  echo "Archive verified at $LOCAL_FETCH_DIR/$ARCHIVE_NAME"
  echo "AUTOMATIC PAUSE: inspect results before any production decision."
  echo "Production must NOT be started by this launcher."
}

cmd_preserve_failure() {
  remote "mkdir -p '$JL_TMP/failure' && \
    cp -a '$JL_OUT' '$JL_TMP/failure/out_\$(date -u +%Y%m%dT%H%M%SZ)' 2>/dev/null || true; \
    cp -a '$JL_TMP/logs' '$JL_TMP/failure/logs_\$(date -u +%Y%m%dT%H%M%SZ)' 2>/dev/null || true; \
    ls -la '$JL_TMP/failure'"
}

usage() {
  cat <<EOF
P1 JarvisLabs pilot launcher (no production auto-start)

  export JL_HOST=user@host
  export PINNED_IMPL_COMMIT=<implementation sha>

  $0 preflight         # upload inputs + remote preflight
  $0 run-pilot         # detached tmux three-stage pilot (A100 40GB)
  $0 watch             # watcher-only (no relaunch)
  $0 fetch-results     # compact archive + SHA256; then pause
  $0 preserve-failure  # copy out/logs under /tmp failure/

Resume: if tmux session exists, run-pilot refuses to duplicate; use watch.
Changed instance ID: set JL_HOST to the new host and re-run preflight.
EOF
}

main() {
  local cmd="${1:-}"
  case "$cmd" in
    preflight) cmd_preflight ;;
    run-pilot) cmd_run_pilot ;;
    watch) cmd_watch ;;
    fetch-results) cmd_fetch_results ;;
    preserve-failure) cmd_preserve_failure ;;
    ""|-h|--help|help) usage ;;
    *) die "unknown command: $cmd" ;;
  esac
}

main "$@"
