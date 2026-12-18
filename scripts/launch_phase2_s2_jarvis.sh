#!/usr/bin/env bash
# Phase 2 S2 scientific interchange launcher.
# Non-colliding with S1 engineering pilot and S1 science directories.
# Does not modify launch_phase2_s1_jarvis.sh / remote_run_phase2_s1.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export DESIGN="${DESIGN:-production}"
export PINNED_IMPL_COMMIT="${PINNED_IMPL_COMMIT:-$(git rev-parse HEAD 2>/dev/null || echo nopin)}"
export RUN_ID="${RUN_ID:-s2_${PINNED_IMPL_COMMIT:0:7}}"
export STATE_LOCAL="${STATE_LOCAL:-$ROOT/store/runs/phase2_s2_jl/${RUN_ID}}"
export LOCAL_FETCH_DIR="${LOCAL_FETCH_DIR:-$ROOT/store/runs/phase2_s2_fetch/${RUN_ID}}"
export JL_OUT="${JL_OUT:-/home/cr_a/phase2_s2/runs/${RUN_ID}}"
export JL_TMP="${JL_TMP:-/tmp/phase2_s2/${RUN_ID}}"
export TMUX_SESSION="${TMUX_SESSION:-phase2_s2}"
export BUDGET_RUPEES="${BUDGET_RUPEES:-350}"
export GPU_SKU="${GPU_SKU:-A30}"
export RUPEES_PER_HOUR="${RUPEES_PER_HOUR:-38.88}"
export INSTANCE_ID="${INSTANCE_ID:-611230}"
export S1_DISCOVERY_SELECTION="${S1_DISCOVERY_SELECTION:-}"

die() { echo "error: $*" >&2; exit 1; }

cmd_commands() {
  cat <<EOF
S2 causal interchange (paths isolated from S1 pilot/science)

STATE_LOCAL=$STATE_LOCAL
JL_OUT=$JL_OUT
LOCAL_FETCH_DIR=$LOCAL_FETCH_DIR

CPU dry-run / mock:
  uv run rc phase2 s2-science-budget
  uv run rc phase2 s2-dry-run --out store/runs/phase2_s2_dry
  uv run rc phase2 s2-science-mock-tiny --out store/runs/phase2_s2_science_mock

GPU extract (PI-gated; confirmatory requires S1 discovery selection):
  export PINNED_IMPL_COMMIT=\$(git rev-parse HEAD)
  export ALLOW_PHASE2_S2_GPU_START=1
  export S1_DISCOVERY_SELECTION=store/runs/phase2_s1_science_probes/s1_discovery_selection.json
  # After jl resume + deploy of \$PINNED_IMPL_COMMIT on \$INSTANCE_ID:
  jl exec \$INSTANCE_ID -- bash -lc '
    export P1_OUT=$JL_OUT P1_TMP=$JL_TMP CHECKPOINT=SFT BUDGET_RUPEES=$BUDGET_RUPEES
    export S1_DISCOVERY_SELECTION=$S1_DISCOVERY_SELECTION ALLOW_CONFIRMATORY=1 N_PAIRS=40
    tmux new-session -d -s $TMUX_SESSION "bash $ROOT/scripts/remote_run_phase2_s2.sh"
  '
EOF
}

cmd_dry_run_local() {
  uv run rc phase2 s2-science-budget
  uv run rc phase2 s2-science-mock-tiny --out "$STATE_LOCAL/mock_tiny"
}

cmd_start() {
  [[ "${ALLOW_PHASE2_S2_GPU_START:-0}" == "1" ]] || die "set ALLOW_PHASE2_S2_GPU_START=1 (distinct from S1 gates)"
  [[ -n "${PINNED_IMPL_COMMIT:-}" ]] || die "PINNED_IMPL_COMMIT required"
  die "GPU start is PI-gated and not auto-executed from this pass; use './scripts/launch_phase2_s2_jarvis.sh commands' for exact remote tmux recipe (no silent start)"
}

mkdir -p "$STATE_LOCAL" "$LOCAL_FETCH_DIR"
case "${1:-commands}" in
  commands|help|-h|--help) cmd_commands ;;
  dry-run-local) cmd_dry_run_local ;;
  start|start-and-watch) cmd_start ;;
  *) die "unknown mode $1 (commands|dry-run-local|start)" ;;
esac
