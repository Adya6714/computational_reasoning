#!/usr/bin/env bash
# Phase 2 S1 SCIENTIFIC production launcher.
#
# CRITICAL: Does not share run directories, manifests, tmux sessions, or local
# state with the engineering pilot launcher (launch_phase2_s1_jarvis.sh).
# Do not modify the engineering launcher/remote worker while a pilot is running.
#
# Gate: ALLOW_PHASE2_SCIENCE_GPU_START=1 (distinct from engineering gate).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# --- Non-overlapping scientific defaults (override engineering paths) ---
export DESIGN="${DESIGN:-production}"
export PINNED_IMPL_COMMIT="${PINNED_IMPL_COMMIT:-}"
export RUN_ID="${RUN_ID:-science_${PINNED_IMPL_COMMIT:-nopin}}"
export STATE_LOCAL="${STATE_LOCAL:-$ROOT/store/runs/phase2_s1_science/${RUN_ID}}"
export LOCAL_FETCH_DIR="${LOCAL_FETCH_DIR:-$ROOT/store/runs/phase2_s1_science_fetch/${RUN_ID}}"
export INSTANCE_ID_FILE="${INSTANCE_ID_FILE:-$ROOT/store/runs/phase2_s1_science/instance_id.txt}"
export JL_OUT="${JL_OUT:-/home/cr_a/phase2_s1_science/runs/${RUN_ID}}"
export JL_TMP="${JL_TMP:-/tmp/phase2_s1_science/${RUN_ID}}"
export TMUX_SESSION="${TMUX_SESSION:-phase2_s1_science}"
export BUDGET_RUPEES="${BUDGET_RUPEES:-210}"
export STORAGE_RUPEES_EST="${STORAGE_RUPEES_EST:-5}"
export PROVISIONING_RUPEES_EST="${PROVISIONING_RUPEES_EST:-2}"
export EXPECTED_CACHE_ENTRIES="${EXPECTED_CACHE_ENTRIES:-256}"
export MANIFEST_LOCAL="${MANIFEST_LOCAL:-$STATE_LOCAL/manifest.json}"
export GPU_SKU="${GPU_SKU:-A30}"
export RUPEES_PER_HOUR="${RUPEES_PER_HOUR:-38.88}"
export MIN_REMOTE_HOME_FREE_BYTES="${MIN_REMOTE_HOME_FREE_BYTES:-$((8 * 1024 * 1024 * 1024))}"

# Map science gate → engineering script gate without sharing pilot env files.
if [[ "${ALLOW_PHASE2_SCIENCE_GPU_START:-0}" == "1" ]]; then
  export ALLOW_PHASE2_GPU_START=1
else
  export ALLOW_PHASE2_GPU_START=0
fi

mkdir -p "$STATE_LOCAL" "$(dirname "$INSTANCE_ID_FILE")" "$LOCAL_FETCH_DIR"

case "${1:-}" in
  commands|help|-h|--help)
    cat <<EOF
S1 scientific production launcher (non-colliding with engineering pilot).

Paths:
  STATE_LOCAL=$STATE_LOCAL
  JL_OUT=$JL_OUT
  LOCAL_FETCH_DIR=$LOCAL_FETCH_DIR
  INSTANCE_ID_FILE=$INSTANCE_ID_FILE
  TMUX_SESSION=$TMUX_SESSION

CPU prep:
  uv run rc phase2 s1-science-dry-run --out store/runs/phase2_s1_science_dry
  uv run rc phase2 s1-build-manifest --source counterfactual --design production \\
    --exclude-pilot-families --pilot-manifest store/runs/phase2_s1_jl/pilot_manifest.json \\
    --out $MANIFEST_LOCAL

GPU (PI-gated; do not run until authorized):
  export PINNED_IMPL_COMMIT=\$(git rev-parse HEAD)
  export ALLOW_PHASE2_SCIENCE_GPU_START=1
  export FORCE_NEW_SESSION=1
  ./scripts/launch_phase2_s1_science_jarvis.sh start-and-watch

Probe analysis (CPU on fetched cache; non-confirmatory by default):
  uv run rc phase2 s1-science-probes --cache \$JL_OUT/cache --manifest \$MANIFEST_LOCAL \\
    --out store/runs/phase2_s1_science_probes
EOF
    exit 0
    ;;
esac

# Refuse if caller still points at engineering pilot directories.
case "$STATE_LOCAL$JL_OUT$LOCAL_FETCH_DIR" in
  *phase2_s1_jl*|*"/phase2_s1/runs/"*)
    echo "error: science launcher refusing engineering-pilot path collision" >&2
    echo "  STATE_LOCAL=$STATE_LOCAL" >&2
    echo "  JL_OUT=$JL_OUT" >&2
    exit 1
    ;;
esac

exec "$ROOT/scripts/launch_phase2_s1_jarvis.sh" "$@"
