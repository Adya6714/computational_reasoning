#!/usr/bin/env bash
# Phase 2 S1 JarvisLabs launcher skeleton (Phase 1 conventions).
# NEVER downloads weights. NEVER auto-starts GPUs from Mac in this revision.
#
# Modes: status | dry-run-local | commands | preflight-check
# Explicit GPU start is refused until PI authorizes (ALLOW_PHASE2_GPU_START=1
# alone is insufficient without PINNED_IMPL_COMMIT and a future remote script).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
JL_BIN="${JL_BIN:-jl}"
JL_PYTHON="${JL_PYTHON:-/home/cr_a/.venv/bin/python}"
JL_REPO="${JL_REPO:-/home/cr_a}"
RUPEES_PER_HOUR="${RUPEES_PER_HOUR:-84.24}"
BUDGET_RUPEES="${BUDGET_RUPEES:-350}"
GPU_SKU="${GPU_SKU:-A100}"
MODE="${1:-status}"

die() { echo "error: $*" >&2; exit 1; }

case "$MODE" in
  status)
    echo "phase2_s1 launcher status"
    echo "  RUPEES_PER_HOUR_GST_INCLUSIVE=$RUPEES_PER_HOUR"
    echo "  BUDGET_RUPEES=$BUDGET_RUPEES"
    echo "  GPU_SKU=$GPU_SKU"
    echo "  JL_PYTHON=$JL_PYTHON"
    echo "  JL_REPO=$JL_REPO"
    echo "  PINNED_IMPL_COMMIT=${PINNED_IMPL_COMMIT:-unset}"
    echo "  GPU_START=REFUSED (no GPU in this pass)"
    ;;
  dry-run-local)
    command -v uv >/dev/null || die "uv required for local dry-run"
    uv run rc phase2 billing
    uv run rc phase2 s1-dry-run --design pilot
    uv run rc phase2 s1-endpoint
    ;;
  commands)
    uv run rc phase2 commands
    ;;
  preflight-check)
    [[ -n "${PINNED_IMPL_COMMIT:-}" ]] || die "set PINNED_IMPL_COMMIT"
    echo "preflight-check: would verify remote $JL_PYTHON and pins on host (not executed; no GPU)"
    echo "OK local: refuse start"
    ;;
  start|start-and-watch)
    die "GPU start refused in this revision (NO GPUs). Re-enable only after PI gate."
    ;;
  *)
    die "unknown mode $MODE (status|dry-run-local|commands|preflight-check)"
    ;;
esac
