#!/usr/bin/env bash
# Phase 2 S3 developmental analysis launcher (CPU-primary on S1 caches).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export RUN_ID="${RUN_ID:-s3_$(git rev-parse --short HEAD 2>/dev/null || echo nopin)}"
export STATE_LOCAL="${STATE_LOCAL:-$ROOT/store/runs/phase2_s3/${RUN_ID}}"
export S1_CACHE="${S1_CACHE:-}"

mkdir -p "$STATE_LOCAL"
case "${1:-commands}" in
  commands|help|-h|--help)
    cat <<EOF
S3 analysis (reuse S1 caches; no weight download)

CPU:
  uv run rc phase2 s3-science-budget
  uv run rc phase2 s3-dry-run --out store/runs/phase2_s3_dry
  uv run rc phase2 s3-science-analysis \\
    --cache \$S1_CACHE \\
    --out $STATE_LOCAL \\
    --checkpoint-a SFT --checkpoint-b final \\
    --layer 16 --site use

Optional causal confirm delta from S2:
  --s2-causal-delta <float>

GPU: not required for primary S3; S2 confirm uses launch_phase2_s2_jarvis.sh
EOF
    ;;
  dry-run-local)
    uv run rc phase2 s3-science-budget
    uv run rc phase2 s3-dry-run --out "$STATE_LOCAL/dry"
    ;;
  *)
    echo "error: unknown mode $1" >&2
    exit 1
    ;;
esac
