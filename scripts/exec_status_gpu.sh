#!/usr/bin/env bash
# GPU session for exec_status scoring and the Qwen3-4B-Base mechanism grid.
# This file is the command list. The CPU build does not execute it.
# Requires a signed freeze named by each campaign (requires_freeze: G0-v2) before any CUDA spend.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ ! -f store/exec_status/items.jsonl.zst ]]; then
  uv run rc gen exec-status --config configs/gen/exec_status.yaml --n-per-tier 24 --seed 401 \
    --out store/exec_status
fi

find configs/campaigns -name 'exec_status_*.yaml' ! -name 'exec_status_mech_*' | sort | while IFS= read -r cfg; do
  name="$(basename "${cfg}" .yaml)"
  uv run rc run score --config "${cfg}" --device cuda --offline --out "store/runs/${name}"
  uv run rc analyse exec-status --runs "store/runs/${name}"
done

uv run rc exec-status run --config configs/campaigns/exec_status_mech_qwen3_4b_base.yaml \
  --device cuda --offline --out store/runs/exec_status_mech_qwen3_4b_base
