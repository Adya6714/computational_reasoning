#!/usr/bin/env bash
# Budget-aware Phase 2 planner. NEVER starts GPUs. NEVER downloads weights.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PY:-}"
if [[ -x /home/cr_a/.venv/bin/python ]]; then
  PY=/home/cr_a/.venv/bin/python
elif [[ -z "${PY}" ]]; then
  PY="$(command -v uv >/dev/null && echo "uv run python" || echo python3)"
fi
echo "phase2 budget check (CPU only); python=${PY}"
if [[ "${PY}" == "uv run python" ]]; then
  uv run rc phase2 estimate all
  uv run rc phase2 pins
else
  # shellcheck disable=SC2086
  ${PY} -m rc phase2 estimate all
  ${PY} -m rc phase2 pins
fi
echo "OK: no GPU started"
