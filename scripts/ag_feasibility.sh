#!/usr/bin/env bash
# 1–2 graph AG GPU probe instructions. Does not start the full 40-graph campaign.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python - <<'PY'
from rc.exp.phase1.ag import feasibility_report, gpu_feasibility_command
import json
print(json.dumps({k: v for k, v in feasibility_report().items() if k != "feasibility_command"}, indent=2))
print("---")
print(gpu_feasibility_command())
PY
