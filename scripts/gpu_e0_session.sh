#!/usr/bin/env bash
# First GPU session for E0 on Qwen3-4B (runbook S5 / S6).
# Stage 0: Qwen3-0.6B dress rehearsal (`make rehearse`). STOP before loading Qwen3-4B if any stage fails.
# Refuses a dirty tree. Never runs jl destroy; only PRINTs the destroy and jl download commands.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Session log outside the repo by default ($HOME/e0_session.log). Override with E0_LOG=/path.
E0_LOG_FILE="${E0_LOG:-$HOME/e0_session.log}"
if [[ -z "${E0_SESSION_TEE:-}" ]]; then
  export E0_SESSION_TEE=1
  mkdir -p "$(dirname "$E0_LOG_FILE")"
  # shellcheck disable=SC2094
  exec > >(tee -a "$E0_LOG_FILE") 2>&1
  echo "session log: $E0_LOG_FILE"
fi

if [[ -n "$(git status --porcelain)" ]]; then
  echo "refused: dirty git tree; commit or stash before a GPU session" >&2
  git status --porcelain >&2
  exit 1
fi

stage_begin() {
  STAGE_NAME="$1"
  STAGE_T0="$(date +%s)"
  echo "== ${STAGE_NAME} =="
}

stage_ok() {
  local elapsed=$(( $(date +%s) - STAGE_T0 ))
  echo "STAGE ${STAGE_NAME} OK ${elapsed}s"
}

stage_begin "nvidia-smi"
nvidia-smi
stage_ok

stage_begin "uv sync"
uv sync
stage_ok

stage_begin "rehearse"
export REHEARSE_DEVICE="${REHEARSE_DEVICE:-cuda}"
export REHEARSE_ONLINE="${REHEARSE_ONLINE:-1}"
if ! make rehearse; then
  echo "STOPPED: stage 0 rehearsal failed; not loading Qwen3-4B" >&2
  exit 1
fi
stage_ok

stage_begin "resolve Qwen3-4B commit hash"
QWEN_HASH="$(
  uv run python - <<'PY'
from pathlib import Path
import yaml
from huggingface_hub import HfApi, try_to_load_from_cache

cfg = yaml.safe_load(Path("configs/models/qwen3-4b.yaml").read_text(encoding="utf-8"))
hf_id = cfg["hf_id"]
rev = str(cfg.get("revision") or "")
# Prefer a pinned 40-char sha already in the YAML; else the tokenizer pin; else Hub tip.
import re
sha_re = re.compile(r"^[0-9a-f]{40}$")
if sha_re.match(rev):
    print(rev)
elif sha_re.match(str(cfg.get("tokenizer_revision") or "")):
    # Model weights may still be unpinned; print what we will resolve from Hub.
    try:
        info = HfApi().model_info(hf_id)
    except Exception as exc:  # noqa: BLE001
        print(f"UNRESOLVED ({type(exc).__name__}: {exc})")
    else:
        print(info.sha)
else:
    try:
        info = HfApi().model_info(hf_id)
    except Exception as exc:  # noqa: BLE001
        cached = try_to_load_from_cache(hf_id, "config.json")
        print(f"UNRESOLVED ({type(exc).__name__}); cache={cached}")
    else:
        print(info.sha)
PY
)"
echo "Qwen3-4B commit: $QWEN_HASH"
stage_ok

stage_begin "test-gpu"
make test-gpu
stage_ok

SMOKE_OUT="store/runs/e0_gpu_smoke50"
mkdir -p store/e0_dev store/runs
if [[ ! -f store/e0_dev/items.jsonl.zst && ! -f store/e0_dev/items.jsonl ]]; then
  echo "== gen e0-items (n=50) for smoke =="
  uv run rc gen e0-items --n 50 --seed 0 --split dev --out store/e0_dev_smoke50
  E0_ITEMS="store/e0_dev_smoke50"
else
  E0_ITEMS="store/e0_dev"
fi

echo
echo "======== Expected stage durations (A100, rough) ========"
echo "  nvidia-smi / uv sync:           ~1–2 min"
echo "  rehearse (Qwen3-0.6B):          ~20–40 min"
echo "  resolve Qwen3-4B hash:          <1 min"
echo "  test-gpu:                       ~5–10 min"
echo "  smoke 50 items:                 ~5 min"
echo "  full E0 (1,200 items):          ~55–70 min (~0.91 A100-h)"
echo "  sha256 checksums:               <1 min"
echo "======== end expected durations ========"
echo

stage_begin "E0 smoke 50"
uv run rc run score --config configs/campaigns/e0_round1.yaml \
  --items "$E0_ITEMS" --n 50 --out "$SMOKE_OUT"

if ! uv run rc analyse waterfall --run "$SMOKE_OUT"; then
  echo "STOPPED: smoke format failures > 10%; not running full E0" >&2
  exit 1
fi
stage_ok

stage_begin "full E0 round 1"
FULL_OUT="store/runs/e0_r1"
uv run rc run score --config configs/campaigns/e0_round1.yaml --out "$FULL_OUT"
stage_ok

stage_begin "sha256 checksums"
(
  cd "$FULL_OUT"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
  sha256sum -c SHA256SUMS
)
stage_ok

INSTANCE="${JL_INSTANCE:-<instance>}"
LAPTOP_LOGS="${RC_LOGS_DIR:-$HOME/rc_logs/e0_r1}"

echo
echo "======== COPY THESE; DO NOT AUTO-RUN DESTROY ========"
echo "jl download ${INSTANCE} ${PWD}/${FULL_OUT} ${LAPTOP_LOGS} -r"
echo "cd ${LAPTOP_LOGS} && sha256sum -c SHA256SUMS"
echo "jl destroy ${INSTANCE}"
echo "======== END PRINTED COMMANDS ========"
