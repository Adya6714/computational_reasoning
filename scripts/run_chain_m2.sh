#!/usr/bin/env bash
# Unattended E0 v3 + conflict chain.
# Usage:
#   bash scripts/run_chain_m2.sh
#   CHAIN_ROOT=/tmp/chain bash scripts/run_chain_m2.sh
#   CHAIN_DRY=1 CHAIN_ROOT=/tmp/chain bash scripts/run_chain_m2.sh
#
# Writes $CHAIN_ROOT/CHAIN_STEP (current step) and $CHAIN_ROOT/CHAIN_DONE (OK or FAIL:<step>).
# CHAIN_ROOT defaults to /home. Each step skips when its DONE marker exists.
# Score steps resume by item_id. Conflict steps resume per item when --resume is passed.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CHAIN_ROOT="${CHAIN_ROOT:-/home}"
MARKERS="${CHAIN_MARKERS:-$ROOT/store/runs/chain_m2}"
DEVICE="${DEVICE:-cuda}"
mkdir -p "$MARKERS" "$CHAIN_ROOT"

step() {
  printf '%s\n' "$1" > "$CHAIN_ROOT/CHAIN_STEP"
  echo "== $1 =="
}

fail() {
  printf 'FAIL:%s\n' "$1" > "$CHAIN_ROOT/CHAIN_DONE"
  echo "FAIL:$1" >&2
  exit 1
}

done_marker() {
  [[ -f "$MARKERS/$1.done" ]]
}

mark() {
  printf 'done\n' > "$MARKERS/$1.done"
}

run_step() {
  local name="$1"
  shift
  step "$name"
  if done_marker "$name"; then
    echo "skip $name: DONE marker exists"
    return 0
  fi
  if ! "$@"; then
    fail "$name"
  fi
  mark "$name"
}

sha_items() {
  uv run python - <<'PY'
from pathlib import Path
from rc.common.hashing import sha256_file
path = Path("store/dev_v3/items.jsonl.zst")
print(f"sha256 items.jsonl.zst: {sha256_file(path)}")
PY
}

gen_items() {
  if [[ -f store/dev_v3/items.jsonl.zst ]]; then
    echo "store/dev_v3/items.jsonl.zst already exists; printing sha256"
    sha_items
    return 0
  fi
  uv run rc gen e0-items-v3 --config configs/gen/e0_dev_v3.yaml --n 1920 --seed 301 --out store/dev_v3 --dry-run
  sha_items
}

score_campaign() {
  local config="$1"
  local out="$2"
  uv run rc run score --config "$config" --device "$DEVICE" --out "$out"
}

analyse_run() {
  local run_dir="$1"
  local out="$2"
  if [[ -f "$out/e0_v3_analysis.json" ]]; then
    echo "analysis output already present at $out"
    return 0
  fi
  uv run rc analyse e0-v3 --runs "$run_dir" --out "$out"
}

persist_count() {
  uv run python - <<'PY'
import json
from pathlib import Path
persist = {"stale_note", "stale_plus_recipient_update", "stale_plus_donor_update"}
n = 0
path = Path("store/runs/e0_v3_qwen/results.jsonl")
for line in path.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if row.get("pair_role") == "none":
        continue
    if row.get("outcome") in persist:
        n += 1
print(n)
PY
}

trap 'fail "${CURRENT_STEP:-unknown}"' ERR

CURRENT_STEP=gen
run_step gen gen_items

if [[ "${CHAIN_DRY:-}" == "1" ]]; then
  step dry
  sha_items
  printf 'OK\n' > "$CHAIN_ROOT/CHAIN_DONE"
  echo "CHAIN_DONE OK (dry run stopped after item generation)"
  exit 0
fi

CURRENT_STEP=qwen_score
run_step qwen_score score_campaign configs/campaigns/e0_v3_qwen.yaml store/runs/e0_v3_qwen

CURRENT_STEP=qwen_analyse
run_step qwen_analyse analyse_run store/runs/e0_v3_qwen store/runs/e0_v3_qwen_analysis

CURRENT_STEP=persist_gate
step persist_gate
if ! done_marker persist_gate; then
  N_PERSIST="$(persist_count)"
  echo "Qwen v3 PERSIST items: $N_PERSIST"
  if [[ "$N_PERSIST" -lt 60 ]]; then
    printf 'FAIL:persist_gate\n' > "$CHAIN_ROOT/CHAIN_DONE"
    echo "STOP: Qwen v3 PERSIST items < 60 (found $N_PERSIST). Conflict stages were not started."
    exit 2
  fi
  mark persist_gate
else
  echo "skip persist_gate: DONE marker exists"
fi

CURRENT_STEP=conflict_knockout
run_step conflict_knockout uv run rc e2 conflict-knockout \
  --config configs/campaigns/e2_conflict.yaml \
  --e0-results store/runs/e0_v3_qwen/results.jsonl \
  --items store/dev_v3 \
  --behaviour persist \
  --device "$DEVICE" \
  --resume \
  --out store/runs/e2_conflict_persist_knockout

CURRENT_STEP=conflict_interchange
run_step conflict_interchange uv run rc e2 conflict-interchange \
  --config configs/campaigns/e2_conflict.yaml \
  --e0-results store/runs/e0_v3_qwen/results.jsonl \
  --items store/dev_v3 \
  --behaviour persist \
  --layers 22,22-24 \
  --answer-span \
  --device "$DEVICE" \
  --resume \
  --out store/runs/e2_conflict_attn_interchange

CURRENT_STEP=conflict_heads
run_step conflict_heads uv run rc e2 conflict-heads \
  --config configs/campaigns/e2_conflict.yaml \
  --e0-results store/runs/e0_v3_qwen/results.jsonl \
  --items store/dev_v3 \
  --behaviour persist \
  --role note \
  --layers 19-24 \
  --max-items 120 \
  --device "$DEVICE" \
  --resume \
  --out store/runs/e2_conflict_heads

CURRENT_STEP=olmo_sft_score
run_step olmo_sft_score score_campaign configs/campaigns/e0_v3_olmo_sft.yaml store/runs/e0_v3_olmo_sft
CURRENT_STEP=olmo_sft_analyse
run_step olmo_sft_analyse analyse_run store/runs/e0_v3_olmo_sft store/runs/e0_v3_olmo_sft_analysis

CURRENT_STEP=olmo_dpo_score
run_step olmo_dpo_score score_campaign configs/campaigns/e0_v3_olmo_dpo.yaml store/runs/e0_v3_olmo_dpo
CURRENT_STEP=olmo_dpo_analyse
run_step olmo_dpo_analyse analyse_run store/runs/e0_v3_olmo_dpo store/runs/e0_v3_olmo_dpo_analysis

CURRENT_STEP=olmo_rlvr_score
run_step olmo_rlvr_score score_campaign configs/campaigns/e0_v3_olmo_rlvr.yaml store/runs/e0_v3_olmo_rlvr
CURRENT_STEP=olmo_rlvr_analyse
run_step olmo_rlvr_analyse analyse_run store/runs/e0_v3_olmo_rlvr store/runs/e0_v3_olmo_rlvr_analysis

step done
printf 'OK\n' > "$CHAIN_ROOT/CHAIN_DONE"
echo "CHAIN_DONE OK"
