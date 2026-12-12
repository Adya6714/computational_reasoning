#!/usr/bin/env bash
# Stage 1: for each model, score exec_status_v3, exec_status_short, and the embedded
# single-digit set, then run rc analyse exec-status.
#
#   bash scripts/run_exec_status_stage1.sh
#
# Pinned revisions download: score and analyse commands do not force the local cache.
# STAGE1_ROOT defaults to /home. Writes $STAGE1_ROOT/STAGE1_DONE (OK or FAIL:<step>)
# and $STAGE1_ROOT/STAGE1_STEP. Per-model DONE markers live under
# store/runs/exec_status_stage1/<model>.done. A rerun skips a model whose marker
# exists; score folders resume by item_id.
# llama3.1-8b-instruct is skipped, with a message, when the gated repo denies access.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

STAGE1_ROOT="${STAGE1_ROOT:-/home}"
MARKERS="${STAGE1_MARKERS:-$ROOT/store/runs/exec_status_stage1}"
DEVICE="${DEVICE:-cuda}"
mkdir -p "$MARKERS" "$STAGE1_ROOT"

fail() {
  printf 'FAIL:%s\n' "$1" > "$STAGE1_ROOT/STAGE1_DONE"
  echo "FAIL:$1" >&2
  exit 1
}

MODELS=(
  qwen3-4b
  qwen3-4b-base
  olmo3-7b-think-sft
  olmo3-7b-think-dpo
  olmo3-7b-think
  olmo3-7b-base
  qwen3-0.6b
  qwen3-1.7b
  qwen3-8b
  llama3.1-8b-instruct
)

gen_set() {
  local name="$1" cfg="$2" out="$3"
  shift 3
  if [[ -f "${out}/items.jsonl.zst" ]]; then
    echo "have ${out}/items.jsonl.zst"
    return 0
  fi
  uv run rc gen exec-status --config "$cfg" --n-per-tier 80 --out "$out" "$@" || fail "gen:${name}"
}

gen_set short configs/gen/exec_status.yaml store/exec_status_short --set short --seed 401
gen_set v3 configs/gen/exec_status_v3.yaml store/exec_status_v3 --set v3 --seed 401
gen_set digit configs/gen/exec_status_v3.yaml store/exec_status_v3_single_digit --set v3 --single-digit --seed 402

access_denied() {
  grep -Eqi 'gated|403|401|restricted|not authorized|access to model|awaiting authorization|cannot access' "$1"
}

score_one() {
  local model="$1" step="$2" items="$3"
  local marker="${MARKERS}/${model}.${step}.done"
  local log="${MARKERS}/${model}.${step}.log"
  if [[ -f "$marker" ]]; then
    echo "skip ${model}:${step}: DONE marker exists"
    return 0
  fi
  set +e
  uv run rc run score --config "configs/campaigns/exec_status_${model}.yaml" \
    --items "$items" --device "$DEVICE" --out "store/runs/exec_status_${model}_${step}" >"$log" 2>&1
  local code=$?
  set -e
  if [[ "$code" -ne 0 ]]; then
    cat "$log" >&2
    if [[ "$model" == "llama3.1-8b-instruct" ]] && access_denied "$log"; then
      echo "skip llama3.1-8b-instruct: access to meta-llama/Llama-3.1-8B-Instruct is denied (${step})"
      printf 'skipped: access denied\n' > "${MARKERS}/${model}.skipped"
      return 2
    fi
    fail "${model}:${step}"
  fi
  printf 'done\n' > "$marker"
}

for model in "${MODELS[@]}"; do
  echo "== ${model} =="
  printf '%s\n' "$model" > "$STAGE1_ROOT/STAGE1_STEP"
  if [[ -f "${MARKERS}/${model}.done" || -f "${MARKERS}/${model}.skipped" ]]; then
    echo "skip ${model}: marker exists"
    continue
  fi
  skipped=0
  score_one "$model" v3 store/exec_status_v3 || skipped=$?
  if [[ "$skipped" -eq 0 ]]; then
    score_one "$model" short store/exec_status_short || skipped=$?
  fi
  if [[ "$skipped" -eq 0 ]]; then
    score_one "$model" digit store/exec_status_v3_single_digit || skipped=$?
  fi
  if [[ "$skipped" -eq 2 ]]; then
    continue
  fi
  if [[ "$skipped" -ne 0 ]]; then
    fail "${model}:score"
  fi
  if [[ ! -f "${MARKERS}/${model}.analyse.done" ]]; then
    uv run rc analyse exec-status \
      --runs "store/runs/exec_status_${model}_v3" \
      "store/runs/exec_status_${model}_short" \
      "store/runs/exec_status_${model}_digit" || fail "${model}:analyse"
    printf 'done\n' > "${MARKERS}/${model}.analyse.done"
  fi
  printf 'done\n' > "${MARKERS}/${model}.done"
  echo "DONE ${model}"
done

printf 'OK\n' > "$STAGE1_ROOT/STAGE1_DONE"
echo "STAGE1_DONE OK"
