#!/usr/bin/env bash
# Follow-up A: D1 twins, T1 template swaps, D2 sweep, D4 guards, Z2 template diff.
#
#   bash scripts/run_followup_a.sh
#
# Pinned revisions download (commands do not force the local cache).
# Writes $FOLLOWUP_A_ROOT/FOLLOWUP_A_DONE (OK or FAIL:<step>) and
# $FOLLOWUP_A_ROOT/FOLLOWUP_A_STEP. Per-step DONE markers under store/runs/followup_a/.
# Score folders resume by item_id. llama3.1-8b-instruct is skipped on gated-repo denial.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

FOLLOWUP_A_ROOT="${FOLLOWUP_A_ROOT:-/home}"
MARKERS="${FOLLOWUP_A_MARKERS:-$ROOT/store/runs/followup_a}"
DEVICE="${DEVICE:-cuda}"
mkdir -p "$MARKERS" "$FOLLOWUP_A_ROOT"

fail() {
  printf 'FAIL:%s\n' "$1" > "$FOLLOWUP_A_ROOT/FOLLOWUP_A_DONE"
  echo "FAIL:$1" >&2
  exit 1
}

step() {
  printf '%s\n' "$1" > "$FOLLOWUP_A_ROOT/FOLLOWUP_A_STEP"
  echo "== $1 =="
}

sha_of() {
  uv run python -c "from rc.common.hashing import sha256_file; print(sha256_file('$1'))"
}

gen_once() {
  local marker="$1" name="$2"
  shift 2
  if [[ -f "$marker" ]]; then
    echo "skip gen ${name}: DONE"
    return 0
  fi
  uv run rc gen "$@" || fail "gen:${name}"
  printf 'done\n' > "$marker"
}

access_denied() {
  grep -Eqi 'gated|403|401|restricted|not authorized|access to model|awaiting authorization|cannot access' "$1"
}

score_cfg() {
  local marker="$1" cfg="$2" out="$3" label="$4"
  local log="${marker}.log"
  if [[ -f "$marker" ]]; then
    echo "skip score ${label}: DONE"
    return 0
  fi
  set +e
  uv run rc run score --config "$cfg" --device "$DEVICE" --out "$out" >"$log" 2>&1
  local code=$?
  set -e
  if [[ "$code" -ne 0 ]]; then
    cat "$log" >&2
    if [[ "$label" == *llama3.1-8b-instruct* ]] && access_denied "$log"; then
      echo "skip llama3.1-8b-instruct: access denied (${label})"
      printf 'skipped: access denied\n' > "${MARKERS}/llama3.1-8b-instruct.skipped"
      return 2
    fi
    fail "score:${label}"
  fi
  printf 'done\n' > "$marker"
}

STAGE1=(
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

D24=(
  qwen3-4b
  qwen3-8b
  olmo3-7b-think-dpo
  olmo3-7b-think
  llama3.1-8b-instruct
)

# --- generate ---
step gen
gen_once "${MARKERS}/gen_v3.done" v3 \
  exec-status --config configs/gen/exec_status_v3.yaml --set v3 --n-per-tier 80 --seed 401 \
  --out store/exec_status_v3 --write-twins
gen_once "${MARKERS}/gen_digit.done" digit \
  exec-status --config configs/gen/exec_status_v3.yaml --set v3 --single-digit --n-per-tier 80 --seed 402 \
  --out store/exec_status_v3_single_digit --write-twins
gen_once "${MARKERS}/gen_t0t3.done" t0t3 \
  exec-status --config configs/gen/exec_status_v3_t0t3.yaml --set v3 --n-per-tier 80 --seed 411 \
  --out store/exec_status_v3_t0t3
gen_once "${MARKERS}/gen_sweep.done" sweep \
  exec-status --config configs/gen/exec_status_sweep.yaml --set sweep --n-per-tier 151 --seed 501 \
  --out store/exec_status_sweep
gen_once "${MARKERS}/gen_guards.done" guards \
  exec-status --config configs/gen/exec_status_guards.yaml --set guards --n-per-tier 40 --seed 601 \
  --out store/exec_status_guards

if [[ ! -f store/dev_v3/items.jsonl.zst ]]; then
  if [[ ! -f "${MARKERS}/gen_dev_v3.done" ]]; then
    step gen_dev_v3
    uv run rc gen e0-items-v3 --config configs/gen/e0_dev_v3.yaml --out store/dev_v3 --seed 301 \
      || fail "gen:dev_v3"
    printf 'done\n' > "${MARKERS}/gen_dev_v3.done"
  fi
fi

echo "sha256s:"
for p in \
  store/exec_status_v3/items.jsonl.zst \
  store/exec_status_v3/twins.jsonl.zst \
  store/exec_status_v3_single_digit/items.jsonl.zst \
  store/exec_status_v3_single_digit/twins.jsonl.zst \
  store/exec_status_v3_t0t3/items.jsonl.zst \
  store/exec_status_sweep/items.jsonl.zst \
  store/exec_status_guards/items.jsonl.zst
do
  if [[ -f "$p" ]]; then
    echo "  $p $(sha_of "$p")"
  fi
done

# --- Z2 CPU template diff ---
step z2
if [[ ! -f "${MARKERS}/z2.done" ]]; then
  uv run rc analyse think-templates --items store/exec_status_v3_t0t3 --n 20 \
    --out store/runs/z2_think_templates || fail "z2"
  printf 'done\n' > "${MARKERS}/z2.done"
fi

# --- D1: score twins for all 10 stage-1 models ---
for model in "${STAGE1[@]}"; do
  step "d1:${model}"
  if [[ -f "${MARKERS}/d1_${model}.done" || -f "${MARKERS}/llama3.1-8b-instruct.skipped" && "$model" == "llama3.1-8b-instruct" ]]; then
    echo "skip d1 ${model}"
    continue
  fi
  skipped=0
  score_cfg "${MARKERS}/d1_${model}_v3.done" \
    "configs/campaigns/followup_d1_twins_${model}.yaml" \
    "store/runs/followup_d1_twins_${model}" \
    "d1_v3_${model}" || skipped=$?
  if [[ "$skipped" -eq 0 ]]; then
    score_cfg "${MARKERS}/d1_${model}_digit.done" \
      "configs/campaigns/followup_d1_twins_digit_${model}.yaml" \
      "store/runs/followup_d1_twins_digit_${model}" \
      "d1_digit_${model}" || skipped=$?
  fi
  if [[ "$skipped" -eq 2 ]]; then
    continue
  fi
  if [[ "$skipped" -ne 0 ]]; then
    fail "d1:${model}"
  fi
  if [[ ! -f "${MARKERS}/d1_${model}_analyse.done" ]]; then
    uv run rc analyse exec-status \
      --runs "store/runs/followup_d1_twins_${model}" \
      "store/runs/followup_d1_twins_digit_${model}" \
      --out "store/runs/followup_d1_analyse_${model}" || fail "d1:analyse:${model}"
    printf 'done\n' > "${MARKERS}/d1_${model}_analyse.done"
  fi
  printf 'done\n' > "${MARKERS}/d1_${model}.done"
done

# --- T1 template swaps ---
T1_CFGS=(
  followup_t1_exec_olmo_rlvr_dpo
  followup_t1_exec_olmo_sft_native
  followup_t1_exec_olmo_dpo_native
  followup_t1_stale_olmo_rlvr_dpo
  followup_t1_stale_olmo_sft_native
  followup_t1_stale_olmo_dpo_native
)
for name in "${T1_CFGS[@]}"; do
  step "t1:${name}"
  score_cfg "${MARKERS}/t1_${name}.done" \
    "configs/campaigns/${name}.yaml" \
    "store/runs/${name}" \
    "t1_${name}" || fail "t1:${name}"
done

# --- D2 / D4 ---
for model in "${D24[@]}"; do
  step "d2:${model}"
  if [[ -f "${MARKERS}/llama3.1-8b-instruct.skipped" && "$model" == "llama3.1-8b-instruct" ]]; then
    echo "skip d2/d4 ${model}: access denied earlier"
    continue
  fi
  skipped=0
  score_cfg "${MARKERS}/d2_${model}.done" \
    "configs/campaigns/followup_d2_sweep_${model}.yaml" \
    "store/runs/followup_d2_sweep_${model}" \
    "d2_${model}" || skipped=$?
  if [[ "$skipped" -eq 2 ]]; then
    continue
  fi
  if [[ "$skipped" -ne 0 ]]; then
    fail "d2:${model}"
  fi
  step "d4:${model}"
  skipped=0
  score_cfg "${MARKERS}/d4_${model}.done" \
    "configs/campaigns/followup_d4_guards_${model}.yaml" \
    "store/runs/followup_d4_guards_${model}" \
    "d4_${model}" || skipped=$?
  if [[ "$skipped" -eq 2 ]]; then
    continue
  fi
  if [[ "$skipped" -ne 0 ]]; then
    fail "d4:${model}"
  fi
done

printf 'OK\n' > "$FOLLOWUP_A_ROOT/FOLLOWUP_A_DONE"
echo "FOLLOWUP_A_DONE OK"
