#!/usr/bin/env bash
# First GPU session for E0 on Qwen3-4B (runbook S5 / S6).
# Stage 0: Qwen3-0.6B dress rehearsal (`make rehearse`). STOP before loading Qwen3-4B if any stage fails.
# Refuses a dirty tree. Never runs jl destroy; only PRINTs the destroy and rsync commands.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ -n "$(git status --porcelain)" ]]; then
  echo "refused: dirty git tree; commit or stash before a GPU session" >&2
  git status --porcelain >&2
  exit 1
fi

echo "== nvidia-smi =="
nvidia-smi

echo "== uv sync =="
uv sync

echo "== stage 0: make rehearse (Qwen3-0.6B); stop before Qwen3-4B if any stage fails =="
export REHEARSE_DEVICE="${REHEARSE_DEVICE:-cuda}"
export REHEARSE_ONLINE="${REHEARSE_ONLINE:-1}"
if ! make rehearse; then
  echo "STOPPED: stage 0 rehearsal failed; not loading Qwen3-4B" >&2
  exit 1
fi
echo "== stage 0 OK; continuing to Qwen3-4B E0 =="

echo "== resolve Qwen3-4B commit hash =="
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
        print(info.sha)
    except Exception as exc:  # noqa: BLE001
        print(f"UNRESOLVED ({type(exc).__name__}: {exc})")
else:
    try:
        info = HfApi().model_info(hf_id)
        print(info.sha)
    except Exception as exc:  # noqa: BLE001
        cached = try_to_load_from_cache(hf_id, "config.json")
        print(f"UNRESOLVED ({type(exc).__name__}); cache={cached}")
PY
)"
echo "Qwen3-4B commit: $QWEN_HASH"

echo "== make test-gpu =="
make test-gpu

# 50-item smoke; stop if format failures > 10%.
SMOKE_OUT="store/runs/e0_gpu_smoke50"
mkdir -p store/e0_dev store/runs
if [[ ! -f store/e0_dev/items.jsonl.zst && ! -f store/e0_dev/items.jsonl ]]; then
  echo "== gen e0-items (n=50) for smoke =="
  uv run rc gen e0-items --n 50 --seed 0 --split dev --out store/e0_dev_smoke50
  E0_ITEMS="store/e0_dev_smoke50"
else
  E0_ITEMS="store/e0_dev"
fi

echo "== E0 smoke on 50 items =="
uv run rc run score --config configs/campaigns/e0_round1.yaml \
  --items "$E0_ITEMS" --n 50 --out "$SMOKE_OUT"

uv run python - <<PY
import json, sys
from pathlib import Path
root = Path("$SMOKE_OUT")
rows = []
for p in root.rglob("*.jsonl"):
    if p.name in ("rejections.jsonl",):
        continue
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
if not rows:
    # fall back to summary
    for p in root.rglob("summary.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        ff = d.get("format_failure_rate")
        if ff is not None and float(ff) > 0.10:
            print(f"format failures {ff:.1%} > 10%; stop", file=sys.stderr)
            sys.exit(1)
        print(f"smoke summary ok ({p})")
        sys.exit(0)
    print("no smoke rows found", file=sys.stderr)
    sys.exit(1)
n = len(rows)
fail = 0
for r in rows:
    parsed = r.get("parsed")
    if parsed is None:
        parsed = r.get("scorable")
    if parsed is False or (isinstance(r.get("generation"), dict) and r["generation"].get("parsed") is False):
        fail += 1
rate = fail / n if n else 1.0
print(f"smoke format-failure rate {rate:.1%} ({fail}/{n})")
if rate > 0.10:
    print("format failures > 10%; stop before full E0", file=sys.stderr)
    sys.exit(1)
PY

echo "== full E0 round 1 =="
FULL_OUT="store/runs/e0_r1"
uv run rc run score --config configs/campaigns/e0_round1.yaml --out "$FULL_OUT"

echo "== sha256 checksums =="
(
  cd "$FULL_OUT"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
  sha256sum -c SHA256SUMS
)

INSTANCE="${JL_INSTANCE:-<instance>}"
REPO_ON_INSTANCE="${JL_REPO:-<repo>}"
LAPTOP_LOGS="${RC_LOGS_DIR:-$HOME/rc_logs/e0_r1}"

echo
echo "======== COPY THESE; DO NOT AUTO-RUN DESTROY ========"
echo "rsync -av --partial ${INSTANCE}:${REPO_ON_INSTANCE}/${FULL_OUT}/ ${LAPTOP_LOGS}/"
echo "cd ${LAPTOP_LOGS} && sha256sum -c SHA256SUMS"
echo "jl destroy ${INSTANCE}"
echo "======== END PRINTED COMMANDS ========"
