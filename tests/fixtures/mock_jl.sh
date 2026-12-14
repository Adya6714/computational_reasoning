#!/usr/bin/env bash
# Mock JarvisLabs `jl` CLI for launcher tests. Controlled via MOCK_JL_DIR.
set -euo pipefail
DIR="${MOCK_JL_DIR:?MOCK_JL_DIR required}"
mkdir -p "$DIR/calls" "$DIR/remote" "$DIR/downloads"
ts="$(date +%s%N)"
cmd="${1:-}"
shift || true

# Log every invocation
printf '%s\n' "$cmd $*" >> "$DIR/calls/all.log"
echo "$cmd $*" > "$DIR/calls/${ts}_${cmd}.txt"

case "$cmd" in
  resume)
    id="$1"
    date +%s > "$DIR/resume_called_at"
    # Optional ID change
    if [[ -f "$DIR/resume_new_id" ]]; then
      new="$(cat "$DIR/resume_new_id")"
      echo "{\"machine_id\": $new, \"status\": \"Running\", \"gpu_type\": \"A100\"}"
      echo "WARNING: Instance ID changed: $id → $new" >&2
      echo "$new" > "$DIR/current_id"
    else
      echo "{\"machine_id\": $id, \"status\": \"Running\", \"gpu_type\": \"A100\"}"
      echo "$id" > "$DIR/current_id"
    fi
    ;;
  pause)
    id="$1"
    echo "paused $id" > "$DIR/paused"
    echo "pause $id -y" >> "$DIR/calls/pause.log"
    echo "{\"success\": true, \"machine_id\": $id}"
    ;;
  list)
    id="$(cat "$DIR/current_id" 2>/dev/null || echo 609998)"
    status="Running"
    [[ -f "$DIR/paused" ]] && status="Paused"
    echo "[{\"machine_id\": $id, \"status\": \"$status\", \"gpu_type\": \"A100\"}]"
    ;;
  status)
    echo "{\"balance\": 10, \"resources\": {}}"
    ;;
  exec)
    id="$1"
    # skip optional --
    if [[ "${2:-}" == "--" ]]; then shift 2; else shift 1; fi
    remote_cmd="$*"
    printf '%s\n' "$remote_cmd" >> "$DIR/calls/exec.log"

    # Fail modes
    if [[ -f "$DIR/fail_exec" ]]; then
      echo "mock exec failure" >&2
      exit 1
    fi
    if [[ -f "$DIR/fail_preflight" ]] && echo "$remote_cmd" | grep -q preflight; then
      mkdir -p "$DIR/remote"
      python3 - <<'PY'
import json, os
from pathlib import Path
dest = Path(os.environ["MOCK_JL_DIR"]) / "remote" / "preflight_report.json"
payload = {
    "ok": False,
    "checks": [
        {
            "name": "snapshot:SFT",
            "ok": False,
            "required": True,
            "detail": "Cached snapshot incomplete: merges.txt and vocab.json missing.",
        },
        {"name": "snapshot:DPO", "ok": True, "required": True, "detail": "ok"},
        {"name": "snapshot:final", "ok": True, "required": True, "detail": "ok"},
        {"name": "cuda_available", "ok": True, "required": True, "detail": "ok"},
        {"name": "vram", "ok": True, "required": True, "detail": "ok"},
    ],
    "env": {"offline": True},
}
dest.write_text(json.dumps(payload), encoding="utf-8")
print(f"wrote {dest}")
PY
      echo "preflight failed" >&2
      exit 1
    fi
    if [[ -f "$DIR/fail_inference" ]] && echo "$remote_cmd" | grep -qE 'sft_dpo|final_score|p1_pilot_remote_run'; then
      echo "inference failed" >&2
      # still create FAILED marker if asked to run remote script
      mkdir -p "$DIR/remote/STATE"
      echo "inference boom" > "$DIR/remote/STATE/FAILED"
      exit 1
    fi

    # Readiness probe
    if echo "$remote_cmd" | grep -q READY_OK; then
      echo READY_OK
      exit 0
    fi

    # tmux has-session
    if echo "$remote_cmd" | grep -q "tmux has-session"; then
      if [[ -f "$DIR/tmux_running" ]]; then exit 0; else exit 1; fi
    fi

    # tmux new-session / remote run start
    if echo "$remote_cmd" | grep -q "tmux new-session"; then
      if [[ -f "$DIR/tmux_running" ]]; then
        echo "duplicate" >&2
        exit 1
      fi
      touch "$DIR/tmux_running"
      mkdir -p "$DIR/remote/STATE"
      echo "RUNNING" > "$DIR/remote/STATE/current_stage.txt"
      # Simulate quick success path unless fail flags set
      if [[ -f "$DIR/simulate_success" ]]; then
        for m in preflight.done sft.done dpo.done margins.done lock.done final.done READY; do
          date -u +%Y-%m-%dT%H:%M:%SZ > "$DIR/remote/STATE/$m"
        done
        echo READY > "$DIR/remote/STATE/current_stage.txt"
      fi
      exit 0
    fi

    # State snapshot for watcher
    if echo "$remote_cmd" | grep -q "current_stage.txt"; then
      STATE="$DIR/remote/STATE"
      mkdir -p "$STATE"
      echo "CURRENT:$(cat "$STATE/current_stage.txt" 2>/dev/null || echo none)"
      echo "MARKERS:$(ls "$STATE" 2>/dev/null | tr '\n' ' ')"
      echo "CKPT:SFT=$([[ -f $DIR/remote/SFT.jsonl ]] && echo yes || echo no)"
      echo "CKPT:DPO=$([[ -f $DIR/remote/DPO.jsonl ]] && echo yes || echo no)"
      echo "CKPT:FINAL=$([[ -f $DIR/remote/final.jsonl ]] && echo yes || echo no)"
      echo "LOCK=$([[ -f $DIR/remote/locked_predictions.csv ]] && echo yes || echo no)"
      echo "READY=$([[ -f $STATE/READY ]] && echo yes || echo no)"
      echo "FAILED=$([[ -f $STATE/FAILED ]] && echo yes || echo no)"
      if [[ -f $DIR/remote/global_deadline.json ]]; then
        python3 -c "import json,time; d=json.load(open('$DIR/remote/global_deadline.json')); print('DEADLINE_INF', int(d['inference_deadline_unix']-time.time())); print('DEADLINE_SESS', int(d['session_deadline_unix']-time.time())); print('ELAPSED', int(time.time()-d['started_unix']))"
      else
        echo "ELAPSED 0"
        echo "DEADLINE_INF 999"
      fi
      exit 0
    fi

    # git / hash verification — honour commit mismatch flag
    if echo "$remote_cmd" | grep -q "git checkout\|git rev-parse\|frozen science"; then
      if [[ -f "$DIR/commit_mismatch" ]]; then
        echo "HEAD_BAD deadbeef" >&2
        exit 1
      fi
      echo "HEAD_OK ${PINNED_IMPL_COMMIT:-ok}"
      echo "frozen science + pilot input hashes OK"
      exit 0
    fi

    # Archive build
    if echo "$remote_cmd" | grep -q "tar -czf"; then
      if [[ -f "$DIR/fail_archive" ]]; then
        exit 1
      fi
      mkdir -p "$DIR/remote"
      # Build a tiny valid scientific archive into downloads staging
      stage="$DIR/archive_stage"
      rm -rf "$stage"
      mkdir -p "$stage/stage_sft_dpo" "$stage/stage_lock_predictions" "$stage/stage_final" "$stage/STATE" "$stage/logs"
      echo '{}' > "$stage/pilot_summary.json"
      echo '{}' > "$stage/runtime_report.json"
      echo 'pair_id,margin' > "$stage/dpo_margins.csv"
      echo 'x' > "$stage/stage_sft_dpo/SFT.jsonl"
      echo 'x' > "$stage/stage_sft_dpo/DPO.jsonl"
      echo 'pair_id,family_id' > "$stage/stage_lock_predictions/locked_predictions.csv"
      echo 'x' > "$stage/stage_final/final.jsonl"
      if [[ -f "$DIR/corrupt_archive" ]]; then
        echo "not-a-gzip" > "$DIR/remote/p1_pilot_results.tar.gz"
      else
        tar -czf "$DIR/remote/p1_pilot_results.tar.gz" -C "$stage" .
      fi
      (
        cd "$DIR/remote"
        shasum -a 256 p1_pilot_results.tar.gz | awk '{print $1"  p1_pilot_results.tar.gz"}' > p1_pilot_results.tar.gz.sha256
      )
      if [[ -f "$DIR/corrupt_archive" ]]; then
        # Keep checksum pointing at different bytes to fail verify
        echo "0000000000000000000000000000000000000000000000000000000000000000  p1_pilot_results.tar.gz" > "$DIR/remote/p1_pilot_results.tar.gz.sha256"
      fi
      wc -c < "$DIR/remote/p1_pilot_results.tar.gz"
      exit 0
    fi

    # Diagnostic archive
    if echo "$remote_cmd" | grep -q "diag_stage\|p1_pilot_diagnostic"; then
      stage="$DIR/diag_stage"
      rm -rf "$stage"; mkdir -p "$stage/STATE" "$stage/logs"
      echo fail > "$stage/STATE/FAILED"
      tar -czf "$DIR/remote/p1_pilot_diagnostic.tar.gz" -C "$stage" .
      (
        cd "$DIR/remote"
        shasum -a 256 p1_pilot_diagnostic.tar.gz | awk '{print $1"  p1_pilot_diagnostic.tar.gz"}' > p1_pilot_diagnostic.tar.gz.sha256
      )
      exit 0
    fi

    # Default success for mkdir / chmod / etc.
    exit 0
    ;;
  upload)
    # jl upload id source dest
    src="$2"
    dest="${3:-}"
    cp -a "$src" "$DIR/remote/$(basename "$src")" 2>/dev/null || true
    echo "uploaded $src -> $dest" >> "$DIR/calls/upload.log"
    # If uploading deadline, also put under remote/
    if [[ "$(basename "$src")" == "global_deadline.json" ]]; then
      cp -a "$src" "$DIR/remote/global_deadline.json"
    fi
    ;;
  download)
    src="$2"
    dest="${3:-./}"
    base="$(basename "$src")"
    mkdir -p "$(dirname "$dest")"
    if [[ -f "$DIR/fail_download" ]]; then
      echo "download interrupted" >&2
      exit 1
    fi
    if [[ -f "$DIR/remote/$base" ]]; then
      cp -a "$DIR/remote/$base" "$dest"
    else
      echo "missing $base" >&2
      exit 1
    fi
    ;;
  *)
    echo "mock jl: unknown $cmd" >&2
    exit 2
    ;;
esac
