#!/usr/bin/env bash
# Mock JarvisLabs `jl` for Phase 2 S1 launcher tests. Controlled via MOCK_JL_DIR.
set -euo pipefail
DIR="${MOCK_JL_DIR:?MOCK_JL_DIR required}"
mkdir -p "$DIR/calls" "$DIR/remote" "$DIR/downloads"
ts="$(date +%s%N)"
cmd="${1:-}"
shift || true

printf '%s\n' "$cmd $*" >> "$DIR/calls/all.log"
echo "$cmd $*" > "$DIR/calls/${ts}_${cmd}.txt"

GPU_DEFAULT="${MOCK_GPU_SKU:-A100}"
STORAGE_DEFAULT="${MOCK_STORAGE_GB:-350}"
NAME_DEFAULT="${MOCK_INSTANCE_NAME:-cr-olmo}"
REGION_DEFAULT="${MOCK_REGION:-IN}"

case "$cmd" in
  resume)
    id="$1"; shift || true
    # Require -g GPU_SKU
    gpu=""
    while [[ $# -gt 0 ]]; do
      case "$1" in
        -g|--gpu) gpu="${2:-}"; shift 2 ;;
        -y|--yes|--json) shift ;;
        *) shift ;;
      esac
    done
    date +%s > "$DIR/resume_called_at"
    echo "resume_gpu=$gpu" >> "$DIR/calls/resume_gpu.log"
    if [[ -z "$gpu" ]]; then
      echo "error: resume requires -g GPU_SKU" >&2
      exit 1
    fi
    echo "$gpu" > "$DIR/requested_gpu"
    if [[ -f "$DIR/fail_resume" ]]; then
      echo "resume failed: fail_resume" >&2
      exit 1
    fi
    if [[ -f "$DIR/resume_new_id" ]]; then
      new="$(tr -d '[:space:]' < "$DIR/resume_new_id")"
      echo "{\"machine_id\": $new, \"status\": \"Running\", \"gpu_type\": \"$gpu\", \"storage_gb\": $STORAGE_DEFAULT, \"name\": \"$NAME_DEFAULT\", \"region\": \"$REGION_DEFAULT\"}"
      echo "WARNING: Instance ID changed: $id → $new" >&2
      echo "$new" > "$DIR/current_id"
      rm -f "$DIR/paused"
    else
      echo "{\"machine_id\": $id, \"status\": \"Running\", \"gpu_type\": \"$gpu\", \"storage_gb\": $STORAGE_DEFAULT, \"name\": \"$NAME_DEFAULT\", \"region\": \"$REGION_DEFAULT\"}"
      echo "$id" > "$DIR/current_id"
      rm -f "$DIR/paused"
    fi
    ;;
  pause)
    id="$1"
    echo "paused $id" > "$DIR/paused"
    echo "pause $id -y" >> "$DIR/calls/pause.log"
    echo "{\"success\": true, \"machine_id\": $id}"
    ;;
  list)
    id="$(cat "$DIR/current_id" 2>/dev/null || echo 611230)"
    status="Running"
    [[ -f "$DIR/paused" ]] && status="Paused"
    gpu="$(cat "$DIR/requested_gpu" 2>/dev/null || echo "$GPU_DEFAULT")"
    if [[ -f "$DIR/ambiguous_list" ]]; then
      echo "[{\"machine_id\": $id, \"status\": \"$status\", \"gpu_type\": \"$gpu\", \"storage_gb\": $STORAGE_DEFAULT, \"name\": \"$NAME_DEFAULT\", \"region\": \"$REGION_DEFAULT\"}, {\"machine_id\": $id, \"status\": \"$status\", \"gpu_type\": \"$gpu\", \"storage_gb\": $STORAGE_DEFAULT, \"name\": \"dup\", \"region\": \"$REGION_DEFAULT\"}]"
    else
      echo "[{\"machine_id\": $id, \"status\": \"$status\", \"gpu_type\": \"$gpu\", \"storage_gb\": $STORAGE_DEFAULT, \"name\": \"$NAME_DEFAULT\", \"region\": \"$REGION_DEFAULT\"}]"
    fi
    ;;
  status)
    echo "{\"balance\": 10, \"resources\": {}}"
    ;;
  exec)
    id="$1"
    if [[ "${2:-}" == "--" ]]; then shift 2; else shift 1; fi
    remote_cmd="$*"
    printf '%s\n' "$remote_cmd" >> "$DIR/calls/exec.log"
    if [[ -f "$DIR/fail_exec" ]]; then
      echo "mock exec failure" >&2
      exit 1
    fi
    if echo "$remote_cmd" | grep -q READY_OK; then
      echo READY_OK
      exit 0
    fi
    if echo "$remote_cmd" | grep -q "tmux has-session"; then
      if [[ -f "$DIR/tmux_running" ]]; then exit 0; else exit 1; fi
    fi
    if echo "$remote_cmd" | grep -q "tmux new-session"; then
      if [[ -f "$DIR/tmux_running" ]]; then
        echo "duplicate" >&2
        exit 1
      fi
      touch "$DIR/tmux_running"
      mkdir -p "$DIR/remote/STATE"
      echo "RUNNING" > "$DIR/remote/STATE/current_stage.txt"
      if [[ -f "$DIR/simulate_fail_preflight" ]]; then
        echo "FAILED" > "$DIR/remote/STATE/current_stage.txt"
        echo "preflight boom" > "$DIR/remote/STATE/FAILED"
        # Zero scientific outputs
        exit 0
      fi
      if [[ -f "$DIR/simulate_fail_partial" ]]; then
        echo "FAILED" > "$DIR/remote/STATE/current_stage.txt"
        echo "mid boom" > "$DIR/remote/STATE/FAILED"
        mkdir -p "$DIR/remote/cache"
        echo '{"ok":true}' > "$DIR/remote/plan.json"
        echo '{"ok":true}' > "$DIR/remote/summary.json"
        echo '{"ok":true}' > "$DIR/remote/runtime_report.json"
        exit 0
      fi
      if [[ -f "$DIR/simulate_success" ]]; then
        for m in deps.done offline_all_checkpoints.done extract.done probe_plumbing.done activation_verify.done archive_verify.done READY; do
          date -u +%Y-%m-%dT%H:%M:%SZ > "$DIR/remote/STATE/$m"
        done
        echo READY > "$DIR/remote/STATE/current_stage.txt"
        # Seed minimal scientific members for archive build
        mkdir -p "$DIR/remote/cache"
        echo '{"ok":true}' > "$DIR/remote/plan.json"
        echo '{"ok":true}' > "$DIR/remote/summary.json"
        echo '{"ok":true}' > "$DIR/remote/runtime_report.json"
        echo '{"ok":true}' > "$DIR/remote/s1_production_summary.json"
        echo '{"ok":true}' > "$DIR/remote/activation_verify.json"
        echo '{"ok":true}' > "$DIR/remote/cache/phase2_cache_meta.json"
      fi
      exit 0
    fi
    if echo "$remote_cmd" | grep -q "current_stage.txt"; then
      STATE="$DIR/remote/STATE"
      mkdir -p "$STATE"
      echo "CURRENT:$(cat "$STATE/current_stage.txt" 2>/dev/null || echo none)"
      echo "MARKERS:$(ls "$STATE" 2>/dev/null | tr '\n' ' ')"
      echo "CKPT:SUMMARY=$([[ -f $DIR/remote/summary.json ]] && echo yes || echo no)"
      echo "CKPT:PLAN=$([[ -f $DIR/remote/plan.json ]] && echo yes || echo no)"
      echo "CKPT:RUNTIME=$([[ -f $DIR/remote/runtime_report.json ]] && echo yes || echo no)"
      echo "CKPT:CACHE=$([[ -f $DIR/remote/cache/phase2_cache_meta.json ]] && echo yes || echo no)"
      echo "CKPT:SUMS=$([[ -f $DIR/remote/SHA256SUMS ]] && echo yes || echo no)"
      echo "READY=$([[ -f $STATE/READY ]] && echo yes || echo no)"
      echo "FAILED=$([[ -f $STATE/FAILED ]] && echo yes || echo no)"
      if [[ -f $DIR/remote/global_deadline.json ]]; then
        python3 -c "import json,time; d=json.load(open('$DIR/remote/global_deadline.json')); print('DEADLINE_INF', int(d['inference_deadline_unix']-time.time())); print('DEADLINE_SESS', int(d['session_deadline_unix']-time.time())); print('ELAPSED', int(time.time()-d['started_unix']))"
      else
        echo "ELAPSED 0"; echo "DEADLINE_INF 999"
      fi
      exit 0
    fi
    if echo "$remote_cmd" | grep -q "git checkout\|git rev-parse\|phase2 deploy"; then
      if [[ -f "$DIR/commit_mismatch" ]]; then
        echo "HEAD_BAD" >&2
        exit 1
      fi
      echo "HEAD_OK ${PINNED_IMPL_COMMIT:-ok}"
      echo "phase2 deploy checks OK"
      exit 0
    fi
    # Diagnostic archive BEFORE scientific tar matcher (both contain tar -czf).
    if echo "$remote_cmd" | grep -q "diag_stage\|phase2_s1_diagnostic"; then
      stage="$DIR/diag_stage"
      rm -rf "$stage"; mkdir -p "$stage/STATE" "$stage/logs"
      echo fail > "$stage/STATE/FAILED"
      tar -czf "$DIR/remote/phase2_s1_diagnostic.tar.gz" -C "$stage" .
      ( cd "$DIR/remote" && shasum -a 256 phase2_s1_diagnostic.tar.gz > phase2_s1_diagnostic.tar.gz.sha256 )
      exit 0
    fi
    if echo "$remote_cmd" | grep -q "tar -czf" && echo "$remote_cmd" | grep -q "phase2_s1_results"; then
      if [[ -f "$DIR/fail_archive" ]]; then
        exit 1
      fi
      stage="$DIR/archive_stage"
      rm -rf "$stage"
      mkdir -p "$stage/cache" "$stage/STATE" "$stage/logs"
      for f in plan.json summary.json runtime_report.json s1_production_summary.json activation_verify.json; do
        echo "{\"ok\": true}" > "$stage/$f"
      done
      echo '{"ok":true}' > "$stage/cache/phase2_cache_meta.json"
      (
        cd "$stage"
        find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 shasum -a 256 > SHA256SUMS
      )
      aname="phase2_s1_results.tar.gz"
      if [[ -f "$DIR/corrupt_archive" ]]; then
        echo "not-gzip" > "$DIR/remote/$aname"
        echo "0000000000000000000000000000000000000000000000000000000000000000  $aname" > "$DIR/remote/$aname.sha256"
      else
        tar -czf "$DIR/remote/$aname" -C "$stage" .
        ( cd "$DIR/remote" && shasum -a 256 "$aname" > "$aname.sha256" )
      fi
      # Seed OUT members for archive verify without implying a live failed-run cache.
      mkdir -p "$DIR/remote/out_seed"
      cp -a "$stage"/. "$DIR/remote/out_seed/" 2>/dev/null || true
      # Only plant scientific OUT files when simulating success / partial-science failure.
      if [[ -f "$DIR/simulate_success" || -f "$DIR/simulate_fail_partial" ]]; then
        cp -a "$stage"/. "$DIR/remote/" 2>/dev/null || true
      fi
      wc -c < "$DIR/remote/$aname"
      exit 0
    fi
    # remote_has_scientific_outputs
    if echo "$remote_cmd" | grep -q "test -f" && echo "$remote_cmd" | grep -q "summary.json" && echo "$remote_cmd" | grep -q "plan.json"; then
      if [[ -f "$DIR/remote/summary.json" && -f "$DIR/remote/plan.json" && -f "$DIR/remote/runtime_report.json" ]]; then
        exit 0
      fi
      exit 1
    fi
    exit 0
    ;;
  upload)
    src="$2"
    dest="${3:-}"
    mkdir -p "$DIR/remote"
    cp -a "$src" "$DIR/remote/$(basename "$src")" 2>/dev/null || true
    echo "uploaded $src -> $dest" >> "$DIR/calls/upload.log"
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
