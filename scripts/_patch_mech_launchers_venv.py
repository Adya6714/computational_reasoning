#!/usr/bin/env python3
"""Patch mech JarvisLabs launchers: project venv, A30 rates, archive hardening."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def patch_launcher(path: Path, cli_mod: str) -> None:
    text = path.read_text()
    text = text.replace('GPU_SKU="${GPU_SKU:-A100}"', 'GPU_SKU="${GPU_SKU:-A30}"')
    text = text.replace('GPU_LABEL="${GPU_LABEL:-A100 40GB}"', 'GPU_LABEL="${GPU_LABEL:-A30 24GB}"')
    text = text.replace(
        'RUPEES_PER_HOUR="${RUPEES_PER_HOUR:-84.24}"',
        'RUPEES_PER_HOUR="${RUPEES_PER_HOUR:-38.88}"',
    )
    text = text.replace(
        'INSTANCE_ID="${INSTANCE_ID:-609998}"',
        'INSTANCE_ID="${INSTANCE_ID:-611148}"',
    )
    text = text.replace("resume A100, deploy commit", "resume A30, deploy commit")
    text = text.replace(
        "optional: INSTANCE_ID=609998 (default), JL_BIN=jl",
        "optional: INSTANCE_ID=611148 (default A30), JL_BIN=jl, GPU_SKU=A30",
    )

    old_deploy = f"""deploy_and_verify() {{
  require_pinned_commit
  load_instance_id
  echo "Deploying $PINNED_IMPL_COMMIT on $INSTANCE_ID..."
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    cd '$JL_REPO'
    git fetch origin rc-v1.1
    git checkout --detach '$PINNED_IMPL_COMMIT'
    test \\"\\$(git rev-parse HEAD)\\" = '$PINNED_IMPL_COMMIT'
  "

  # Mech experiment: verify pinned commit + Qwen config revision + CLI import.
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    cd '$JL_REPO'
    test \\"\\$(git rev-parse HEAD)\\" = '$PINNED_IMPL_COMMIT'
    python3 - <<'PY'
from pathlib import Path
cfg = Path('configs/models/qwen3-4b.yaml').read_text()
assert '1cfa9a7208912126459214e8b04321603b3df60c' in cfg
import importlib
importlib.import_module('rc.exp.phase1.{cli_mod}')
print('mech deploy checks OK: qwen revision pin + CLI import')
PY
    echo HEAD_OK \\$(git rev-parse HEAD)
  "
}}"""

    new_deploy = f"""deploy_and_verify() {{
  require_pinned_commit
  load_instance_id
  echo "Deploying $PINNED_IMPL_COMMIT on $INSTANCE_ID (python=$JL_PYTHON)..."
  set +e
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    cd '$JL_REPO'
    git fetch origin rc-v1.1
    git checkout --detach '$PINNED_IMPL_COMMIT'
    test \\"\\$(git rev-parse HEAD)\\" = '$PINNED_IMPL_COMMIT'
  "
  local deploy_rc=$?
  set -e
  if [[ $deploy_rc -ne 0 ]]; then
    handle_deploy_failure "git checkout/deploy of $PINNED_IMPL_COMMIT failed"
  fi

  # Project interpreter + dependency preflight + Qwen pin + CLI import (never system python3).
  set +e
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    cd '$JL_REPO'
    test -x '$JL_PYTHON' || {{ echo 'missing project python: $JL_PYTHON' >&2; exit 1; }}
    test \\"\\$(git rev-parse HEAD)\\" = '$PINNED_IMPL_COMMIT'
    '$JL_PYTHON' - <<'PY'
import importlib
import sys
from pathlib import Path

print('interpreter', sys.executable)
exe = Path(sys.executable).resolve()
want = Path('$JL_PYTHON').resolve()
assert exe == want or str(exe).endswith('/.venv/bin/python'), (exe, want)

cfg = Path('configs/models/qwen3-4b.yaml').read_text()
assert '1cfa9a7208912126459214e8b04321603b3df60c' in cfg

required = [
    'zstandard',
    'typer',
    'pandas',
    'pyarrow',
    'numpy',
    'yaml',
    'torch',
    'transformers',
]
missing = []
for name in required:
    try:
        importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001
        missing.append(f'{{name}}: {{exc}}')
if missing:
    raise SystemExit('dependency preflight failed: ' + '; '.join(missing))

importlib.import_module('rc.exp.phase1.{cli_mod}')
print('mech deploy checks OK: project venv + deps + qwen pin + CLI import')
PY
    echo HEAD_OK \\$(git rev-parse HEAD)
    echo PYTHON_OK '$JL_PYTHON'
  "
  local verify_rc=$?
  set -e
  if [[ $verify_rc -ne 0 ]]; then
    handle_deploy_failure "deploy validation / dependency preflight failed under $JL_PYTHON"
  fi
}}

remote_has_scientific_outputs() {{
  load_instance_id
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    OUT='$JL_OUT'
    test -f \\$OUT/rows.parquet && test -f \\$OUT/summary.json
  " >/dev/null 2>&1
}}

handle_deploy_failure() {{
  local reason="$1"
  echo "ALERT: deploy/validation failed before inference: $reason"
  set +e
  if remote_has_scientific_outputs; then
    echo "ALERT: scientific outputs already present — preserving (no automatic pause)."
    cmd_fetch_diagnostic || true
    alert_preserve_no_pause "deploy failed but scientific outputs exist"
    set -e
    die "deploy failed with existing scientific outputs (no pause): $reason"
  fi
  cmd_fetch_diagnostic || true
  pause_instance
  set -e
  echo "AUTOMATIC PAUSE executed after deploy failure with no scientific outputs."
  die "start aborted: $reason; GPU paused"
}}"""

    if old_deploy not in text:
        raise SystemExit(f"deploy block not found in {path}")
    text = text.replace(old_deploy, new_deploy)

    # Export rate + explicit P1_PYTHON on remote env exports (tmux + preflight)
    text = text.replace(
        "export BUDGET_RUPEES='$BUDGET_RUPEES'\n",
        "export BUDGET_RUPEES='$BUDGET_RUPEES' RUPEES_PER_HOUR='$RUPEES_PER_HOUR' P1_PYTHON='$JL_PYTHON'\n",
    )

    text = text.replace(
        "python3 -c \\\"import json,time; d=json.load(open('$JL_OUT/global_deadline.json'));",
        "'$JL_PYTHON' -c \\\"import json,time; d=json.load(open('$JL_OUT/global_deadline.json'));",
    )

    old_arch = """build_remote_archive() {
  local name="$1"
  load_instance_id
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    OUT='$JL_OUT'
    TMP='$JL_TMP'
    NAME='$name'
    STAGE=\\$TMP/archive_stage
    rm -rf \\$STAGE
    mkdir -p \\$STAGE
    # Scientific results only
    for rel in rows.parquet summary.json plan.json items.json split_manifest.json \\
               direction_sign_audits.json runtime_report.json global_deadline.json \\
               preflight_report.json STATE SHA256SUMS; do
      if [[ -e \\$OUT/\\$rel ]]; then
        cp -a \\$OUT/\\$rel \\$STAGE/
      fi
    done
    if [[ -d '$JL_TMP/logs' ]]; then
      mkdir -p \\$STAGE/logs
      cp -a '$JL_TMP/logs'/. \\$STAGE/logs/ || true
    fi
    # Exclude weights / regenerable caches if any slipped in
    find \\$STAGE -type f \\( -name '*.safetensors' -o -name 'pytorch_model.bin' \\) -delete
    find \\$STAGE -type d \\( -name hf -o -name cache -o -name transformers \\) -prune -exec rm -rf {} + 2>/dev/null || true
    (
      cd \\$STAGE
      find . -type f ! -name SHA256SUMS ! -path './STATE/*' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    )
    tar -czf \\$TMP/\\$NAME -C \\$STAGE .
    # shasum writes "hash  filename"; avoid awk+\\$NAME (prior bug wrote literal \\$NAME).
    ( cd \\$TMP && shasum -a 256 "\\$NAME" > "\\$NAME.sha256" )
    # Also emit byte size for local disk check
    wc -c < \\$TMP/\\$NAME
  "
}"""

    new_arch = """build_remote_archive() {
  local name="$1"
  load_instance_id
  # Fail closed if required scientific members are missing (avoids empty/log-only archives
  # that previously forced manual tar recovery after successful compute).
  jl_exec "$INSTANCE_ID" bash -lc "
    set -euo pipefail
    OUT='$JL_OUT'
    TMP='$JL_TMP'
    NAME='$name'
    for req in rows.parquet summary.json plan.json runtime_report.json; do
      test -f \\$OUT/\\$req || { echo \\"missing required scientific member: \\$req\\" >&2; exit 1; }
    done
    # Ensure a scientific SHA256SUMS exists (exclude volatile STATE markers).
    (
      cd \\$OUT
      find . -type f ! -name SHA256SUMS ! -path './STATE/*' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    )
    STAGE=\\$TMP/archive_stage
    rm -rf \\$STAGE
    mkdir -p \\$STAGE
    # Copy full OUT tree (scientific + STATE + sums); strip weights/caches if any.
    cp -a \\$OUT/. \\$STAGE/
    if [[ -d '$JL_TMP/logs' ]]; then
      mkdir -p \\$STAGE/logs
      cp -a '$JL_TMP/logs'/. \\$STAGE/logs/ || true
    fi
    find \\$STAGE -type f \\( -name '*.safetensors' -o -name 'pytorch_model.bin' \\) -delete
    find \\$STAGE -type d \\( -name hf -o -name cache -o -name transformers \\) -prune -exec rm -rf {} + 2>/dev/null || true
    # Rebuild archive-level sums excluding STATE (READY rewrite must not invalidate science).
    (
      cd \\$STAGE
      find . -type f ! -name SHA256SUMS ! -path './STATE/*' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    )
    tar -czf \\$TMP/\\$NAME -C \\$STAGE .
    # Relative filename in checksum (prior awk bug wrote literal \\$NAME).
    ( cd \\$TMP && shasum -a 256 \\"\\$NAME\\" > \\"\\$NAME.sha256\\" )
    # Remote self-verify before download
    ( cd \\$TMP && shasum -a 256 -c \\"\\$NAME.sha256\\" >/dev/null )
    gzip -t \\$TMP/\\$NAME
    test \\$(wc -c < \\$TMP/\\$NAME) -gt 1000
    wc -c < \\$TMP/\\$NAME
  "
}"""

    if old_arch not in text:
        raise SystemExit(f"archive block not found in {path}")
    text = text.replace(old_arch, new_arch)

    # Guard: no remaining remote project import via bare python3 in deploy
    if "python3 - <<'PY'\nfrom pathlib import Path\ncfg = Path('configs/models/qwen3-4b.yaml')" in text:
        raise SystemExit(f"bare python3 deploy import still present in {path}")
    if 'GPU_SKU="${GPU_SKU:-A100}"' in text:
        raise SystemExit(f"A100 default still present in {path}")
    if 'RUPEES_PER_HOUR="${RUPEES_PER_HOUR:-84.24}"' in text:
        raise SystemExit(f"A100 rate still present in {path}")

    path.write_text(text)
    print("patched", path)


def patch_remote_runner(path: Path) -> None:
    text = path.read_text()
    # Force project python for every invocation; refuse system fallback silently.
    old = 'PYTHON="${P1_PYTHON:-/home/cr_a/.venv/bin/python}"'
    new = '''PYTHON="${P1_PYTHON:-/home/cr_a/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "error: project python missing or not executable: $PYTHON" >&2
  exit 1
fi
# Never fall back to system python3 for project imports.
'''
    if old not in text:
        raise SystemExit(f"PYTHON default missing in {path}")
    text = text.replace(old, new, 1)

    text = text.replace(
        'RC_P1_SESSION_STARTED_UNIX="$(python3 -c "import json; print(json.load(open(\'$OUT/global_deadline.json\'))[\'started_unix\'])")"',
        'RC_P1_SESSION_STARTED_UNIX="$("$PYTHON" -c "import json; print(json.load(open(\'$OUT/global_deadline.json\'))[\'started_unix\'])")"',
    )
    # Dependency preflight before compute
    if "dependency_preflight" not in text:
        insert_after = 'mark "RUNNING"\n'
        dep = '''mark "RUNNING"

# Dependency preflight under the project interpreter (fail before model load).
mark "deps"
if ! "$PYTHON" - <<'PY'
import importlib, sys
print("interpreter", sys.executable)
required = ["zstandard", "typer", "pandas", "pyarrow", "numpy", "yaml", "torch", "transformers"]
missing = []
for name in required:
    try:
        importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001
        missing.append(f"{name}: {exc}")
if missing:
    raise SystemExit("dependency preflight failed: " + "; ".join(missing))
print("dependency preflight OK")
PY
then
  fail "dependency preflight failed under $PYTHON"
fi
mark "deps.done"

'''
        if insert_after not in text:
            raise SystemExit(f"RUNNING marker missing in {path}")
        text = text.replace(insert_after, dep, 1)

    if "python3 -c" in text:
        raise SystemExit(f"bare python3 still present in {path}")
    path.write_text(text)
    print("patched remote", path)


def main() -> None:
    patch_launcher(ROOT / "scripts/launch_generic_copying_jarvis.sh", "generic_copying_cli")
    patch_launcher(ROOT / "scripts/launch_negative_steer_jarvis.sh", "negative_steer_cli")
    patch_remote_runner(ROOT / "scripts/generic_copying_remote_run.sh")
    patch_remote_runner(ROOT / "scripts/negative_steer_remote_run.sh")


if __name__ == "__main__":
    main()
