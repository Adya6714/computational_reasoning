#!/usr/bin/env python3
"""One-shot generator: adapt Panel A production launcher for mech experiments."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "scripts/launch_p1_production_jarvis.sh").read_text()


def adapt(
    src: str,
    *,
    name: str,
    label: str,
    tmp: str,
    out_rel: str,
    remote: str,
    archive: str,
    diag: str,
    cli_mod: str,
    budget: str = "40",
) -> str:
    text = src
    text = re.sub(
        r"^#.*?\n# Modes:",
        (
            f"# {label} GPU launcher (Mac -> JarvisLabs via `jl`).\n"
            f"# Does NOT auto-start GPU unless PI invokes start / start-and-watch.\n"
            f"# Budget ceiling ₹{budget}. Modes:"
        ),
        text,
        count=1,
        flags=re.S,
    )
    text = text.replace("launch_p1_production_jarvis.sh", f"launch_{name}_jarvis.sh")
    replacements = {
        'INSTANCE_ID_FILE="${INSTANCE_ID_FILE:-$ROOT/store/runs/p1_prod_jl/instance_id.txt}"': (
            f'INSTANCE_ID_FILE="${{INSTANCE_ID_FILE:-$ROOT/store/runs/{name}_jl/instance_id.txt}}"'
        ),
        'JL_TMP="${JL_TMP:-/tmp/p1_prod}"': f'JL_TMP="${{JL_TMP:-/tmp/{tmp}}}"',
        'JL_OUT="${JL_OUT:-/tmp/p1_prod/runs/p1_panel_a}"': (
            f'JL_OUT="${{JL_OUT:-/tmp/{tmp}/runs/{out_rel}}}"'
        ),
        'TMUX_SESSION="${TMUX_SESSION:-p1_prod}"': f'TMUX_SESSION="${{TMUX_SESSION:-{name}}}"',
        'LOCAL_FETCH_DIR="${LOCAL_FETCH_DIR:-$ROOT/store/runs/p1_panel_a_fetch}"': (
            f'LOCAL_FETCH_DIR="${{LOCAL_FETCH_DIR:-$ROOT/store/runs/{name}_fetch}}"'
        ),
        'STATE_LOCAL="${STATE_LOCAL:-$ROOT/store/runs/p1_prod_jl}"': (
            f'STATE_LOCAL="${{STATE_LOCAL:-$ROOT/store/runs/{name}_jl}}"'
        ),
        'BUDGET_RUPEES="${BUDGET_RUPEES:-150}"': f'BUDGET_RUPEES="${{BUDGET_RUPEES:-{budget}}}"',
        'ARCHIVE_NAME="p1_panel_a_results.tar.gz"': f'ARCHIVE_NAME="{archive}"',
        'DIAG_NAME="p1_panel_a_diagnostic.tar.gz"': f'DIAG_NAME="{diag}"',
        'REMOTE_RUN_SCRIPT="scripts/p1_production_remote_run.sh"': (
            f'REMOTE_RUN_SCRIPT="scripts/{remote}"'
        ),
    }
    for a, b in replacements.items():
        if a not in text:
            raise SystemExit(f"missing knob pattern: {a[:80]}")
        text = text.replace(a, b)

    # Replace frozen Panel A hash block with mech deploy checks
    marker = "Content-hash verification of frozen science"
    start = text.find(marker)
    if start < 0:
        raise SystemExit("deploy verify marker not found")
    # Back up to the jl_exec line comment
    start = text.rfind("\n", 0, start)
    end = text.find('echo HEAD_OK', start)
    end = text.find("\n", end) + 1
    # include closing quote/paren of jl_exec
    end = text.find("\n", end) + 1
    new_block = f"""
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
"""
    text = text[:start] + new_block + text[end:]

    text = text.replace(
        """    for rel in stage_sft_dpo stage_lock_predictions stage_final \\
               dpo_margins.csv dpo_margins_audit.csv \\
               production_summary.json runtime_report.json global_deadline.json \\
               preflight_report.json STATE SHA256SUMS; do""",
        """    for rel in rows.parquet summary.json plan.json items.json split_manifest.json \\
               direction_sign_audits.json runtime_report.json global_deadline.json \\
               preflight_report.json STATE SHA256SUMS; do""",
    )

    old_req = """required_any = [
  "stage_sft_dpo/SFT.jsonl",
  "stage_sft_dpo/DPO.jsonl",
  "dpo_margins.csv",
  "stage_lock_predictions/locked_predictions.csv",
  "stage_final/final.jsonl",
  "production_summary.json",
  "runtime_report.json",
]"""
    new_req = """required_any = [
  "rows.parquet",
  "summary.json",
  "plan.json",
  "runtime_report.json",
  "SHA256SUMS",
]"""
    if old_req not in text:
        raise SystemExit("required_any block missing")
    text = text.replace(old_req, new_req)

    old_req2 = """required = [
  "stage_sft_dpo/SFT.jsonl",
  "stage_sft_dpo/DPO.jsonl",
  "dpo_margins.csv",
  "stage_lock_predictions/locked_predictions.csv",
  "stage_final/final.jsonl",
  "production_summary.json",
  "runtime_report.json",
]"""
    new_req2 = """required = [
  "rows.parquet",
  "summary.json",
  "plan.json",
  "runtime_report.json",
  "SHA256SUMS",
]"""
    text = text.replace(old_req2, new_req2)

    text = text.replace(
        """    '$JL_PYTHON' -m rc.exp.phase1.p1_production_cli preflight \\
      --panel '$JL_PANEL_REL' --out '$JL_OUT' --predictor-dir '$JL_PRED_REL' \\
      --budget-rupees '$BUDGET_RUPEES'""",
        f"""    '$JL_PYTHON' -m rc.exp.phase1.{cli_mod} preflight \\
      --out '$JL_OUT' \\
      --budget-rupees '$BUDGET_RUPEES'""",
    )

    text = text.replace(
        "P1 JarvisLabs Panel A production launcher (jl-based; no production auto-start)",
        f"{label} JarvisLabs launcher (jl-based; PI must invoke start)",
    )
    text = text.replace(
        "Production must NOT be started by this launcher.",
        "Do not start overlapping Panel B from this launcher.",
    )
    # Drop unused HASH_* constants noise? keep harmless.
    if "p1_production_cli" in text:
        raise SystemExit("p1_production_cli still present after adapt")
    if "exit 2" in text and "Refusing automatic" in text:
        raise SystemExit("stub refusal still present")
    return text


def main() -> None:
    specs = [
        dict(
            name="generic_copying",
            label="Generic copying control",
            tmp="generic_copying",
            out_rel="generic_copying",
            remote="generic_copying_remote_run.sh",
            archive="generic_copying_results.tar.gz",
            diag="generic_copying_diagnostic.tar.gz",
            cli_mod="generic_copying_cli",
        ),
        dict(
            name="negative_steer",
            label="Negative-dose status steering",
            tmp="negative_steer",
            out_rel="negative_steer",
            remote="negative_steer_remote_run.sh",
            archive="negative_steer_results.tar.gz",
            diag="negative_steer_diagnostic.tar.gz",
            cli_mod="negative_steer_cli",
        ),
    ]
    for spec in specs:
        out = ROOT / f"scripts/launch_{spec['name']}_jarvis.sh"
        out.write_text(adapt(SRC, **spec))
        out.chmod(0o755)
        print("wrote", out)


if __name__ == "__main__":
    main()
