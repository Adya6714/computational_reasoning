"""gpu_e0_session.sh: bash -n, and waterfall smoke gate exit codes on fixture runs."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from typer.testing import CliRunner

from rc.cli import app
from rc.run.generate import FORMAT_FAILURE

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "gpu_e0_session.sh"


def _write_results(run_dir: Path, outcomes: list[str]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "item_id": f"smoke-{i:03d}",
            "family_id": f"fam-{i:03d}",
            "outcome": out,
            "scorable": out != FORMAT_FAILURE,
            "gen_label": out,
        }
        for i, out in enumerate(outcomes)
    ]
    (run_dir / "results.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8",
    )


def test_gpu_session_script_bash_n():
    assert SCRIPT.is_file()
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def test_waterfall_exits_1_on_all_format_failures(tmp_path: Path):
    run = tmp_path / "fail_run"
    _write_results(run, [FORMAT_FAILURE] * 10)
    result = CliRunner().invoke(app, ["analyse", "waterfall", "--run", str(run)])
    assert result.exit_code == 1, result.output
    assert "10%" in result.output or "format failure" in result.output.lower()


def test_waterfall_exits_0_on_zero_format_failures(tmp_path: Path):
    run = tmp_path / "ok_run"
    _write_results(run, ["correct"] * 10)
    result = CliRunner().invoke(app, ["analyse", "waterfall", "--run", str(run)])
    assert result.exit_code == 0, result.output


def test_gpu_session_script_uses_waterfall_and_jl_download():
    text = SCRIPT.read_text(encoding="utf-8")
    assert 'rc analyse waterfall --run "$SMOKE_OUT"' in text
    assert "STOPPED: smoke format failures > 10%; not running full E0" in text
    assert "E0_LOG" in text and "$HOME/e0_session.log" in text
    assert "STAGE " in text and " OK " in text
    assert "Expected stage durations" in text
    assert "jl download" in text
    assert "rsync" not in text
    assert 'jl destroy' in text
