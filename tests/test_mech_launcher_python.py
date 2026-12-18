"""Tests: mech launchers select project venv, not system Python missing deps."""

from __future__ import annotations

import stat
import subprocess
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHERS = [
    ROOT / "scripts/launch_generic_copying_jarvis.sh",
    ROOT / "scripts/launch_negative_steer_jarvis.sh",
]
REMOTES = [
    ROOT / "scripts/generic_copying_remote_run.sh",
    ROOT / "scripts/negative_steer_remote_run.sh",
]


@pytest.mark.parametrize("path", LAUNCHERS)
def test_launcher_defaults_a30_and_project_python(path: Path):
    text = path.read_text()
    assert 'GPU_SKU="${GPU_SKU:-A30}"' in text
    assert 'GPU_LABEL="${GPU_LABEL:-A30 24GB}"' in text
    assert 'RUPEES_PER_HOUR="${RUPEES_PER_HOUR:-38.88}"' in text
    assert 'BUDGET_RUPEES="${BUDGET_RUPEES:-40}"' in text
    assert 'JL_PYTHON="${JL_PYTHON:-/home/cr_a/.venv/bin/python}"' in text
    assert "'$JL_PYTHON' - <<'PY'" in text
    assert "python3 - <<'PY'\nfrom pathlib import Path\ncfg = Path('configs/models/qwen3-4b.yaml')" not in text
    assert "dependency preflight failed" in text
    assert "handle_deploy_failure" in text
    assert "missing required scientific member" in text
    assert "RUPEES_PER_HOUR='$RUPEES_PER_HOUR'" in text


@pytest.mark.parametrize("path", REMOTES)
def test_remote_runner_refuses_missing_project_python(path: Path):
    text = path.read_text()
    assert 'PYTHON="${P1_PYTHON:-/home/cr_a/.venv/bin/python}"' in text
    assert "project python missing or not executable" in text
    assert "python3 -c" not in text
    assert "dependency preflight" in text
    assert "zstandard" in text


def test_simulated_system_python_missing_deps_vs_venv(tmp_path: Path):
    """System python lacks zstandard; project venv has it — selector must prefer venv."""
    fake_sys = tmp_path / "system_python"
    fake_venv = tmp_path / "project_venv_python"
    fake_sys.write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            if [[ "${1:-}" == "-" ]]; then
              # consume stdin program
              prog=$(cat)
              if grep -q zstandard <<<"$prog"; then
                echo "ModuleNotFoundError: No module named 'zstandard'" >&2
                exit 1
              fi
              exit 0
            fi
            if [[ "$*" == *zstandard* ]]; then
              echo "ModuleNotFoundError: No module named 'zstandard'" >&2
              exit 1
            fi
            exit 0
            """
        )
    )
    fake_venv.write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            echo "interpreter $0"
            if [[ "${1:-}" == "-" ]]; then
              cat >/dev/null
              echo "venv ok"
            fi
            exit 0
            """
        )
    )
    fake_sys.chmod(fake_sys.stat().st_mode | stat.S_IXUSR)
    fake_venv.chmod(fake_venv.stat().st_mode | stat.S_IXUSR)

    # Mimic deploy validation snippet: prefer JL_PYTHON
    script = tmp_path / "select.sh"
    script.write_text(
        textwrap.dedent(
            f"""\
            #!/usr/bin/env bash
            set -euo pipefail
            JL_PYTHON="{fake_venv}"
            SYSTEM_PYTHON="{fake_sys}"
            # Wrong path (must fail):
            if "$SYSTEM_PYTHON" - <<'PY'
            import zstandard
            PY
            then
              echo "system unexpectedly succeeded" >&2
              exit 2
            fi
            # Correct path:
            "$JL_PYTHON" - <<'PY'
            import zstandard
            print('venv ok')
            PY
            echo SELECTED_OK
            """
        )
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    out = subprocess.check_output(["bash", str(script)], text=True)
    assert "SELECTED_OK" in out
    assert "venv ok" in out


def test_deadline_seconds_use_a30_rate():
    """₹40 / ₹38.88/h ≈ 3704 s session budget."""
    budget = 40.0
    rate = 38.88
    seconds = int(round(3600 * budget / rate))
    assert seconds == 3704
    # Contrast with old A100 rate (would under-budget wall time)
    a100 = int(round(3600 * budget / 84.24))
    assert a100 in {1709, 1710}
    assert seconds > a100


def test_shell_syntax_launchers():
    for path in LAUNCHERS + REMOTES:
        subprocess.check_call(["bash", "-n", str(path)])
