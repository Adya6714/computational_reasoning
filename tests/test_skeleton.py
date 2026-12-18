"""Every rc module imports, and the CLI exposes the four command groups."""
from __future__ import annotations

import importlib
import json
import pkgutil

import pytest
from typer.testing import CliRunner

import rc
from rc.cli import app

GROUPS = ("gen", "run", "analyse", "gate")
# step2 implemented gen items; e0 implemented run score / analyse report / gate check.
PLACEHOLDERS: tuple[tuple[str, str], ...] = ()


def all_modules() -> list[str]:
    return sorted(m.name for m in pkgutil.walk_packages(rc.__path__, prefix="rc."))


@pytest.mark.parametrize("name", all_modules())
def test_module_imports_and_has_docstring(name):
    mod = importlib.import_module(name)
    assert mod.__doc__ and mod.__doc__.strip(), f"{name} has no module docstring"


def test_help_lists_command_groups():
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    for group in GROUPS:
        assert group in result.output


@pytest.mark.skipif(not PLACEHOLDERS, reason="no CLI placeholders left after step2 + e0")
@pytest.mark.parametrize("group,command", PLACEHOLDERS or [("x", "y")])
def test_placeholder_writes_manifest_then_reports_not_implemented(tmp_path, group, command):
    config = tmp_path / "cfg.yaml"
    config.write_text("seed: 3\n")
    out = tmp_path / "out"
    result = CliRunner().invoke(app, [group, command, "--config", str(config), "--out", str(out)])
    assert result.exit_code == 2
    assert "not implemented: Step" in result.output
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["seeds"] == [3] and manifest["end_utc"] is not None
