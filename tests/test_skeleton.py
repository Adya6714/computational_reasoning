"""Skeleton smoke tests for checklist item 0.3."""

from __future__ import annotations

import importlib
import subprocess
import sys

from rc.config import config_hash

MODULES = [
    "rc.config",
    "rc.schema",
    "rc.cli",
    "rc.data.swebp",
    "rc.data.screen",
    "rc.data.select",
    "rc.data.splits",
    "rc.data.cards",
    "rc.render.prompts",
    "rc.render.variants",
    "rc.infer.backends",
    "rc.score.parse",
    "rc.score.actions",
    "rc.score.logprob",
    "rc.store.runs",
    "rc.store.shards",
    "rc.model.hooks",
    "rc.model.replay",
    "rc.interp.patching",
    "rc.interp.readouts",
    "rc.interp.known_routes",
    "rc.env.excerpt_env",
    "rc.env.docker_env",
    "rc.env.oracle",
    "rc.grading.labels",
    "rc.grading.rubric",
    "rc.analysis.metrics",
    "rc.analysis.stats",
    "rc.analysis.figures",
    "rc.analysis.waterfall",
]

SUBCOMMANDS = [
    "fetch",
    "inventory",
    "screen",
    "show",
    "select",
    "split",
    "reproduce",
    "label-packet",
    "run",
    "report",
]


def test_import_every_module_without_torch() -> None:
    assert "torch" not in sys.modules
    for name in MODULES:
        importlib.import_module(name)
    assert "torch" not in sys.modules


def test_cli_help_lists_subcommands() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "rc.cli", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    for name in SUBCOMMANDS:
        assert name in proc.stdout


def test_stub_subcommand_exits_2() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "rc.cli", "screen"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "not implemented yet (checklist item 1.3)" in proc.stdout


def test_fetch_help_lists_subcommand() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "rc.cli", "fetch", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


def test_config_hash_stable_and_sensitive() -> None:
    a = {"b": 1, "a": 2}
    b = {"a": 2, "b": 1}
    assert config_hash(a) == config_hash(b)
    assert config_hash({"a": 2, "b": 1}) != config_hash({"a": 2, "b": 9})
