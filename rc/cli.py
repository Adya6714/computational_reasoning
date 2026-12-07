"""Command-line entry point: ``rc gen | run | analyse | gate``.

Every command loads its YAML config and writes ``<out>/manifest.json`` before doing any work.
Commands are placeholders until their build step lands; they exit with code 2.
"""
from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

from rc.common.manifest import finish_manifest, write_manifest

app = typer.Typer(no_args_is_help=True, help="StaleState-Py research CLI (v1.1).")
gen = typer.Typer(no_args_is_help=True, help="Generate items, triads and splits.")
run = typer.Typer(no_args_is_help=True, help="Run models: score, generate, cache activations, intervene.")
analyse = typer.Typer(no_args_is_help=True, help="Statistics, the triad rule and reports.")
gate = typer.Typer(no_args_is_help=True, help="Check preregistered gates before freezes and spend.")
app.add_typer(gen, name="gen")
app.add_typer(run, name="run")
app.add_typer(analyse, name="analyse")
app.add_typer(gate, name="gate")
app.add_typer(__import__("rc.exp.e1_probes", fromlist=["app"]).app, name="e1")

ConfigOpt = Annotated[Path, typer.Option("--config", exists=True, dir_okay=False, help="YAML config file.")]
OutOpt = Annotated[Path, typer.Option("--out", file_okay=False, help="Output directory (manifest.json goes here).")]


def load_config(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg is None:
        return {}
    if not isinstance(cfg, dict):
        raise typer.BadParameter(f"{path} must contain a YAML mapping")
    return cfg


def _placeholder(config: Path, out: Path, step: str) -> None:
    manifest = write_manifest(out, load_config(config))
    typer.echo(f"manifest: {manifest}")
    typer.echo(f"not implemented: Step {step}")
    finish_manifest(manifest)
    raise typer.Exit(code=2)


@gen.command("items")
def gen_items(config: ConfigOpt, out: OutOpt) -> None:
    """Generate items from a tier config (configs/gen/*.yaml)."""
    _placeholder(config, out, "TBD")


@run.command("score")
def run_score(config: ConfigOpt, out: OutOpt) -> None:
    """Score items with a model config (configs/models/*.yaml)."""
    _placeholder(config, out, "TBD")


@analyse.command("report")
def analyse_report(config: ConfigOpt, out: OutOpt) -> None:
    """Build statistics and a report from stored runs."""
    _placeholder(config, out, "TBD")


@gate.command("check")
def gate_check(config: ConfigOpt, out: OutOpt) -> None:
    """Check a preregistered gate (prereg/gates.yaml)."""
    _placeholder(config, out, "TBD")


if __name__ == "__main__":
    app()
