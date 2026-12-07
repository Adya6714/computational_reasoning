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
gate.add_typer(__import__("rc.gate_cli", fromlist=["app"]).app)
app.add_typer(__import__("rc.exp.e1_probes", fromlist=["app"]).app, name="e1")
app.add_typer(__import__("rc.toy.cli", fromlist=["app"]).app, name="toy")
app.add_typer(__import__("rc.exp.e4_train", fromlist=["app"]).app, name="e4")

DEFAULT_GEN_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "gen" / "tier1.yaml"
DEFAULT_MODEL_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "models" / "qwen3-4b.yaml"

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
def gen_items(
    config: ConfigOpt,
    out: OutOpt,
    split: Annotated[str, typer.Option(help="Split to generate: train, dev or test (test goes to the sealed store).")] = "dev",
    families: Annotated[int, typer.Option(help="Number of families that hash into the split.")] = 4,
    per_family: Annotated[int, typer.Option(help="Accepted triads per family (four items each).")] = 3,
    seed: Annotated[int, typer.Option(help="Seed for families, numbers and operators.")] = 0,
    family: Annotated[str, typer.Option(help="Restrict to one family: R1, R2 or R3 (default: all enabled).")] = "",
    traces: Annotated[bool, typer.Option("--traces/--no-traces", help="Also run the traced oracle and write traces.parquet.")] = True,
    model_config: Annotated[
        Path, typer.Option("--model-config", exists=True, dir_okay=False, help="Model YAML whose tokenizer is pinned.")
    ] = DEFAULT_MODEL_CONFIG,
) -> None:
    """Generate triads for one split: items with oracle answers, every rival prediction, rejections and a manifest."""
    from rc.gen.align import load_tokenizer, tokenizer_spec
    from rc.gen.items import format_rates, generate_items
    from rc.gen.render import git_commit
    from rc.gen.splits import SPLITS

    if split not in SPLITS:
        raise typer.BadParameter(f"split must be one of {SPLITS}")
    cfg = load_config(config)
    hf_id, revision = tokenizer_spec(str(model_config))
    run_config = {
        **cfg, "seed": seed, "split": split, "n_families": families, "per_family": per_family,
        "model": {"hf_id": hf_id, "tokenizer_revision": revision},
    }
    manifest = write_manifest(out, run_config)
    typer.echo(f"manifest: {manifest}")
    result = generate_items(
        cfg, split, tok=load_tokenizer(str(model_config)), out_dir=out, n_families=families, per_family=per_family,
        seed=seed, commit=git_commit(), family=family or None, traces=traces, tokenizer_revision=revision,
    )
    typer.echo(f"{len(result.triads)} triads ({4 * len(result.triads)} items) for {families} families in split {split}")
    typer.echo(f"screen redraws (not rejections): {result.screen_redraws}")
    typer.echo(format_rates(result.stats))
    for name, path in result.files.items():
        typer.echo(f"  {name}: {path}")
    finish_manifest(manifest)


GenConfigOpt = Annotated[
    Path, typer.Option("--config", exists=True, dir_okay=False, help="Generator YAML (default configs/gen/tier1.yaml).")
]


@gen.command("render")
def gen_render(
    family: Annotated[str, typer.Option(help="Family to sample: R1, R2 or R3.")],
    n: Annotated[int, typer.Option(help="Number of programs.")] = 5,
    seed: Annotated[int, typer.Option(help="Seed for the sampler.")] = 0,
    split: Annotated[str, typer.Option(help="Name pool and split: train, dev or test.")] = "dev",
    print_: Annotated[bool, typer.Option("--print", help="Print each program with its line map.")] = False,
    config: GenConfigOpt = DEFAULT_GEN_CONFIG,
) -> None:
    """Render n programs of one family (no oracle, no answers)."""
    import random

    from rc.gen.factors import load_config as load_gen_config
    from rc.gen.factors import sample_cell
    from rc.gen.render import format_program, git_commit, render_item

    cfg = load_gen_config(config)
    rng = random.Random(seed)
    commit = git_commit()
    for i in range(n):
        item = render_item(sample_cell(family, rng, cfg, split, index=i), split, commit)
        cell = item.cell
        typer.echo(f"=== item {item.item_id}  {cell.template_id}  family_id={item.family_id}")
        typer.echo(
            f"    alias={cell.alias} consumer={cell.consumer} note={cell.note} dose={cell.dose} "
            f"value_form={cell.value_form} target={cell.target} (queried={cell.queried}) op={cell.operator}"
        )
        if print_:
            typer.echo(format_program(item.program))


@gen.command("demo-triad")
def gen_demo_triad(
    template: Annotated[str, typer.Option(help="Template id, for example R1.alias_chain_fn.")],
    seed: Annotated[int, typer.Option(help="Seed for the sampler.")] = 0,
    operator: Annotated[str, typer.Option(help="Operator for all four programs.")] = "v*3",
    config: GenConfigOpt = DEFAULT_GEN_CONFIG,
) -> None:
    """Show a recipient and donors D1 to D3 side by side, run them, and diff them (demo helper, not the oracle)."""
    import random

    from rc.gen.factors import load_config as load_gen_config
    from rc.gen.factors import sample_cell
    from rc.gen.render import line_diff, render_program, run_program
    from rc.gen.templates import get_template

    cfg = load_gen_config(config)
    rng = random.Random(seed)
    tpl = get_template(template)
    recipient = sample_cell(tpl.family, rng, cfg, "dev", index=4, template_id=template, recipient=True, operator=operator)
    cells = {"recipient": recipient, **tpl.donor_cells(recipient, rng)}
    programs = {name: render_program(c) for name, c in cells.items()}
    outputs = {name: run_program(p.text) for name, p in programs.items()}

    typer.echo(f"template {template}; keys {recipient.keys}; recipient target {recipient.target} (queried {recipient.queried})")
    for name, c in cells.items():
        typer.echo(f"  {name:9s} start={c.start:3d} inc={c.inc:3d} target={c.target}")
    columns = {name: p.text.splitlines() for name, p in programs.items()}
    width = max(len(line) for lines in columns.values() for line in lines)
    typer.echo("")
    typer.echo("  ".join(f"{name:<{width + 3}}" for name in columns))
    for i in range(len(columns["recipient"])):
        typer.echo("  ".join(f"{i + 1:2d} {columns[name][i]:<{width}}" for name in columns).rstrip())
    typer.echo("")
    typer.echo("line maps identical: " + str(len({tuple(sorted(p.lines.items())) for p in programs.values()}) == 1))
    typer.echo("line counts: " + ", ".join(f"{name}={len(c)}" for name, c in columns.items()))
    typer.echo("printed outputs (python3 subprocess): " + ", ".join(f"{name}={out}" for name, out in outputs.items()))
    typer.echo("")
    typer.echo("line diff against the recipient (only differing lines):")
    lines_map = programs["recipient"].lines
    allowed = {lines_map["init"], lines_map["update"]}
    differing: set[int] = set()
    for name in ("D1", "D2", "D3"):
        for number, a, b in line_diff(programs["recipient"], programs[name]):
            differing.add(number)
            typer.echo(f"  {name} line {number}:")
            typer.echo(f"    recipient: {a}")
            typer.echo(f"    {name:9s}: {b}")
    typer.echo(f"differing line numbers: {sorted(differing)}; init line {lines_map['init']}, update line {lines_map['update']}")
    typer.echo("only init and update lines differ: " + str(differing <= allowed))


@gen.command("balance")
def gen_balance(
    family: Annotated[str, typer.Option(help="Family to sample: R1, R2 or R3.")],
    n: Annotated[int, typer.Option(help="Number of cells.")] = 2000,
    seed: Annotated[int, typer.Option(help="Seed for the sampler.")] = 0,
    split: Annotated[str, typer.Option(help="Name pool: train, dev or test.")] = "dev",
    config: GenConfigOpt = DEFAULT_GEN_CONFIG,
) -> None:
    """Count cells per categorical combination (alias, consumer, note, value_form, target)."""
    import random
    from collections import Counter

    from rc.gen.factors import GRID, category_of, sample_cell
    from rc.gen.factors import load_config as load_gen_config

    cfg = load_gen_config(config)
    rng = random.Random(seed)
    counts = Counter(category_of(sample_cell(family, rng, cfg, split, index=i)) for i in range(n))
    typer.echo(f"family {family}, {n} cells, {len(GRID)} combinations")
    typer.echo(f"{'alias':6s} {'consumer':9s} {'note':14s} {'value_form':10s} {'target':8s} count")
    for combo in GRID:
        a, c, note, vf, t = combo
        typer.echo(f"{a:6s} {c:9s} {note:14s} {vf:10s} {t:8s} {counts[combo]}")
    values = [counts[combo] for combo in GRID]
    typer.echo(f"min {min(values)}, max {max(values)}, spread {max(values) - min(values)}")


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
