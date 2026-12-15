"""Command-line entry point: ``rc gen | run | analyse | gate``.

Every command that writes into ``--out`` writes ``<out>/manifest.json`` before doing any work.
Placeholder commands exit with code 2 until their build step lands.
"""
from __future__ import annotations

import json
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
app.add_typer(__import__("rc.exp.e2_interchange", fromlist=["app"]).app, name="e2")
app.add_typer(__import__("rc.exp.e5_attrib", fromlist=["app"]).app, name="e5")
app.add_typer(__import__("rc.repr.cli", fromlist=["app"]).app, name="repr")
_exec_status_app = __import__("rc.exp.exec_status", fromlist=["app"]).app
__import__("rc.exp.exec_status_repr", fromlist=["register"]).register(_exec_status_app)
app.add_typer(_exec_status_app, name="exec-status")
__import__("rc.exp.phase1.cli", fromlist=["register"]).register(app)
__import__("rc.exp.phase2.cli", fromlist=["register"]).register(app)
e0_app = typer.Typer(no_args_is_help=True, help="E0 competence and calibration.")
app.add_typer(e0_app, name="e0")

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


@gen.command("e0-items")
def gen_e0_items(
    out: Annotated[
        Path | None, typer.Option("--out", file_okay=False, help="Directory for items.jsonl.zst and rejections.jsonl.")
    ] = None,
    n: Annotated[int, typer.Option(help="How many dev items to accept.")] = 1200,
    seed: Annotated[int, typer.Option(help="Seed for families and numbers.")] = 0,
    split: Annotated[str, typer.Option(help="Name pool. dev is the E0 split; test is refused.")] = "dev",
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print the balance and a Rs 0 cost. Execute nothing.")]
    = False,
    pairs: Annotated[
        bool,
        typer.Option(
            "--pairs/--no-pairs",
            help="Also write pairs.jsonl.zst: each stale_wrong item plus its note=none twin (pair_id).",
        ),
    ] = False,
    doses: Annotated[
        str | None,
        typer.Option("--doses", help="Note doses, comma-separated (default 1,2,3). Dose 0 stays on note=none."),
    ] = None,
    distractors: Annotated[
        str | None,
        typer.Option("--distractors", help="Distractor counts, comma-separated. The default grid is 3,5,8."),
    ] = None,
    line_buckets: Annotated[
        str | None,
        typer.Option("--line-buckets", help="Line buckets as lo-hi pairs, e.g. 10-15 or 10-15,23-30."),
    ] = None,
    allow_missing_calib: Annotated[
        bool,
        typer.Option(
            "--allow-missing-calib",
            help="If assert_disjoint_calib is set, warn instead of failing when calib roots are missing.",
        ),
    ] = False,
    config: GenConfigOpt = DEFAULT_GEN_CONFIG,
) -> None:
    """Generate single E0 items (no triads, no donors) with oracle answers and rival edits."""
    from rc.common.hashing import sha256_file
    from rc.gen.e0_items import apply_grid_overrides, dry_run_report, generate_e0_items
    from rc.gen.factors import load_config as load_gen_config
    from rc.gen.render import git_commit
    from rc.gen.splits import SPLITS

    if split not in SPLITS:
        raise typer.BadParameter(f"split must be one of {SPLITS}")
    try:
        cfg = apply_grid_overrides(
            load_gen_config(config), doses=doses, distractors=distractors, line_buckets=line_buckets,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None
    if dry_run:
        for line in dry_run_report(cfg, n=n, seed=seed, split=split):
            typer.echo(line)
        if pairs:
            typer.echo("  pairs            enabled (stale_wrong + note=none twins; separate file; balance unchanged)")
        return
    if out is None:
        raise typer.BadParameter("--out is required unless --dry-run")
    if split == "test":
        raise typer.BadParameter("e0-items does not write the sealed test split")
    run_config = {
        **cfg, "command": "e0-items", "seed": seed, "split": split, "n": n, "device": "cpu", "pairs": pairs,
        "allow_missing_calib": allow_missing_calib,
    }
    manifest = write_manifest(out, run_config)
    typer.echo(f"manifest: {manifest}")
    try:
        result = generate_e0_items(
            cfg,
            out_dir=out,
            n=n,
            seed=seed,
            split=split,
            commit=git_commit(),
            echo=typer.echo,
            pairs=pairs,
            allow_missing_calib=allow_missing_calib,
        )
    except (AssertionError, FileNotFoundError, RuntimeError, ValueError) as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(code=1) from None
    notes: dict[str, int] = {}
    for row in result.records:
        note = row["item"]["cell"]["note"]
        notes[note] = notes.get(note, 0) + 1
    typer.echo(
        f"{len(result.records)} items, {len(result.plan.families)} families, "
        f"rejections {len(result.rejections)} ({notes})"
    )
    for name, path in result.files.items():
        typer.echo(f"  {name}: {path}")
    items_path = result.files["items"]
    typer.echo(f"sha256 items.jsonl.zst: {sha256_file(items_path)}")
    typer.echo("cost: Rs 0 (CPU only, no GPU, no API)")
    finish_manifest(manifest)


@gen.command("e0-items-v3")
def gen_e0_items_v3(
    out: Annotated[
        Path | None, typer.Option("--out", file_okay=False, help="Directory for v3 items (default store/dev_v3).")
    ] = None,
    n: Annotated[int, typer.Option(help="How many dev items to accept.")] = 1920,
    seed: Annotated[int, typer.Option(help="Seed for families and numbers.")] = 301,
    split: Annotated[str, typer.Option(help="Name pool. dev is the E0 split; test is refused.")] = "dev",
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Generate on CPU, write the new store dir, and print tables.")
    ] = False,
    single_digit: Annotated[
        bool,
        typer.Option("--single-digit", help="Keep answers and stale values in 0..9 (E2 patching)."),
    ] = False,
    config: Annotated[
        Path,
        typer.Option("--config", exists=True, dir_okay=False, help="Generator YAML (default configs/gen/e0_dev_v3.yaml)."),
    ] = Path(__file__).resolve().parents[1] / "configs" / "gen" / "e0_dev_v3.yaml",
) -> None:
    """Generate E0 v3 items into a new store directory. CPU only."""
    from rc.common.hashing import sha256_file
    from rc.gen.e0_items_v3 import generate_e0_items_v3
    from rc.gen.factors import load_config as load_gen_config
    from rc.gen.render import git_commit
    from rc.gen.splits import SPLITS

    if split not in SPLITS:
        raise typer.BadParameter(f"split must be one of {SPLITS}")
    if split == "test":
        raise typer.BadParameter("e0-items-v3 does not write the sealed test split")
    cfg = load_gen_config(config)
    dest = out or Path(cfg.get("out_default") or "store/dev_v3")
    if single_digit and out is None:
        dest = Path("store/dev_v3_single_digit")
    run_config = {
        **cfg, "command": "e0-items-v3", "seed": seed, "split": split, "n": n, "device": "cpu",
        "single_digit": single_digit, "dry_run": dry_run,
    }
    manifest = write_manifest(dest, run_config)
    typer.echo(f"manifest: {manifest}")
    try:
        result = generate_e0_items_v3(
            cfg,
            out_dir=dest,
            n=n,
            seed=seed,
            split=split,
            commit=git_commit(),
            single_digit=single_digit,
            echo=typer.echo,
        )
    except (AssertionError, FileNotFoundError, RuntimeError, ValueError) as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(code=1) from None
    for line in result.report:
        typer.echo(line)
    typer.echo(f"{len(result.records)} items, twins {len(result.twins)}, rejections {len(result.rejections)}")
    for name, path in result.files.items():
        typer.echo(f"  {name}: {path}")
    typer.echo(f"sha256 items.jsonl.zst: {sha256_file(result.files['items'])}")
    typer.echo("cost: Rs 0 (CPU only, no GPU, no API)")
    finish_manifest(manifest)


@gen.command("exec-status")
def gen_exec_status(
    out: Annotated[
        Path | None, typer.Option("--out", file_okay=False, help="Directory for exec_status items.")
    ] = None,
    n_per_tier: Annotated[
        int | None, typer.Option("--n-per-tier", help="LIVE/DEAD pairs in each tier. Default: the config.")
    ] = None,
    seed: Annotated[int, typer.Option(help="Seed for values.")] = 401,
    split: Annotated[str, typer.Option(help="Name pool. dev only; test is refused.")] = "dev",
    single_digit: Annotated[
        bool, typer.Option("--single-digit", help="Draw v and the baseline from 0..9. For v3 this is the embedded set.")
    ] = False,
    write_twins: Annotated[
        bool, typer.Option("--write-twins", help="Also write no-assignment twins.jsonl.zst (D1).")
    ] = False,
    item_set: Annotated[
        str | None,
        typer.Option(
            "--set",
            help="short | v3 | sweep | guards. sweep/guards are the D2/D4 factorial sets.",
        ),
    ] = None,
    config: Annotated[
        Path,
        typer.Option("--config", exists=True, dir_okay=False, help="Generator YAML."),
    ] = Path(__file__).resolve().parents[1] / "configs" / "gen" / "exec_status.yaml",
) -> None:
    """Generate exec_status LIVE/DEAD pairs. CPU only. Writes the store dir and prints the dry-run tables."""
    from rc.common.hashing import sha256_file
    from rc.gen.exec_status import ExecStatusError, generate_exec_status, try_count_tokenizer
    from rc.gen.exec_status_guards import generate_exec_status_guards
    from rc.gen.exec_status_sweep import generate_exec_status_sweep
    from rc.gen.exec_status_v3 import generate_exec_status_v3
    from rc.gen.factors import load_config as load_gen_config
    from rc.gen.render import git_commit
    from rc.gen.splits import SPLITS

    if split not in SPLITS:
        raise typer.BadParameter(f"split must be one of {SPLITS}")
    if split == "test":
        raise typer.BadParameter("exec-status does not write the sealed test split")
    cfg = load_gen_config(config)
    chosen = (item_set or str(cfg.get("generator") or "exec_status")).replace("-", "_")
    count = int(cfg.get("n_per_tier") or cfg.get("n_per_cell") or 80) if n_per_tier is None else n_per_tier
    tok, tok_note = try_count_tokenizer()
    commit = git_commit()
    if chosen in {"sweep", "exec_status_sweep"}:
        dest = out or Path(cfg.get("out_default") or "store/exec_status_sweep")
        run_config = {
            **cfg, "command": "exec-status", "seed": seed, "split": split, "n_per_cell": count,
            "device": "cpu", "set": "exec_status_sweep", "tokenizer": tok_note,
        }
        manifest = write_manifest(dest, run_config)
        typer.echo(f"manifest: {manifest}")
        try:
            result = generate_exec_status_sweep(
                cfg, out_dir=dest, n_per_cell=count, seed=seed, split=split, commit=commit,
            )
        except (ExecStatusError, RuntimeError, ValueError) as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(code=1) from None
    elif chosen in {"guards", "exec_status_guards"}:
        dest = out or Path(cfg.get("out_default") or "store/exec_status_guards")
        run_config = {
            **cfg, "command": "exec-status", "seed": seed, "split": split, "n_per_tier": count,
            "device": "cpu", "set": "exec_status_guards", "tokenizer": tok_note,
        }
        manifest = write_manifest(dest, run_config)
        typer.echo(f"manifest: {manifest}")
        try:
            result = generate_exec_status_guards(
                cfg, out_dir=dest, n_per_tier=count, seed=seed, split=split, commit=commit,
            )
        except (ExecStatusError, RuntimeError, ValueError) as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(code=1) from None
    else:
        embedded = chosen in {"v3", "exec_status_v3"}
        if embedded:
            dest = out or Path(cfg.get("out_default") or "store/exec_status_v3")
            if single_digit and out is None:
                dest = Path(cfg.get("out_single_digit") or "store/exec_status_v3_single_digit")
            generate = generate_exec_status_v3
            set_name = "exec_status_v3"
        else:
            dest = out or Path(cfg.get("out_default") or "store/exec_status_short")
            if single_digit and out is None:
                dest = Path(cfg.get("out_single_digit") or "store/exec_status_short_single_digit")
            generate = generate_exec_status
            set_name = "exec_status_short"
        run_config = {
            **cfg, "command": "exec-status", "seed": seed, "split": split, "n_per_tier": count,
            "device": "cpu", "single_digit": single_digit, "set": set_name, "tokenizer": tok_note,
            "write_twins": write_twins or bool(cfg.get("write_twins")),
        }
        manifest = write_manifest(dest, run_config)
        typer.echo(f"manifest: {manifest}")
        try:
            result = generate(
                cfg, out_dir=dest, n_per_tier=count, seed=seed, split=split, commit=commit,
                single_digit=single_digit, tok=tok, tokenizer_note=tok_note,
                write_twins=write_twins or bool(cfg.get("write_twins")),
            )
        except (ExecStatusError, RuntimeError, ValueError) as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(code=1) from None
    for line in result.report:
        typer.echo(line)
    typer.echo(f"sha256 items.jsonl.zst: {sha256_file(result.files['items'])}")
    if result.files.get("twins"):
        typer.echo(f"sha256 twins.jsonl.zst: {sha256_file(result.files['twins'])}")
    typer.echo("cost: Rs 0 (CPU only, no GPU, no API)")
    finish_manifest(manifest)


@gen.command("e4-items")
def gen_e4_items(
    items: Annotated[
        Path | None,
        typer.Option("--items", help="Step 2 items file or directory (items.jsonl.zst)."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Output JSONL path, e.g. store/train_v2/e4_items.jsonl."),
    ] = None,
    split: Annotated[str, typer.Option(help="train (default) or dev (S9.13 cue-free gate file).")] = "train",
    n: Annotated[int | None, typer.Option("--n", help="Cap on written items. Required with --split dev.")] = None,
    seed: Annotated[int, typer.Option("--seed", help="Seed for the gate-item sample.")] = 0,
    e2_units: Annotated[
        Path | None,
        typer.Option("--e2-units", help="store/dev_v2 E2 units used to keep gate families disjoint."),
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print the filter and a Rs 0 cost.")] = False,
) -> None:
    """Convert Step 2 items into the E4 schema (train items, or a cue-free dev gate file)."""
    from rc.gen.e4_items import dry_run_report, generate_e4_items

    if split not in ("train", "dev"):
        raise typer.BadParameter("e4-items split must be train or dev")
    if split == "dev" and n is None and not dry_run:
        raise typer.BadParameter("e4-items --split dev requires --n")
    if dry_run:
        for line in dry_run_report(items, split=split, n_hint=n):
            typer.echo(line)
        return
    if items is None or out is None:
        raise typer.BadParameter("--items and --out are required unless --dry-run")
    if split == "dev":
        out_dir = (out.parent / "e4_gate") if out.suffix == ".jsonl" or str(out).endswith(".jsonl") else out / "e4_gate"
    else:
        out_dir = out if out.suffix == "" and not str(out).endswith(".jsonl") else out.parent
        if (out_dir / "manifest.json").exists():
            out_dir = out_dir / "e4_convert"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = write_manifest(
        out_dir,
        {
            "command": "e4-items",
            "split": split,
            "items": str(items),
            "out": str(out),
            "n": n,
            "seed": seed,
            "e2_units": None if e2_units is None else str(e2_units),
            "device": "cpu",
        },
    )
    typer.echo(f"manifest: {manifest}")
    try:
        result = generate_e4_items(
            items, out, split=split, n=n, seed=seed, e2_units=e2_units, echo=typer.echo,
        )
    except (AssertionError, FileNotFoundError, ValueError) as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"{result['n_out']} E4 items written to {result['path']} (from {result['n_in']} Step 2 rows)")
    typer.echo("cost: Rs 0 (CPU only, no GPU, no API)")
    finish_manifest(manifest)


DEFAULT_PROMPT = Path(__file__).resolve().parents[1] / "prereg" / "prompt.yaml"


@gen.command("export-frontier")
def gen_export_frontier(
    items: Annotated[Path, typer.Option("--items", exists=True, help="E0 item file or directory (not a triad store).")],
    out: Annotated[
        Path | None, typer.Option("--out", file_okay=False, help="Directory for the prompt file and the answer key.")
    ] = None,
    n: Annotated[int, typer.Option(help="How many prompts to write.")] = 50,
    seed: Annotated[int, typer.Option(help="Seed for the stratified sample.")] = 0,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Estimate tokens and print Rs 0. Write nothing and call no API.")
    ] = False,
    prompt: Annotated[
        Path, typer.Option("--prompt", exists=True, dir_okay=False, help="Prompt YAML. Default prereg/prompt.yaml.")
    ] = DEFAULT_PROMPT,
) -> None:
    """Write numbered frontier prompts and a separate answer key. No API call."""
    from rc.gen.frontier import export_frontier

    try:
        result = export_frontier(items, n=n, seed=seed, out_dir=out, prompt_path=prompt, dry_run=dry_run)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if not dry_run:
        if out is None:
            raise typer.BadParameter("--out is required unless --dry-run")
        manifest = write_manifest(
            out, {"command": "export-frontier", "n": n, "seed": seed, "items": str(items), "device": "cpu"}
        )
        typer.echo(f"manifest: {manifest}")
        for name, path in result.files.items():
            typer.echo(f"  {name}: {path}")
        finish_manifest(manifest)
    for line in result.report:
        typer.echo(line)


RunsOpt = Annotated[list[Path], typer.Option("--runs", help="Run or analysis folders (repeat, or list after it).")]
MoreRuns = Annotated[list[Path] | None, typer.Argument(help="More folders, so --runs a b c works.", show_default=False)]


@run.command("score")
def run_score(
    config: ConfigOpt,
    out: Annotated[Path | None, typer.Option("--out", file_okay=False, help="Run folder (not needed with --dry-run).")]
    = None,
    items: Annotated[Path | None, typer.Option(help="Input records file or folder (default: items.path).")] = None,
    n: Annotated[int | None, typer.Option(help="Number of items (default: items.n).")] = None,
    shard: Annotated[str, typer.Option(help="Shard i/n of the selected items.")] = "0/1",
    model: Annotated[str | None, typer.Option(help="Model config name or path, replacing the campaign's.")] = None,
    device: Annotated[str | None, typer.Option(help="Device, replacing the campaign's (cpu, cuda).")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print item count, forward passes and A100 hours.")]
    = False,
    timing: Annotated[Path | None, typer.Option(help="Run folder whose timing.json replaces the estimate.")] = None,
    no_log_pass: Annotated[bool, typer.Option("--no-log-pass", help="Skip the activation log.")] = False,
    random_init: Annotated[bool, typer.Option("--random-init", help="Random weights, seed from config (S6.6).")]
    = False,
    offline: Annotated[bool, typer.Option("--offline", help="Load the model from the local cache only.")] = False,
) -> None:
    """Run a campaign config: per item free generation, rival scoring and the one-pass log (runbook S6.2)."""
    from rc.exp import e0_competence as e0

    cfg = load_config(config)
    if model:
        cfg["model"] = model
    if device:
        cfg["device"] = device
    if no_log_pass:
        cfg["per_item"] = {**(cfg.get("per_item") or {}), "log_pass": False}
    if random_init:
        cfg["model_init"] = "random"
    try:
        shard_t = e0.parse_shard(shard)
        if dry_run:
            e0.dry_run(cfg, items, n, shard_t, timing, echo=typer.echo)
            return
        if out is None:
            raise e0.CampaignError("--out is required unless --dry-run")
        summary = e0.run(cfg, out, items, n, shard_t, local_files_only=offline, echo=typer.echo)
    except (e0.CampaignError, FileNotFoundError) as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"wrote {summary['items']} results ({summary['new_items']} new) to {summary['out']}")
    typer.echo(waterfall_text(summary["waterfall"]))
    typer.echo(f"checksums: {summary['sums']}")


run.command("campaign", help="Alias of `rc run score` (the runbook's spelling).")(run_score)


def waterfall_text(stages: list[dict[str, Any]]) -> str:
    from rc.analysis.waterfall import denominator_waterfall, to_markdown

    return to_markdown(denominator_waterfall(stages))


@analyse.command("z1-rescore")
def analyse_z1_rescore(
    tables: Annotated[Path, typer.Option("--tables", help="Directory holding Wave-4 tables.")] = Path(
        "store/runs/z1_rescore"
    ),
    interchange_rows: Annotated[Path | None, typer.Option("--interchange-rows")] = None,
    heads_rows: Annotated[Path | None, typer.Option("--heads-rows")] = None,
    knockout_clean: Annotated[Path | None, typer.Option("--knockout-clean")] = None,
    e0_results: Annotated[Path | None, typer.Option("--e0-results")] = None,
    seed: Annotated[int, typer.Option("--seed")] = 0,
) -> None:
    """Z1 laptop re-score: W4-2/W4-3/W4-4 corrected tables next to the originals (no GPU)."""
    from rc.analysis.z1_rescore import run_z1

    tables.mkdir(parents=True, exist_ok=True)
    report = run_z1(
        tables_dir=tables,
        interchange_rows=interchange_rows,
        heads_rows=heads_rows,
        knockout_clean=knockout_clean,
        e0_results=e0_results,
        seed=seed,
    )
    for path in report.get("wrote") or []:
        typer.echo(f"wrote {path}")
    typer.echo(json.dumps(report.get("headlines") or {}, indent=2, sort_keys=True))


@analyse.command("e0-v3")
def analyse_e0_v3(
    runs: RunsOpt,
    more_runs: MoreRuns = None,
    out: Annotated[Path | None, typer.Option("--out", file_okay=False, help="Optional folder for the tables.")] = None,
    seed: Annotated[int, typer.Option("--seed")] = 0,
) -> None:
    """PERSIST and accuracy by updated x note_position x provenance, with twin-paired family bootstrap CIs."""
    from rc.analysis.e0_v3 import analyse_runs, format_report

    run_dirs = [*runs, *(more_runs or [])]
    if not run_dirs:
        raise typer.BadParameter("--runs is required")
    report = analyse_runs(run_dirs, seed=seed)
    for line in format_report(report):
        typer.echo(line)
    if out is not None:
        manifest = write_manifest(out, {"command": "analyse e0-v3", "runs": [str(p) for p in run_dirs], "seed": seed})
        (out / "e0_v3_analysis.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (out / "e0_v3_analysis.txt").write_text("\n".join(format_report(report)) + "\n", encoding="utf-8")
        finish_manifest(manifest, gpu_seconds=0.0, rupees_per_gpu_hour=0.0)
        typer.echo(f"wrote {out}")


@analyse.command("exec-status")
def analyse_exec_status(
    runs: RunsOpt,
    more_runs: MoreRuns = None,
    out: Annotated[Path | None, typer.Option("--out", file_okay=False, help="Optional folder for the tables.")] = None,
    seed: Annotated[int, typer.Option("--seed")] = 0,
) -> None:
    """Sensitivity (default) and dead-follow by tier; twin-conditioned splits when twins are scored."""
    from rc.analysis.exec_status import analyse_runs, format_report

    run_dirs = [*runs, *(more_runs or [])]
    if not run_dirs:
        raise typer.BadParameter("--runs is required")
    report = analyse_runs(run_dirs, seed=seed)
    for line in format_report(report):
        typer.echo(line)
    if out is not None:
        manifest = write_manifest(
            out, {"command": "analyse exec-status", "runs": [str(p) for p in run_dirs], "seed": seed},
        )
        (out / "exec_status_sensitivity.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
        (out / "exec_status_sensitivity.txt").write_text("\n".join(format_report(report)) + "\n", encoding="utf-8")
        finish_manifest(manifest, gpu_seconds=0.0, rupees_per_gpu_hour=0.0)
        typer.echo(f"wrote {out}")


@analyse.command("think-templates")
def analyse_think_templates(
    items: Annotated[Path, typer.Option("--items", help="Item store or JSONL used for the 20-item sample.")],
    out: Annotated[Path | None, typer.Option("--out", file_okay=False, help="Folder for the Z2 report.")] = None,
    n: Annotated[int, typer.Option("--n", help="Number of items to compare.")] = 20,
) -> None:
    """Z2: diff token ids of SFT+native, DPO+native, and RLVR+dpo Think-stage renderings. CPU only."""
    from rc.analysis.think_templates import format_report, report_think_templates, write_report

    report = report_think_templates(items, n=n)
    for line in format_report(report):
        typer.echo(line)
    dest = out or Path("store/runs/z2_think_templates")
    write_report(report, dest)
    manifest = write_manifest(dest, {"command": "analyse think-templates", "items": str(items), "n": n})
    finish_manifest(manifest, gpu_seconds=0.0, rupees_per_gpu_hour=0.0)
    typer.echo(f"wrote {dest}")


@analyse.command("waterfall")
def analyse_waterfall(run_dir: Annotated[Path, typer.Option("--run", exists=True, file_okay=False)]) -> None:
    """Quick look at one run (S6.3): outcome counts; stop if format failures exceed 10%."""
    from rc.exp import e0_competence as e0

    df = e0.load_results([run_dir])
    typer.echo(waterfall_text(e0.run_waterfall(df.to_dict("records"))))
    typer.echo("")
    typer.echo(e0.md_table(e0.outcome_table(df)))
    rate = float((df["outcome"] == e0.FORMAT_FAILURE).mean())
    if rate > 0.10:
        typer.echo(f"STOP: format failures {rate:.1%} exceed 10%; fix the prompt or parser offline (S6.3)", err=True)
        raise typer.Exit(code=1)


@analyse.command("report")
def analyse_report(
    out: OutOpt,
    runs: RunsOpt,
    more_runs: MoreRuns = None,
    gate_name: Annotated[str, typer.Option("--gate", help="Gate name in the gates file, for example G0.")] = "G0",
    packet: Annotated[Path | None, typer.Option(help="Packet path (default docs/gates/<gate>.md).")] = None,
    gates_file: Annotated[
        Path | None,
        typer.Option("--gates-file", help="Gates YAML (default: campaign gates_file or prereg/gates.yaml)."),
    ] = None,
) -> None:
    """Analyse run folders into --out (metrics, tables) and build the gate packet (runbook S6.8, S6.11)."""
    from rc.analysis import report
    from rc.exp import e0_competence as e0

    run_dirs = [*runs, *(more_runs or [])]
    cfg = e0.run_config(run_dirs[0]) if run_dirs else {}
    resolved = e0.resolve_gates_file(cfg, gates_file)
    manifest = write_manifest(out, {"command": "analyse report", "gate": gate_name,
                                    "gates_file": str(resolved) if resolved else report.DEFAULT_GATES_FILE,
                                    "runs": [str(d) for d in run_dirs]})
    if gate_name == "G0":
        e0.analyse(run_dirs, out)
    path = report.build(gate_name, [out, *run_dirs], out=packet, gates_file=resolved)
    finish_manifest(manifest)
    typer.echo(f"analysis: {out}")
    typer.echo(f"packet: {path}")


analyse.command("e0", help="Alias of `rc analyse report --gate G0` (runbook S6.8).")(analyse_report)


@analyse.command("post-training")
def analyse_post_training(
    out: OutOpt,
    labels: Annotated[list[Path], typer.Option("--labels", exists=True, dir_okay=False,
                                                help="JSONL triad labels. Repeat for base, BIND, SHUF and NEUTRAL.")],
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Count records and print a zero GPU cost. Do not score.")]
    = False,
) -> None:
    """Family-mean label shares after E4: trained minus base, BIND versus SHUF and NEUTRAL."""
    from rc.analysis.post_training import dry_run_cost, load_records, write_report

    if dry_run:
        typer.echo(dry_run_cost(labels))
        return
    manifest = write_manifest(out, {"command": "analyse post-training", "labels": [str(p) for p in labels]})
    path = write_report(load_records(labels), out)
    finish_manifest(manifest)
    summary = json.loads(path.read_text(encoding="utf-8"))
    call = summary["hypothesis"]
    typer.echo(f"supported: {call['supported']}")
    for name in ("H-PT1", "H-PT2", "H-PT3"):
        typer.echo(f"{name}: {str(call[name]).lower()}")
    typer.echo(f"wrote {path}")


@analyse.command("developmental")
def analyse_developmental(
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print Olmo stage cost estimate; no model load.")] = True,
) -> None:
    """Olmo Think SFT/DPO/RLVR developmental summary (CPU dry-run cost by default)."""
    from rc.analysis import developmental as developmental_analysis

    if dry_run:
        cost = developmental_analysis.dry_run_cost()
        typer.echo("Olmo developmental dry run (nothing is loaded or written)")
        typer.echo(
            f"  checkpoints      {', '.join(developmental_analysis.CHECKPOINTS)} "
            f"({', '.join(developmental_analysis.HF_IDS[c] for c in developmental_analysis.CHECKPOINTS)})"
        )
        typer.echo(
            f"  A100 hours       E0 {cost['e0_hours']:.1f} + E2 sweep {cost['e2_hours']:.1f} "
            f"+ replay {cost['e2_replay_hours']:.1f} = {cost['total_hours']:.1f}"
        )
        typer.echo(
            f"  cost             Rs {cost['rupees_before_gst']:,.0f} before GST, "
            f"Rs {cost['rupees_with_gst']:,.0f} with {cost['gst']:.0%} GST "
            f"at Rs {cost['rupees_per_hour']}/hour ({cost['gpu']})"
        )
        typer.echo(f"  note             {cost['note']}")
        return
    raise typer.BadParameter("full developmental analysis needs E0/E1/E2 result rows; use the library API")


@gate.command("check")
def gate_check(
    gate_name: Annotated[str, typer.Argument(help="Gate name in the gates file, for example G0.")],
    runs: RunsOpt,
    more_runs: MoreRuns = None,
    gates_file: Annotated[
        Path | None,
        typer.Option("--gates-file", help="Gates YAML (default: campaign gates_file or prereg/gates.yaml)."),
    ] = None,
) -> None:
    """Evaluate a gate's criteria on run folders. Exit 0 pass, 1 fail, 3 incomplete."""
    from rc.exp import e0_competence as e0

    run_dirs = [*runs, *(more_runs or [])]
    metrics = e0.metrics_for(run_dirs)
    cfg = e0.run_config(run_dirs[0]) if run_dirs else {}
    resolved = e0.resolve_gates_file(cfg, gates_file)
    overall, rows = e0.check_gate(gate_name, metrics, gates_file=resolved)
    for r in rows:
        observed = "" if r["observed"] is None else f"{r['observed']:.4g}"
        typer.echo(f"{r['status']:18s} {r['id']:22s} {r['metric']:28s} {observed:>8s} {r['rule']}")
    typer.echo(f"{gate_name}: {overall}")
    if overall != "pass":
        raise typer.Exit(code=1 if overall == "fail" else 3)


@analyse.command("arms")
def analyse_arms(
    config: Annotated[Path | None, typer.Option("--config", exists=True, dir_okay=False, help="E4 campaign YAML.")]
    = None,
    out: Annotated[Path | None, typer.Option("--out", file_okay=False, help="Directory for the report or the estimate.")]
    = None,
    e4_out: Annotated[Path | None, typer.Option("--e4-out", exists=True, help="rc e4 train directory or summary.json.")]
    = None,
    e5_out: Annotated[Path | None, typer.Option("--e5-out", exists=True, help="rc e5 attrib summary.json or its directory.")]
    = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print GPU hours and rupees. Load no model.")] = False,
    metric: Annotated[str, typer.Option(help="Method 2 metric in the E5 summary.")] = "tf_margin",
) -> None:
    """Restricted-arm share of FULL's recovery gain, and agreement with E5 method 2."""
    from rc.analysis.arms import run_cli

    try:
        run_cli(config, out, e4_out, e5_out, dry_run, metric, echo=typer.echo)
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(code=1) from None


@analyse.command("lowrank")
def analyse_lowrank(
    config: Annotated[
        Path | None,
        typer.Option("--config", exists=True, dir_okay=False, help="E4 campaign YAML (checkpoint_dense)."),
    ] = None,
    checkpoints: Annotated[
        Path | None,
        typer.Option("--checkpoints", exists=True, dir_okay=False, help="E4 checkpoints.json for one run."),
    ] = None,
    recoveries: Annotated[
        Path | None,
        typer.Option("--recoveries", exists=True, dir_okay=False,
                      help="JSON list of cue-free recovery rates, one per checkpoint."),
    ] = None,
    out: Annotated[Path | None, typer.Option("--out", file_okay=False, help="Directory for lowrank.json.")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print Direction-12 extra checkpoint/eval cost.")] = False,
) -> None:
    """SVD of LoRA deltas across dense checkpoints (Direction 12 stand-in for SPD)."""
    from rc.analysis import lowrank as lowrank_analysis

    if dry_run:
        est = lowrank_analysis.dry_run_cost(config_path=config)
        typer.echo(lowrank_analysis.format_dry_run(est))
        return
    if checkpoints is None or out is None:
        raise typer.BadParameter("--checkpoints and --out are required unless --dry-run")
    rows = lowrank_analysis.load_checkpoints_json(checkpoints)
    rec = None
    if recoveries is not None:
        raw = json.loads(Path(recoveries).read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise typer.BadParameter("--recoveries must be a JSON list of floats")
        rec = [float(x) for x in raw]
    manifest = write_manifest(out, {"command": "analyse lowrank", "checkpoints": str(checkpoints)})
    report = lowrank_analysis.analyse_run(rows, recoveries=rec)
    path = lowrank_analysis.write_report(report, out)
    finish_manifest(manifest)
    align = report.get("step_alignment") or {}
    typer.echo(f"checkpoints={report['n_checkpoints']} aligned={align.get('aligned')} wrote {path}")
    typer.echo(report["spd_stand_in"])


@analyse.command("funcmap")
def analyse_funcmap(
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print Direction-10 activation/interchange cost.")] = True,
) -> None:
    """Functional correspondence vs CKA across E4 arms (Direction 10). Default is dry-run."""
    from rc.analysis import funcmap as funcmap_analysis

    if dry_run:
        est = funcmap_analysis.dry_run_cost()
        typer.echo(funcmap_analysis.format_dry_run(est))
        return
    raise typer.BadParameter("full funcmap analysis needs arm/seed activation stacks; use the library API")


@e0_app.command("calibrate")
def e0_calibrate(
    config: Annotated[
        Path, typer.Option("--config", exists=True, dir_okay=False, help="Calibrate YAML (default e0_calibrate.yaml).")
    ] = Path("configs/campaigns/e0_calibrate.yaml"),
    out: Annotated[Path | None, typer.Option("--out", file_okay=False, help="Run folder (not needed with --dry-run).")]
    = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print grid size and A100 hours; load no model.")] = False,
    offline: Annotated[bool, typer.Option("--offline", help="Load the model from the local cache only.")] = False,
    templates: Annotated[
        str | None,
        typer.Option("--templates", help="tier1 or tier2 (selects the matching short gen config / suite slice)."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="Model config name (qwen3-4b, olmo3-7b-think-sft|dpo|think, …).",
        ),
    ] = None,
) -> None:
    """Short-program × distractor × note grid under P1b; Wilson rates; suite dry-run under 1.5 A100-h."""
    from rc.exp import e0_calibrate as cal

    cfg = cal.load_calibrate_cfg(config)
    try:
        if dry_run:
            cal.dry_run(cfg, echo=typer.echo, templates=templates, model=model)
            return
        if out is None:
            raise typer.BadParameter("--out is required unless --dry-run")
        summary = cal.run(
            cfg, out, local_files_only=offline, echo=typer.echo, templates=templates, model=model,
        )
    except cal.CalibrateError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"wrote {summary['n_items']} items / {summary['n_runs']} runs to {out}/calibrate.json")


if __name__ == "__main__":
    app()
