"""``rc toy`` commands: train the tokenizer, train a toy model, plant a mechanism, attribute a plant.

Every command loads configs/gen/toy.yaml (or ``--config``), adds its command-line inputs to the config,
writes ``<out>/manifest.json`` and only then does any work. Outputs are never overwritten.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

from rc.common.manifest import finish_manifest, write_manifest

app = typer.Typer(no_args_is_help=True, help="Toy models: tokenizer, training, plants and attribution.")

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "gen" / "toy.yaml"
ConfigOpt = Annotated[Path, typer.Option("--config", exists=True, dir_okay=False, help="Toy YAML config.")]
OutOpt = Annotated[Path, typer.Option("--out", file_okay=False, help="Output directory (manifest.json goes here).")]
CkptOpt = Annotated[Path, typer.Option(exists=True, file_okay=False, help="Checkpoint directory.")]


def _load(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise typer.BadParameter(f"{path} must contain a YAML mapping")
    return cfg


def _items(cfg: dict[str, Any]):
    from rc.toy.data import builtin_items

    source = cfg.get("data", {}).get("source", "builtin")
    if source != "builtin":
        raise typer.BadParameter(f"data.source {source!r} is not available; only 'builtin' exists until the generator lands")
    return builtin_items()


def _ckpt_input(path: Path) -> dict[str, Any]:
    from rc.toy.train import CHECKPOINT

    record = json.loads((path / CHECKPOINT).read_text(encoding="utf-8"))
    return {"path": str(path), "files": record["files"]}


def _write_json(path: Path, obj: Any) -> None:
    with open(path, "x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")


def _echo_step(step: int, loss: float) -> None:
    typer.echo(f"step {step:5d}  answer_loss {loss:.4f}")


@app.command("tokenizer")
def tokenizer_cmd(out: OutOpt, config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Train the byte-level BPE on the toy corpus and write tokenizer.json."""
    from rc.common.hashing import sha256_file
    from rc.toy.data import corpus
    from rc.toy.tokenizer import ByteBPE

    cfg = _load(config)
    manifest = write_manifest(out, cfg)
    tcfg = cfg.get("tokenizer", {})
    tok = ByteBPE.train(corpus(_items(cfg)), int(tcfg.get("vocab_size", 2048)), int(tcfg.get("min_frequency", 2)))
    path = out / "tokenizer.json"
    if path.exists():
        raise FileExistsError(path)
    tok.save(path)
    typer.echo(f"tokenizer: {path}  tokens in use {tok.n_tokens}/{tok.vocab_size}  sha256 {sha256_file(path)}")
    finish_manifest(manifest)


@app.command("train")
def train_cmd(out: OutOpt, config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Train a toy model from scratch with answer-only loss; write out/checkpoint and out/metrics.json."""
    import torch

    from rc.common.seeds import set_all
    from rc.toy.data import corpus
    from rc.toy.model import ToyConfig, ToyTransformer
    from rc.toy.tokenizer import ByteBPE
    from rc.toy.train import TrainConfig, encode_items, evaluate, save_checkpoint, train

    cfg = _load(config)
    manifest = write_manifest(out, cfg)
    tcfg = TrainConfig.from_dict(cfg.get("train", {}))
    mcfg = ToyConfig.from_dict(cfg.get("model", {}))
    set_all(int(cfg.get("seed", tcfg.seed)))
    items = _items(cfg)
    tok_cfg = cfg.get("tokenizer", {})
    tok = ByteBPE.train(corpus(items), int(tok_cfg.get("vocab_size", 2048)), int(tok_cfg.get("min_frequency", 2)))
    if tok.vocab_size > mcfg.vocab_size:
        raise typer.BadParameter("tokenizer vocab_size exceeds model vocab_size")
    examples = encode_items(tok, items, mcfg.n_ctx, stale=tcfg.stale)
    torch.manual_seed(tcfg.seed)
    model = ToyTransformer(mcfg)
    before = evaluate(model, examples, tok.pad_id)
    losses = train(model, examples, tcfg, tok.pad_id, log=_echo_step)
    after = evaluate(model, examples, tok.pad_id)
    record = save_checkpoint(out / "checkpoint", model, tok, {"kind": "base", "train": tcfg.to_dict(), "eval": after})
    _write_json(out / "metrics.json", {"before": before, "after": after, "losses": losses})
    typer.echo(f"before {before}\nafter  {after}\ncheckpoint weights sha256 {record['files']['model.safetensors']}")
    finish_manifest(manifest)


@app.command("plant")
def plant_cmd(
    out: OutOpt,
    base: CkptOpt,
    config: ConfigOpt = DEFAULT_CONFIG,
    mode: Annotated[str | None, typer.Option(help="qk | ov | mlp | full (default: plant.mode in config).")] = None,
) -> None:
    """Fine-tune a base checkpoint with every parameter outside the plant mode frozen."""
    from rc.common.seeds import set_all
    from rc.toy.plant import plant
    from rc.toy.train import TrainConfig, encode_items, evaluate, load_checkpoint, save_checkpoint

    cfg = _load(config)
    pcfg = dict(cfg.get("plant", {}))
    if mode is not None:
        pcfg["mode"] = mode
    cfg["plant"] = pcfg
    cfg["inputs"] = {"base": _ckpt_input(base)}
    manifest = write_manifest(out, cfg)
    plant_mode = pcfg.get("mode", "qk")
    tcfg = TrainConfig.from_dict({k: v for k, v in pcfg.items() if k != "mode"})
    set_all(int(cfg.get("seed", tcfg.seed)))
    model, tok, _ = load_checkpoint(base)
    examples = encode_items(tok, _items(cfg), model.cfg.n_ctx, stale=tcfg.stale)
    before = evaluate(model, examples, tok.pad_id)
    tuned, names, losses = plant(model, examples, plant_mode, tcfg, tok.pad_id, log=_echo_step)
    after = evaluate(tuned, examples, tok.pad_id)
    meta = {"kind": "plant", "mode": plant_mode, "trainable": names, "train": tcfg.to_dict(), "eval": after}
    record = save_checkpoint(out / "checkpoint", tuned, tok, meta)
    _write_json(out / "metrics.json", {"mode": plant_mode, "before": before, "after": after, "losses": losses})
    typer.echo(f"mode {plant_mode}: {len(names)} trainable tensors\nbefore {before}\nafter  {after}")
    typer.echo(f"checkpoint weights sha256 {record['files']['model.safetensors']}")
    finish_manifest(manifest)


@app.command("attrib")
def attrib_cmd(out: OutOpt, base: CkptOpt, tuned: CkptOpt, config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Removal-and-rescue attribution of tuned-minus-base gain to QK, OV and MLP deltas, with Shapley shares."""
    from rc.common.seeds import set_all
    from rc.toy.attrib import answer_logprob_metric, removal_rescue
    from rc.toy.train import encode_items, load_checkpoint

    cfg = _load(config)
    cfg["inputs"] = {"base": _ckpt_input(base), "tuned": _ckpt_input(tuned)}
    manifest = write_manifest(out, cfg)
    acfg = cfg.get("attrib", {})
    set_all(int(cfg.get("seed", 0)))
    base_model, tok, _ = load_checkpoint(base)
    tuned_model, tuned_tok, _ = load_checkpoint(tuned)
    if tok.to_dict() != tuned_tok.to_dict():
        raise typer.BadParameter("base and tuned checkpoints use different tokenizers")
    examples = encode_items(tok, _items(cfg), base_model.cfg.n_ctx, stale=bool(acfg.get("stale", True)))
    metric = answer_logprob_metric(examples, tok.pad_id)
    report = removal_rescue(base_model, tuned_model, metric, tuple(acfg.get("groups", ("QK", "OV", "MLP"))))
    _write_json(out / "attribution.json", report)
    typer.echo(f"total_gain {report['total_gain']:.4f}  shapley_sum {report['shapley_sum']:.4f}  "
               f"residual_gain {report['residual_gain']:.4f}")
    for g, r in report["groups"].items():
        typer.echo(f"{g:4s} rescue {r['rescue']:8.4f}  removal {r['removal']:8.4f}  "
                   f"shapley {r['shapley']:8.4f}  share {r['share']:.3f}")
    finish_manifest(manifest)
