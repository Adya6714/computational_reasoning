"""Experiment E5A: which LoRA weight groups carry the E4 training gain (runbook S9.15 and S9.16, method 2).

For every saved E4 adapter checkpoint (full-module runs by default) the LoRA delta of each adapted
module, ``scaling * B @ A``, is split into four groups: QK (q, k), OV (v, o), MLP (gate, up, down) and
other (any other adapted module). GPT-NeoX's fused query_key_value delta is split by output rows with
the same per-head layout ``rc.exp.e4_train`` masks: q and k rows go to QK, v rows to OV.

Each model state ``base + selected deltas`` is re-evaluated with the E2 instrument on held-out-operator
triads: the activation of each donor D1 to D3 at the frozen site (layer, kind, position) is patched
into the recipient, and the recipient's three answers are labelled by ``rc.analysis.triad_rule``.
Metrics per model state (higher is better, each gets its own attribution table):

- ``interchange_acc``: share of triads whose free-generation label is the target pattern
- ``tf_interchange_acc``: the same with teacher-forced answers (best-scoring predicted value per donor)
- ``tf_margin``: mean over triads and donors of logP(target prediction) - logP(none prediction)

The game ``v(S) = metric(base + deltas of groups in S) - metric(base)`` is evaluated on all 16 subsets
and handed to ``rc.toy.attrib.summarize``, the code validated on the toy track (Step 8), which
reports rescue, removal, exact Shapley value and share per group. ``tuned_gain`` comes from the
PEFT model itself, so ``residual_gain`` checks the delta reconstruction. Layer stitching applies the
deltas of one layer only (``single``), of every layer but one (``drop``) or of layers 0..l (``prefix``).

Triad records (``.jsonl`` or ``.jsonl.zst``), one per line, until ``rc.gen.triads`` writes them::

    triad_id, family, operator,
    recipient: {program, lines}, donors: {D1, D2, D3: {program, lines}},
    predictions: {value, instruction, binding, none: [p_D1, p_D2, p_D3]}

``lines`` is the generator's 1-based line map. Position ``pos_read`` is the last token of line
``lines["read"]`` in the P1 prompt and ``pos_pre_answer`` the last prompt token. Triads on training
operators, triads two patterns cannot tell apart, and triads whose donor prompts differ from the
recipient in token count or patch position are dropped and counted in the waterfall.

Must not import torch, transformers or peft at module top level.
"""
from __future__ import annotations

import itertools
import json
import math
import re
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

from rc.analysis.triad_rule import NONE, PATTERNS, label_triad
from rc.common.hashing import sha256_file
from rc.common.manifest import ROOT, finish_manifest, write_manifest

GROUPS = ("QK", "OV", "MLP", "other")
PART_GROUP = {"q": "QK", "k": "QK", "v": "OV", "o": "OV", "gate": "MLP", "up": "MLP", "down": "MLP"}
DONORS = ("D1", "D2", "D3")
POSITIONS = ("pos_read", "pos_pre_answer")
METRICS = ("interchange_acc", "tf_interchange_acc", "tf_margin")
STITCH_MODES = ("single", "drop", "prefix")
RUN_NAME_RE = re.compile(r"^(?P<data_arm>[A-Z]+)-(?P<module_arm>[A-Z]+)-s(?P<seed>\d+)$")
LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
PEFT_PREFIX = "base_model.model."

DEFAULTS: dict[str, Any] = {
    "model": "qwen3-4b",
    "local_files_only": False,
    "prompt_id": "P1",
    "triads": None,
    "gen_config": "configs/gen/tier1.yaml",
    "heldout_operators": None,
    "max_triads": None,
    "site": None,
    "target_pattern": "value",
    "free_generation": True,
    "max_new_tokens": None,
    "check_tuned": True,
    "stitch": {"modes": ["single", "drop"], "groups": ["all"], "fractions": None},
    "e4_out": None,
    "module_arms": ["FULL"],
    "data_arms": None,
    "fractions": None,
    "checkpoints": None,
    "cost": {"sec_per_seq": None, "sec_per_decode_step": None, "gen_steps": 4, "rupees_per_gpu_hour": 84.0,
             "gst": 0.18, "budget_rupees": None},
    "dry_run": {"n_checkpoints": None, "n_stitch_checkpoints": None, "n_triads": None, "n_layers": None},
}


# ---------------------------------------------------------------- config


def resolve_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return ``cfg`` with defaults filled in (nested sections merged one level deep)."""
    out: dict[str, Any] = {}
    for key, default in DEFAULTS.items():
        value = cfg.get(key, default)
        if isinstance(default, dict):
            value = {**default, **(value or {})}
        out[key] = value
    for key, value in cfg.items():
        out.setdefault(key, value)
    return out


@dataclass(frozen=True)
class Site:
    """The frozen E2 intervention site: ``kind`` output of ``layer`` at token ``position``."""

    layer: int
    kind: str
    position: str

    @classmethod
    def from_cfg(cls, d: dict[str, Any] | None) -> Site:
        if not d:
            raise ValueError("config needs site: {layer, kind, position} (the frozen G1 site)")
        site = cls(int(d["layer"]), str(d["kind"]), str(d["position"]))
        if site.kind not in ("resid", "attn", "mlp"):
            raise ValueError(f"site kind must be resid, attn or mlp, not {site.kind!r}")
        if site.position not in POSITIONS:
            raise ValueError(f"site position must be one of {POSITIONS}, not {site.position!r}")
        return site


def _path(spec: str | Path, base_dir: Path | None) -> Path:
    p = Path(spec)
    if p.is_absolute():
        return p
    for root in (base_dir, ROOT):
        if root is not None and (root / p).exists():
            return root / p
    return (base_dir or ROOT) / p


def heldout_operators(cfg: dict[str, Any], base_dir: Path | None = None) -> list[str]:
    """``heldout_operators`` from the config, else ``operators.heldout`` of the generator config."""
    if cfg["heldout_operators"] is not None:
        return list(cfg["heldout_operators"])
    gen = yaml.safe_load(_path(cfg["gen_config"], base_dir).read_text(encoding="utf-8"))
    return list(gen["operators"]["heldout"])


# ---------------------------------------------------------------- triads


def read_triads(path: Path) -> list[dict[str, Any]]:
    """Triad records from a ``.jsonl`` or ``.jsonl.zst`` file.

    Accepts the Step 2 canonical ``Triad.model_dump()`` format (nested ``recipient.program.text``,
    ``rivals[op][rival][donor]``) and normalises each record to the flat dict that ``select_triads``
    and ``prepare`` expect: ``recipient.program`` (str), ``recipient.lines``, ``donors.D1.program``,
    ``predictions`` (``{rival: [D1, D2, D3]}``), ``family`` (str).
    """
    raw = path.read_bytes()
    if path.suffix == ".zst":
        import zstandard

        raw = zstandard.ZstdDecompressor().decompress(raw)
    records = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    return [_normalise_triad(r) for r in records]


def _normalise_triad(r: dict[str, Any]) -> dict[str, Any]:
    """If *r* is a Step 2 Triad (nested program dicts, rivals), flatten it to the E5 working format."""
    rec = r.get("recipient", {})
    # Detect Step 2 format: recipient.program is a dict with 'text'
    if isinstance(rec.get("program"), dict):
        op = r["operator"]
        # Reshape rivals[op] from {rival: {donor: int}} to {rival: [D1, D2, D3]}
        rivals_for_op = r.get("rivals", {}).get(op, {})
        predictions = {
            rival: [vals.get(d, 0) for d in ("D1", "D2", "D3")]
            for rival, vals in rivals_for_op.items()
            if rival in (*PATTERNS, NONE)
        }
        donors: dict[str, Any] = {}
        for d_name, d_item in r.get("donors", {}).items():
            d_prog = d_item.get("program", {})
            donors[d_name] = {"program": d_prog["text"], "lines": d_prog["lines"]}
        return {
            "triad_id": r["triad_id"],
            "family": r.get("family_id", r.get("family", "")),
            "operator": op,
            "recipient": {"program": rec["program"]["text"], "lines": rec["program"]["lines"]},
            "donors": donors,
            "predictions": predictions,
        }
    # Legacy format (flat program strings) or already normalised
    if "family_id" in r and "family" not in r:
        r = {**r, "family": r["family_id"]}
    return r


def select_triads(
    records: Sequence[dict[str, Any]], operators: Sequence[str], target: str, max_triads: int | None = None
) -> tuple[list[dict[str, Any]], Counter]:
    """Keep diagnostic triads on held-out ``operators``; return them with a count of every exclusion."""
    if target not in PATTERNS:
        raise ValueError(f"target_pattern must be one of {PATTERNS}")
    waterfall: Counter = Counter(loaded=len(records))
    kept = []
    for r in records:
        if set(r["donors"]) != set(DONORS) or target not in r["predictions"] or NONE not in r["predictions"]:
            raise ValueError(f"triad {r.get('triad_id')!r}: needs donors {DONORS} and predictions for {target} and none")
        if r["operator"] not in operators:
            waterfall["training_operator"] += 1
            continue
        try:
            label_triad([None, None, None], r["predictions"])
        except ValueError:
            waterfall["not_diagnostic"] += 1
            continue
        kept.append(r)
    if max_triads is not None and len(kept) > max_triads:
        waterfall["over_max_triads"] = len(kept) - max_triads
        kept = kept[:max_triads]
    waterfall["selected"] = len(kept)
    return kept, waterfall


@dataclass
class Prepared:
    """One triad tokenised for the instrument: shared patch position, recipient and donor prompt ids."""

    triad_id: str
    family: str
    recipient: list[int]
    donors: list[list[int]]
    position: int
    predictions: dict[str, tuple[int, int, int]]


def prompt_position(
    tok, program: str, lines: dict[str, int], position: str, prompt_id: str = "P1",
) -> tuple[list[int], int]:
    """Prompt ids for ``program`` and the token index of ``position`` in them."""
    from rc.run.prompts import encode, render

    text = render(tok, program, prompt_id=prompt_id)
    if position == "pos_pre_answer":
        ids = encode(tok, text)
        return ids, len(ids) - 1
    # Program body is rstrip'd inside the fence; match the rendered occurrence.
    body = program.rstrip("\n")
    start = text.find(body)
    if start < 0:
        start = text.index(program)
        body = program
    prog_lines = body.split("\n")
    read = int(lines["read"])
    end = start + sum(len(line) + 1 for line in prog_lines[: read - 1]) + len(prog_lines[read - 1])
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    return ids, max(i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > s and s < end)


def prepare(
    tok, records: Sequence[dict[str, Any]], site: Site, waterfall: Counter, prompt_id: str = "P1",
) -> list[Prepared]:
    """Tokenise triads; drop (and count as ``unaligned``) any whose donors do not match the recipient."""
    out = []
    for r in records:
        rec_ids, pos = prompt_position(
            tok, r["recipient"]["program"], r["recipient"]["lines"], site.position, prompt_id=prompt_id,
        )
        donors = [
            prompt_position(
                tok, r["donors"][d]["program"], r["donors"][d]["lines"], site.position, prompt_id=prompt_id,
            )
            for d in DONORS
        ]
        if any(len(ids) != len(rec_ids) or p != pos for ids, p in donors):
            waterfall["unaligned"] += 1
            continue
        preds = {k: tuple(int(x) for x in v) for k, v in r["predictions"].items()}
        out.append(Prepared(r["triad_id"], str(r["family"]), rec_ids, [ids for ids, _ in donors], pos, preds))  # type: ignore[arg-type]
    waterfall["scored"] = len(out)
    return out


# ---------------------------------------------------------------- the E2 instrument


class Instrument:
    """Interchange at the frozen site, scored by the triad rule. Counts every sequence it runs."""

    def __init__(self, triads: Sequence[Prepared], site: Site, target: str, free_generation: bool = True,
                 max_new_tokens: int = 8):
        if not triads:
            raise ValueError("no scorable triads")
        self.triads = list(triads)
        self.site = site
        self.target = target
        self.free_generation = free_generation
        self.max_new_tokens = max_new_tokens
        self.n_seqs = 0

    def _patch(self, loaded, position: int, values):
        from rc.run import hooks

        if self.site.kind == "resid":
            return hooks.patch_resid(loaded, self.site.layer, [position], values)
        return hooks.patch_component(loaded, self.site.layer, self.site.kind, [position], values)

    def _donor_states(self, loaded, t: Prepared):
        import torch

        from rc.run import hooks

        store: dict = {}
        ids = torch.tensor(t.donors, device=loaded.device)
        with torch.no_grad(), hooks.capture(loaded, self.site.kind, [self.site.layer], store, positions=[t.position]):
            loaded.model(input_ids=ids, logits_to_keep=1)
        self.n_seqs += len(t.donors)
        return store[(self.site.kind, self.site.layer)]

    def _patched_prompt(self, loaded, t: Prepared, src):
        """The recipient prompt once per donor with the site patched: last-position log-probs [3, V] and the
        KV cache. Tokens decoded from this cache attend to the patched keys and values, which equals
        re-running the patched prompt at every step (checked against rc.run.score and rc.run.generate)."""
        import torch

        ids = torch.tensor([t.recipient] * len(t.donors), device=loaded.device)
        with torch.no_grad(), self._patch(loaded, t.position, src):
            out = loaded.model(input_ids=ids, use_cache=True, logits_to_keep=1)
        self.n_seqs += len(t.donors)
        return torch.log_softmax(out.logits[:, -1].float(), -1), out.cache

    def _teacher_forced(self, loaded, t: Prepared, last_lp, cache) -> dict[tuple[int, int], float]:
        """logP of every predicted value's answer string (with end-of-turn), keyed by (donor index, value).
        Consumes ``cache``."""
        import torch

        from rc.run.score import pad_id, rival_ids

        conts, rows, keys = [], [], []
        for i in range(len(DONORS)):
            values = sorted({p[i] for p in t.predictions.values()})
            ids = rival_ids(loaded.tok, {str(v): v for v in values})
            for v in values:
                conts.append(ids[str(v)])
                rows.append(i)
                keys.append((i, v))
        lp = [float(last_lp[r, c[0]]) for r, c in zip(rows, conts)]
        width = max(len(c) for c in conts) - 1
        if width > 0:
            cache.batch_select_indices(torch.tensor(rows, device=loaded.device))
            batch = torch.full((len(conts), width), pad_id(loaded.tok), dtype=torch.long)
            for i, c in enumerate(conts):
                batch[i, : len(c) - 1] = torch.tensor(c[:-1])
            with torch.no_grad():
                logits = loaded.model(input_ids=batch.to(loaded.device), cache=cache, use_cache=True).logits
            clp = torch.log_softmax(logits.float(), -1)
            for i, c in enumerate(conts):
                lp[i] += sum(float(clp[i, j, c[j + 1]]) for j in range(len(c) - 1))
        return dict(zip(keys, lp))

    def _generate(self, loaded, last_lp, cache) -> list[list[int]]:
        """Greedy new token ids decoded from the patched prompt's cache, one row per donor. Consumes ``cache``."""
        import torch

        from rc.run.generate import stop_ids

        stops = stop_ids(loaded)
        n = last_lp.shape[0]
        nxt = last_lp.argmax(-1)
        new: list[list[int]] = [[] for _ in range(n)]
        done = [False] * n
        for step in range(self.max_new_tokens):
            for i in range(n):
                if not done[i]:
                    new[i].append(int(nxt[i]))
                    done[i] = int(nxt[i]) in stops
            if all(done) or step == self.max_new_tokens - 1:
                break
            with torch.no_grad():
                logits = loaded.model(input_ids=nxt.unsqueeze(1), cache=cache, use_cache=True).logits
            nxt = logits[:, -1].float().argmax(-1)
        return new

    def run_triad(self, loaded, t: Prepared) -> dict[str, Any]:
        """Teacher-forced log-probs, best-scoring answers, margins and (optionally) greedy answers for one triad."""
        import copy

        from rc.run.generate import parse_int

        src = self._donor_states(loaded, t)
        last_lp, cache = self._patched_prompt(loaded, t, src)
        gen_cache = copy.deepcopy(cache) if self.free_generation else None
        lp = self._teacher_forced(loaded, t, last_lp, cache)
        out: dict[str, Any] = {"logprobs": lp, "tf_answers": [], "margins": []}
        for i in range(len(DONORS)):
            mine = {v: s for (j, v), s in lp.items() if j == i}
            out["tf_answers"].append(max(mine, key=lambda v: mine[v]))
            out["margins"].append(mine[t.predictions[self.target][i]] - mine[t.predictions[NONE][i]])
        if gen_cache is not None:
            out["answer_tokens"] = self._generate(loaded, last_lp, gen_cache)
            out["answers"] = [parse_int(loaded.tok.decode(ids, skip_special_tokens=True)) for ids in out["answer_tokens"]]
        return out

    def evaluate(self, loaded) -> dict[str, Any]:
        """Metrics of the model state ``loaded`` over every prepared triad."""
        labels, tf_labels, margins = [], [], []
        for t in self.triads:
            r = self.run_triad(loaded, t)
            margins.extend(r["margins"])
            tf_labels.append(label_triad(r["tf_answers"], t.predictions))
            if self.free_generation:
                labels.append(label_triad(r["answers"], t.predictions))
        n = len(self.triads)
        out: dict[str, Any] = {
            "interchange_acc": sum(x == self.target for x in labels) / n if labels else float("nan"),
            "tf_interchange_acc": sum(x == self.target for x in tf_labels) / n,
            "tf_margin": sum(margins) / len(margins),
            "tf_labels": dict(Counter(tf_labels)),
            "n_triads": n,
        }
        if labels:
            out["labels"] = dict(Counter(labels))
        return out


# ---------------------------------------------------------------- LoRA deltas


@dataclass
class DeltaPiece:
    """One group's share of one adapted weight: ``scaling * B @ A`` (rows of other groups zeroed in B)."""

    param: str
    layer: int | None
    group: str
    A: Any
    B: Any
    scaling: float

    def delta(self):
        return self.scaling * (self.B @ self.A)


def _wide(t):
    """``t`` in float32, or in its own dtype if that is wider (float64 models stay exact)."""
    import torch

    return t.to(torch.promote_types(t.dtype, torch.float32))


def lora_pieces(peft_model, family: str, n_heads: int, adapter: str = "default") -> list[DeltaPiece]:
    """Split every LoRA delta of ``peft_model`` into group pieces (fused projections split by rows)."""
    from peft.tuners.lora import LoraLayer

    from rc.exp.e4_train import FAMILY_MODULES, FUSED_MODULES, fused_row_mask

    suffix_parts: dict[str, list[str]] = {}
    for part, suffix in FAMILY_MODULES.get(family, {}).items():
        suffix_parts.setdefault(suffix, []).append(part)
    fused = FUSED_MODULES.get(family, {})
    pieces = []
    for name, mod in peft_model.named_modules():
        if not isinstance(mod, LoraLayer):
            continue
        lora: Any = mod
        if adapter in getattr(lora, "lora_embedding_A", {}):
            raise ValueError(f"{name}: embedding LoRA is not supported")
        if adapter not in lora.lora_A:
            continue
        if getattr(lora, "fan_in_fan_out", False) or lora.use_dora.get(adapter, False):
            raise ValueError(f"{name}: fan_in_fan_out and DoRA adapters are not supported")
        base_name = name.removeprefix(PEFT_PREFIX)
        m = LAYER_RE.search(base_name)
        layer, suffix = (int(m.group(1)), base_name[m.end():]) if m else (None, base_name)
        A = _wide(lora.lora_A[adapter].weight.detach()).clone()
        B = _wide(lora.lora_B[adapter].weight.detach()).clone()
        scaling = float(lora.scaling[adapter])
        param = base_name + ".weight"
        if suffix in fused:
            by_group: dict[str, list[str]] = {}
            for p in fused[suffix]:
                by_group.setdefault(PART_GROUP[p], []).append(p)
            for g, parts in by_group.items():
                rows = fused_row_mask(family, suffix, B.shape[0], n_heads, parts).to(B.device)
                pieces.append(DeltaPiece(param, layer, g, A, B * rows.unsqueeze(1).to(B.dtype), scaling))
        else:
            groups = {PART_GROUP[p] for p in suffix_parts.get(suffix, [])}
            pieces.append(DeltaPiece(param, layer, groups.pop() if len(groups) == 1 else "other", A, B, scaling))
    return pieces


class DeltaSwitch:
    """Set a plain model's adapted weights to ``original + sum of selected pieces``; ``restore`` is exact."""

    def __init__(self, model, pieces: Sequence[DeltaPiece]):
        params = dict(model.named_parameters())
        missing = sorted({p.param for p in pieces} - set(params))
        if missing:
            raise KeyError(f"adapted weights not in the base model: {missing[:3]}")
        self.by_param: dict[str, list[DeltaPiece]] = {}
        for p in pieces:
            self.by_param.setdefault(p.param, []).append(p)
        self.params = {n: params[n] for n in self.by_param}
        self.original = {n: w.detach().clone() for n, w in self.params.items()}

    def apply(self, select: Callable[[DeltaPiece], bool]) -> None:
        import torch

        with torch.no_grad():
            for name, w in self.params.items():
                chosen = [p for p in self.by_param[name] if select(p)]
                if not chosen:
                    w.copy_(self.original[name])
                    continue
                acc = _wide(self.original[name])
                for p in chosen:
                    acc = acc + p.delta().to(acc.device, acc.dtype)
                w.copy_(acc.to(w.dtype))

    def restore(self) -> None:
        self.apply(lambda p: False)


def group_l2(pieces: Sequence[DeltaPiece]) -> dict[str, float]:
    """Frobenius norm of each group's total delta."""
    sq = dict.fromkeys(GROUPS, 0.0)
    for p in pieces:
        sq[p.group] += float((p.delta().double() ** 2).sum())
    return {g: math.sqrt(v) for g, v in sq.items()}


# ---------------------------------------------------------------- checkpoints


@dataclass
class Checkpoint:
    run: str
    data_arm: str | None
    module_arm: str | None
    seed: int | None
    step: int
    fractions: list[float]
    path: str
    adapter_sha256: str | None


def discover(cfg: dict[str, Any], base_dir: Path | None = None, verify: bool = True) -> list[Checkpoint]:
    """E4 checkpoints to attribute: an explicit ``checkpoints`` list, or every saved step of the runs under
    ``e4_out`` matching ``module_arms`` / ``data_arms`` / ``fractions``. Every file's sha256 is checked
    against the run's checkpoints.json."""
    if cfg["checkpoints"]:
        out = []
        for c in cfg["checkpoints"]:
            p = _path(c["path"], base_dir)
            sha = sha256_file(p / "adapter_model.safetensors") if verify else None
            out.append(Checkpoint(c.get("run", p.parent.parent.name), None, None, None, int(c.get("step", -1)),
                                  [], str(p), sha))
        return out
    if not cfg["e4_out"]:
        raise ValueError("config needs e4_out (an rc e4 train output directory) or a checkpoints list")
    runs_dir = _path(cfg["e4_out"], base_dir) / "runs"
    fractions = None if cfg["fractions"] is None else {float(f) for f in cfg["fractions"]}
    out = []
    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        m = RUN_NAME_RE.match(run_dir.name)
        if m is None or m["module_arm"] not in cfg["module_arms"]:
            continue
        if cfg["data_arms"] is not None and m["data_arm"] not in cfg["data_arms"]:
            continue
        for rec in json.loads((run_dir / "checkpoints.json").read_text(encoding="utf-8")):
            if fractions is not None and not fractions & set(rec["fractions"]):
                continue
            path = run_dir / "checkpoints" / f"step_{rec['step']:05d}"
            if verify:
                for fname, sha in rec["files"].items():
                    if sha256_file(path / fname) != sha:
                        raise ValueError(f"sha256 mismatch: {path / fname}")
            out.append(Checkpoint(run_dir.name, m["data_arm"], m["module_arm"], int(m["seed"]), int(rec["step"]),
                                  list(rec["fractions"]), str(path), rec.get("adapter_sha256")))
    if not out:
        raise ValueError(f"no checkpoints for module arms {cfg['module_arms']} under {runs_dir}")
    return out


# ---------------------------------------------------------------- attribution


def _group_select(groups: frozenset[str]) -> Callable[[DeltaPiece], bool]:
    return lambda p: p.group in groups


def stitches(cfg: dict[str, Any], ckpt: Checkpoint) -> bool:
    """Layer stitching runs at every checkpoint, or only at those saved at one of ``stitch.fractions``."""
    fractions = cfg["stitch"].get("fractions")
    return fractions is None or bool({float(f) for f in fractions} & set(ckpt.fractions))


def _stitch_select(mode: str, layer: int, group: str) -> Callable[[DeltaPiece], bool]:
    def in_group(p: DeltaPiece) -> bool:
        return group == "all" or p.group == group

    if mode == "single":
        return lambda p: in_group(p) and p.layer == layer
    if mode == "drop":
        return lambda p: in_group(p) and p.layer != layer
    if mode == "prefix":
        return lambda p: in_group(p) and p.layer is not None and p.layer <= layer
    raise ValueError(f"stitch mode must be one of {STITCH_MODES}, not {mode!r}")


def _gains(metrics: dict[str, Any], base: dict[str, Any]) -> dict[str, float]:
    return {m: metrics[m] - base[m] for m in METRICS}


def attribute_checkpoint(base, instrument: Instrument, base_metrics: dict[str, Any], ckpt: Checkpoint,
                         cfg: dict[str, Any], echo: Callable[[str], None] = print) -> dict[str, Any]:
    """Removal, rescue, Shapley over the four groups and layer stitching for one adapter checkpoint."""
    from rc.exp.e4_train import detect_arch
    from rc.run.hooks import assert_no_hooks
    from rc.run.model import wrap_adapter
    from rc.toy.attrib import summarize

    t0, seqs0 = time.perf_counter(), instrument.n_seqs
    arch = detect_arch(base.model)
    tuned = wrap_adapter(base, ckpt.path, local_files_only=bool(cfg["local_files_only"]))
    try:
        pieces = lora_pieces(tuned.model, arch.family, arch.n_heads)
        l2 = group_l2(pieces)
        zero = all(v == 0.0 for v in l2.values())
        tuned_metrics = base_metrics if zero else instrument.evaluate(tuned) if cfg["check_tuned"] else None
    finally:
        tuned.model.unload()
    assert_no_hooks(base.model)

    subsets = [frozenset(s) for r in range(len(GROUPS) + 1) for s in itertools.combinations(GROUPS, r)]
    state: dict[frozenset[str], dict[str, Any]] = {frozenset(): base_metrics}
    stitch: dict[str, Any] = {}
    switch = DeltaSwitch(base.model, pieces)
    try:
        for s in subsets[1:]:
            if zero:
                state[s] = base_metrics
                continue
            switch.apply(_group_select(s))
            state[s] = instrument.evaluate(base)
        layers = sorted({p.layer for p in pieces if p.layer is not None})
        for group in cfg["stitch"]["groups"] if stitches(cfg, ckpt) else []:
            for mode in cfg["stitch"]["modes"]:
                rows = []
                for layer in layers:
                    if zero:
                        rows.append({"layer": layer, **dict.fromkeys(METRICS, 0.0)})
                        continue
                    switch.apply(_stitch_select(mode, layer, group))
                    rows.append({"layer": layer, **_gains(instrument.evaluate(base), base_metrics)})
                stitch.setdefault(group, {})[mode] = rows
    finally:
        switch.restore()

    attribution = {}
    for m in METRICS:
        values = {s: state[s][m] - base_metrics[m] for s in subsets}
        tuned_gain = tuned_metrics[m] - base_metrics[m] if tuned_metrics else float("nan")
        attribution[m] = summarize(values, GROUPS, tuned_gain, l2)
    seconds = time.perf_counter() - t0
    echo(f"  {ckpt.run} step {ckpt.step}: " + ", ".join(
        f"{g} {attribution['tf_margin']['groups'][g]['share']:.2f}" for g in GROUPS
    ) + f" (tf_margin shares; {seconds:.1f}s)")
    return {
        "checkpoint": asdict(ckpt),
        "zero_delta": zero,
        "n_pieces": len(pieces),
        "tuned": tuned_metrics,
        "subsets": {"+".join(sorted(s)) or "none": state[s] for s in subsets},
        "attribution": attribution,
        "stitch": stitch,
        "seconds": seconds,
        "n_seqs": instrument.n_seqs - seqs0,
    }


# ---------------------------------------------------------------- cost estimate


def evals_per_checkpoint(cfg: dict[str, Any], n_layers: int) -> dict[str, int]:
    """Instrument evaluations per non-zero checkpoint, by component."""
    stitch = len(cfg["stitch"]["modes"]) * len(cfg["stitch"]["groups"]) * n_layers
    return {"tuned_check": int(bool(cfg["check_tuned"])), "group_subsets": 2 ** len(GROUPS) - 1, "stitching": stitch}


def seqs_per_triad() -> int:
    """Prompt-length sequence forwards per triad per evaluation: three donors, three patched recipients."""
    return 2 * len(DONORS)


def decode_steps_per_triad(cfg: dict[str, Any]) -> float:
    """Cached forwards of a few tokens per triad: one for teacher-forced continuations, then greedy steps."""
    return 1 + (max(0.0, float(cfg["cost"]["gen_steps"]) - 1) if cfg["free_generation"] else 0.0)


def _n_layers(cfg: dict[str, Any]) -> int | None:
    """dry_run.n_layers, else the model YAML's n_layers, else the cached Hugging Face config."""
    if cfg["dry_run"]["n_layers"]:
        return int(cfg["dry_run"]["n_layers"])
    try:
        from transformers import AutoConfig

        from rc.run.model import load_cfg

        mc = load_cfg(cfg["model"])
        if mc.n_layers:
            return int(mc.n_layers)
        return int(AutoConfig.from_pretrained(mc.hf_id, revision=mc.revision, local_files_only=True).num_hidden_layers)
    except Exception:
        return None


def _measured_prompt_tokens(cfg: dict[str, Any], base_dir: Path | None) -> float | None:
    """Mean recipient prompt length on the campaign triads, Qwen3-4B tokenizer. None if unavailable."""
    triads = cfg.get("triads")
    if not triads:
        return None
    path = _path(triads, base_dir)
    if not path.exists():
        return None
    try:
        from rc.exp.e2_interchange import program_positions, read_triads
        from rc.gen.align import load_tokenizer

        tok = load_tokenizer(local_only=True)
        units = read_triads(path)
        if not units:
            return None
        pid = str(cfg.get("prompt_id", "P1"))
        lengths = [len(program_positions(tok, t.recipient.program, prompt_id=pid)[0]) for t in units]
        return float(sum(lengths) / len(lengths))
    except Exception:
        return None


def estimate(cfg: dict[str, Any], base_dir: Path | None = None) -> dict[str, Any]:
    """Cost of a run without loading weights. Counts come from the E4 outputs and triads when present,
    else from ``dry_run``; seconds per sequence from ``cost.sec_per_seq`` (replace with S3.12 timing)."""
    cfg = resolve_config(cfg)
    dr, cost = cfg["dry_run"], cfg["cost"]
    source = {}
    try:
        ckpts = discover(cfg, base_dir, verify=False)
        n_ckpt = sum(c.step != 0 for c in ckpts)
        n_stitch = sum(c.step != 0 and stitches(cfg, c) for c in ckpts)
        source["n_checkpoints"] = f"{len(ckpts)} discovered, {len(ckpts) - n_ckpt} at step 0 (zero delta, not evaluated)"
    except (ValueError, FileNotFoundError):
        n_ckpt = dr["n_checkpoints"]
        n_stitch = n_ckpt if cfg["stitch"]["fractions"] is None else dr["n_stitch_checkpoints"]
        source["n_checkpoints"] = "dry_run.n_checkpoints"
    n_triads = dr["n_triads"]
    source["n_triads"] = "dry_run.n_triads"
    if cfg["triads"] and _path(cfg["triads"], base_dir).exists():
        kept, _ = select_triads(read_triads(_path(cfg["triads"], base_dir)), heldout_operators(cfg, base_dir),
                                cfg["target_pattern"], cfg["max_triads"])
        n_triads = len(kept)
        source["n_triads"] = "triads file (held-out, diagnostic; alignment checked at run time)"
    elif n_triads is not None and cfg["max_triads"] is not None:
        n_triads = min(int(n_triads), int(cfg["max_triads"]))
    n_layers = _n_layers(cfg)
    counts = {"n_checkpoints": n_ckpt, "n_stitch_checkpoints": n_stitch, "n_triads": n_triads, "n_layers": n_layers}
    missing = [k for k, v in counts.items() if v is None]
    if missing:
        raise ValueError(f"cannot estimate without {missing}: set dry_run.{missing[0]} or provide the inputs")
    n_ckpt, n_stitch, n_triads, n_layers = (int(v) for v in counts.values())  # type: ignore[arg-type]

    per_ckpt = evals_per_checkpoint(cfg, n_layers)
    spt, dpt = seqs_per_triad(), decode_steps_per_triad(cfg)
    rows = {"base (once)": 1, "tuned_check": per_ckpt["tuned_check"] * n_ckpt,
            "group_subsets": per_ckpt["group_subsets"] * n_ckpt, "stitching": per_ckpt["stitching"] * n_stitch}
    sps, spd = cost["sec_per_seq"], cost["sec_per_decode_step"] or 0.0
    measured_tokens = _measured_prompt_tokens(cfg, base_dir)
    if measured_tokens and sps:
        sps = float(sps) * (float(measured_tokens) / 600.0)
    table: dict[str, dict[str, Any]] = {}
    for name, evals in rows.items():
        triad_evals = evals * n_triads
        seqs = triad_evals * spt
        hours = (seqs * float(sps) + triad_evals * dpt * float(spd)) / 3600 if sps else None
        rupees = hours * float(cost["rupees_per_gpu_hour"]) * (1 + float(cost["gst"])) if hours is not None else None
        table[name] = {"evals": evals, "sequences": seqs, "gpu_hours": hours, "rupees_with_gst": rupees}
    total: dict[str, Any] = {k: sum(r[k] for r in table.values()) for k in ("evals", "sequences")}
    for k in ("gpu_hours", "rupees_with_gst"):
        total[k] = sum(r[k] for r in table.values()) if sps else None
    out = {
        **counts, "seqs_per_triad": spt,
        "decode_steps_per_triad": dpt, "evals_per_checkpoint": per_ckpt, "sec_per_seq": sps,
        "sec_per_decode_step": cost["sec_per_decode_step"], "source": source, "table": table, "total": total,
        "measured_prompt_tokens": measured_tokens,
    }
    budget = cost["budget_rupees"]
    if budget and total["rupees_with_gst"] is not None:
        out["budget_rupees"] = budget
        out["within_80pct_of_budget"] = total["rupees_with_gst"] <= 0.8 * float(budget)
    return out


def format_estimate(est: dict[str, Any]) -> str:
    lines = [
        f"checkpoints {est['n_checkpoints']} ({est['source']['n_checkpoints']}), stitched at "
        f"{est['n_stitch_checkpoints']}; triads {est['n_triads']} ({est['source']['n_triads']}); layers {est['n_layers']}",
        f"per checkpoint: {est['evals_per_checkpoint']}; per triad per evaluation {est['seqs_per_triad']} prompt "
        f"forwards and {est['decode_steps_per_triad']:g} cached decode steps; sec_per_seq {est['sec_per_seq']}, "
        f"sec_per_decode_step {est['sec_per_decode_step']}",
        f"{'component':<16}{'evals':>8}{'sequences':>14}{'GPU hours':>11}{'Rs with GST':>13}",
    ]
    for name, r in [*est["table"].items(), ("total", est["total"])]:
        h = f"{r['gpu_hours']:.2f}" if r["gpu_hours"] is not None else "-"
        rs = f"{r['rupees_with_gst']:,.0f}" if r["rupees_with_gst"] is not None else "-"
        lines.append(f"{name:<16}{r['evals']:>8}{r['sequences']:>14,.0f}{h:>11}{rs:>13}")
    if "within_80pct_of_budget" in est:
        lines.append(f"budget Rs {est['budget_rupees']:,}: {'within' if est['within_80pct_of_budget'] else 'ABOVE'} "
                     "the 80% spend rule")
    return "\n".join(lines)


# ---------------------------------------------------------------- campaign


def run_campaign(cfg: dict[str, Any], out: Path, base_dir: Path | None = None,
                 echo: Callable[[str], None] = print, base=None) -> dict[str, Any]:
    """Attribute every selected checkpoint; write one JSON per checkpoint and summary.json.

    ``base`` is an already loaded plain base model (``rc.run.model.Loaded``); its weights are restored
    after every checkpoint."""
    from rc.run.model import load

    cfg = resolve_config(cfg)
    site = Site.from_cfg(cfg["site"])
    ckpts = discover(cfg, base_dir)
    if not cfg["triads"]:
        raise ValueError("config needs triads (held-out-operator triad records)")
    records, waterfall = select_triads(read_triads(_path(cfg["triads"], base_dir)), heldout_operators(cfg, base_dir),
                                       cfg["target_pattern"], cfg["max_triads"])
    base = base or load(cfg["model"], local_files_only=bool(cfg["local_files_only"]))
    if not 0 <= site.layer < base.n_layers:
        raise ValueError(f"site layer {site.layer} outside 0..{base.n_layers - 1}")
    triads = prepare(base.tok, records, site, waterfall, prompt_id=str(cfg.get("prompt_id", "P1")))
    echo(f"triads: {dict(waterfall)}")
    instrument = Instrument(triads, site, cfg["target_pattern"], bool(cfg["free_generation"]),
                            int(cfg["max_new_tokens"] or base.cfg.max_new_tokens))
    t0 = time.perf_counter()
    base_metrics = instrument.evaluate(base)
    echo("base: " + ", ".join(f"{m} {base_metrics[m]:.4f}" for m in METRICS))

    rows = []
    skipped = 0
    for ckpt in ckpts:
        path = out / "checkpoints" / ckpt.run / f"step_{ckpt.step:05d}.json"
        if path.is_file():
            echo(f"skip existing {path.relative_to(out)} (append-only resume)")
            rec = json.loads(path.read_text(encoding="utf-8"))
            skipped += 1
        else:
            rec = attribute_checkpoint(base, instrument, base_metrics, ckpt, cfg, echo)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as f:
                json.dump(rec, f, indent=2, sort_keys=True)
                f.write("\n")
        rows.append({
            **{k: rec["checkpoint"][k] for k in ("run", "data_arm", "module_arm", "seed", "step", "fractions")},
            "zero_delta": rec["zero_delta"],
            **{f"{m}_total_gain": rec["attribution"][m]["total_gain"] for m in METRICS},
            **{f"{m}_residual_gain": rec["attribution"][m]["residual_gain"] for m in METRICS},
            **{f"{m}_share_{g}": rec["attribution"][m]["groups"][g]["share"] for m in METRICS for g in GROUPS},
            "result": str(path.relative_to(out)),
        })
    seconds = time.perf_counter() - t0
    summary = {
        "site": asdict(site),
        "target_pattern": cfg["target_pattern"],
        "waterfall": dict(waterfall),
        "base": base_metrics,
        "checkpoints": rows,
        "skipped_complete": skipped,
        "seconds": seconds,
        "n_seqs": instrument.n_seqs,
        "sec_per_seq_measured": seconds / instrument.n_seqs if instrument.n_seqs else None,
        "device": base.cfg.device,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    echo(f"{len(rows)} checkpoints ({skipped} resumed), {instrument.n_seqs:,} sequence forwards in {seconds:.1f}s "
         f"({summary['sec_per_seq_measured']:.4f} s per sequence on {base.cfg.device})"
         if instrument.n_seqs else
         f"{len(rows)} checkpoints ({skipped} resumed), 0 sequence forwards in {seconds:.1f}s")
    return summary


# ---------------------------------------------------------------- CLI

app = typer.Typer(no_args_is_help=True, help="E5A attribution of the E4 gain to LoRA weight groups.")
ConfigOpt = Annotated[Path, typer.Option("--config", exists=True, dir_okay=False, help="E5 campaign YAML.")]
OutOpt = Annotated[Path, typer.Option("--out", file_okay=False, help="Output directory (manifest.json goes here).")]


@app.command("attrib")
def attrib_cmd(
    config: ConfigOpt,
    out: OutOpt,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print the cost estimate; load no weights.")] = False,
) -> None:
    """Removal and rescue by group, Shapley shares and layer stitching for every E4 checkpoint."""
    cfg = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    if dry_run:
        # Dry-run must not require a clean tree or load weights (preflight cost table).
        est = estimate(cfg, base_dir=config.parent)
        typer.echo(format_estimate(est))
        dry_cfg = {**cfg, "device": "cpu"}  # force CPU so dirty-tree GPU guard does not fire
        manifest = write_manifest(out, dry_cfg)
        (out / "estimate.json").write_text(json.dumps(est, indent=2) + "\n", encoding="utf-8")
        finish_manifest(manifest)
        return
    manifest = write_manifest(out, cfg)
    summary = run_campaign(cfg, out, base_dir=config.parent, echo=typer.echo)
    gpu = summary["seconds"] if summary["device"] != "cpu" else 0.0
    finish_manifest(manifest, gpu_seconds=gpu, rupees_per_gpu_hour=resolve_config(cfg)["cost"]["rupees_per_gpu_hour"])
