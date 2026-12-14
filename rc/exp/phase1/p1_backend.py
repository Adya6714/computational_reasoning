"""Real Olmo inference adapter for the P1 Panel A pilot.

Reuses historical Phase 0 / exec_status paths:
- ``rc.run.model.load`` with pinned revisions from ``configs/models/``
- P1b prompt rendering (``rc.run.prompts``) with campaign ``prompt_template``
- Greedy generation (``rc.run.generate``, ``max_new_tokens=8``)
- Teacher-forced assigned-vs-baseline margins via ``exec_status.graded_continuations``
  (same definition as L1 ``donor_clean``)

Loads at most one 7B checkpoint at a time. Must not import torch at module top level.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROMPT_ID = "P1b"
MAX_NEW_TOKENS = 8


class BackendError(RuntimeError):
    """Raised for inference / margin integrity failures (mapped to PilotGuardError by the runner)."""


@dataclass
class GenerationResult:
    item_id: str
    pair_id: str
    pair_role: str
    family_id: str
    checkpoint: str
    gen_value: int | None
    n_tokens: int
    seconds: float
    raw_text: str = ""
    n_prompt_tokens: int = 0

# Historical exec_status campaign settings (configs/campaigns/exec_status_olmo3-7b-think*.yaml)
CHECKPOINT_SPEC: dict[str, dict[str, Any]] = {
    "SFT": {
        "model": "olmo3-7b-think-sft",
        "prompt_template": "dpo",
        "revision": "6ff857587e040d6d523a3d5f3a56e918f5401d66",
    },
    "DPO": {
        "model": "olmo3-7b-think-dpo",
        "prompt_template": None,  # native DPO template
        "revision": "7b18bf927b430ff06376fdfa5610eb3b1b6a5c38",
    },
    "final": {
        "model": "olmo3-7b-think",
        "prompt_template": "native",
        "revision": "d97e442d7cc678210054dbcc9b440894d62c89a4",
    },
}

MODEL_YAML_BY_CHECKPOINT = {k: v["model"] for k, v in CHECKPOINT_SPEC.items()}

LoaderFn = Callable[..., Any]


def program_text_from_rec(rec: Mapping[str, Any]) -> str:
    prog = rec["item"]["program"]
    if isinstance(prog, Mapping):
        return str(prog["text"])
    return str(prog)


def assigned_baseline(rec: Mapping[str, Any]) -> tuple[int, int]:
    v3 = rec.get("v3") or {}
    rivals = rec.get("rivals") or {}
    if "v" in v3 and "baseline" in v3:
        assigned, baseline = int(v3["v"]), int(v3["baseline"])
    elif "assigned" in rivals and "baseline" in rivals:
        assigned, baseline = int(rivals["assigned"]), int(rivals["baseline"])
    else:
        raise BackendError(f"{rec['item']['item_id']}: missing assigned/baseline")
    if assigned == baseline:
        raise BackendError(f"{rec['item']['item_id']}: assigned == baseline")
    return assigned, baseline


def resolve_chat_template(
    prompt_template: str | None,
    *,
    overrides: Mapping[str, str] | None = None,
) -> str | None:
    """Match ``e0_competence.prompt_for`` / campaign ``prompt_template`` semantics."""
    from rc.run import prompts

    if prompt_template in (None, "", "native", "sft"):
        return None
    if overrides and prompt_template in overrides:
        return overrides[prompt_template]
    return prompts.chat_template_for(prompt_template)


def render_ids(
    tok,
    program: str,
    *,
    prompt_template: str | None,
    chat_template_overrides: Mapping[str, str] | None = None,
) -> tuple[str, list[int]]:
    from rc.run import prompts

    chat = resolve_chat_template(prompt_template, overrides=chat_template_overrides)
    text = prompts.render(tok, program, prompt_id=PROMPT_ID, chat_template=chat)
    return text, prompts.encode(tok, text)


def default_loader(model_name: str, *, device: str, local_files_only: bool) -> Any:
    from rc.exp.phase1.snapshot_resolve import resolve_model_yaml_snapshot
    from rc.run.model import load, load_cfg

    resolve_model_yaml_snapshot(model_name, allow_download=not local_files_only)
    cfg = load_cfg(model_name, device=device)
    return load(cfg, local_files_only=local_files_only)


def _release(loaded: Any | None) -> None:
    from rc.exp.phase1.l1_pipeline import finalize_gpu_release

    del loaded
    finalize_gpu_release()


def _peak_mem_gb() -> float | None:
    from rc.exp.phase1.l1_pipeline import gpu_memory_snapshot

    snap = gpu_memory_snapshot()
    if not snap.get("cuda"):
        return None
    reserved = float(snap.get("reserved_bytes") or 0.0)
    allocated = float(snap.get("allocated_bytes") or 0.0)
    return max(reserved, allocated) / (1024**3)


@dataclass
class MarginRow:
    pair_id: str
    item_id: str
    pair_role: str
    margin: float
    logp_assigned: float
    logp_baseline: float
    model: str
    revision: str
    n_prompt_tokens: int
    seconds: float


@dataclass
class CheckpointTiming:
    checkpoint: str
    model: str
    load_seconds: float
    generate_seconds: float
    margin_seconds: float
    release_seconds: float
    n_items: int
    sum_input_tokens: int
    sum_output_tokens: int
    peak_mem_gb: float | None
    invalid_count: int


@dataclass
class RealOlmoBackend:
    """Production backend: one checkpoint resident at a time; optional injected loader for CPU tests."""

    device: str = "cuda"
    local_files_only: bool = True
    loader: LoaderFn | None = None
    chat_template_overrides: dict[str, str] | None = None
    wall_deadline: float | None = None  # perf_counter absolute
    extract_margins_on_dpo: bool = True
    production: bool = True
    last_margins: list[MarginRow] = field(default_factory=list)
    last_timing: CheckpointTiming | None = None
    last_peak_mem_gb: float | None = None
    timings: list[CheckpointTiming] = field(default_factory=list)

    def _check_deadline(self) -> None:
        if self.wall_deadline is not None and time.perf_counter() > self.wall_deadline:
            raise BackendError("wall-time safety limit reached; reserved time for result collection")

    def _load(self, model_name: str) -> Any:
        load_fn = self.loader or default_loader
        return load_fn(model_name, device=self.device, local_files_only=self.local_files_only)

    def __call__(self, checkpoint: str, items: Sequence[Mapping[str, Any]]) -> list[GenerationResult]:
        if checkpoint not in CHECKPOINT_SPEC:
            raise BackendError(f"unknown checkpoint {checkpoint!r}")
        spec = CHECKPOINT_SPEC[checkpoint]
        model_name = str(spec["model"])
        prompt_template = spec["prompt_template"]
        expected_rev = str(spec["revision"])

        self._check_deadline()
        t_load0 = time.perf_counter()
        loaded = self._load(model_name)
        load_seconds = time.perf_counter() - t_load0

        # Verify pinned revision when loading from registry (injected fixtures may use dummy sha).
        got_rev = str(getattr(loaded.cfg, "revision", "") or "")
        if self.loader is None and got_rev != expected_rev:
            _release(loaded)
            raise BackendError(f"{model_name}: revision {got_rev!r} != pinned {expected_rev!r}")

        from rc.run import generate
        from rc.run.score import score as tf_score

        gens: list[GenerationResult] = []
        margins: list[MarginRow] = []
        sum_in = 0
        sum_out = 0
        invalid = 0
        gen_seconds = 0.0
        margin_seconds = 0.0
        peak = _peak_mem_gb()

        try:
            for rec in items:
                self._check_deadline()
                item_id = rec["item"]["item_id"]
                program = program_text_from_rec(rec)
                assigned, baseline = assigned_baseline(rec)
                text, ids = render_ids(
                    loaded.tok,
                    program,
                    prompt_template=prompt_template,
                    chat_template_overrides=self.chat_template_overrides,
                )
                del text
                rivals = {"assigned": assigned, "baseline": baseline}
                t0 = time.perf_counter()
                gen = generate.generate(loaded, ids, rivals, max_new_tokens=MAX_NEW_TOKENS)
                dt = time.perf_counter() - t0
                gen_seconds += dt
                sum_in += len(ids)
                sum_out += len(gen.token_ids)
                if gen.value is None:
                    invalid += 1
                gens.append(
                    GenerationResult(
                        item_id=item_id,
                        pair_id=str(rec["pair_id"]),
                        pair_role=str(rec["pair_role"]),
                        family_id=str(rec["item"]["family_id"]),
                        checkpoint=checkpoint,
                        gen_value=gen.value,
                        n_tokens=len(gen.token_ids),
                        seconds=dt,
                        raw_text=gen.text,
                        n_prompt_tokens=len(ids),
                    )
                )
                # Teacher-forced margins: DPO only. Same definition as L1 donor_clean /
                # exec_status.graded_continuations → log_odds_v_vs_baseline = logP(assigned)−logP(baseline).
                if checkpoint == "DPO" and self.extract_margins_on_dpo:
                    t1 = time.perf_counter()
                    raw_logp = tf_score(loaded, list(ids), {"assigned": assigned, "baseline": baseline})
                    lp_a = float(raw_logp["assigned"])
                    lp_b = float(raw_logp["baseline"])
                    margin = lp_a - lp_b
                    if not math.isfinite(margin) or not math.isfinite(lp_a) or not math.isfinite(lp_b):
                        raise BackendError(f"non-finite DPO margin for {item_id}")
                    dt_m = time.perf_counter() - t1
                    margin_seconds += dt_m
                    margins.append(
                        MarginRow(
                            pair_id=str(rec["pair_id"]),
                            item_id=item_id,
                            pair_role=str(rec["pair_role"]),
                            margin=margin,
                            logp_assigned=lp_a,
                            logp_baseline=lp_b,
                            model=model_name,
                            revision=got_rev or expected_rev,
                            n_prompt_tokens=len(ids),
                            seconds=dt_m,
                        )
                    )
                mem = _peak_mem_gb()
                if mem is not None:
                    peak = mem if peak is None else max(peak, mem)
        finally:
            t_rel0 = time.perf_counter()
            _release(loaded)
            loaded = None
            release_seconds = time.perf_counter() - t_rel0

        if checkpoint == "DPO" and self.extract_margins_on_dpo:
            self.last_margins = margins
        timing = CheckpointTiming(
            checkpoint=checkpoint,
            model=model_name,
            load_seconds=load_seconds,
            generate_seconds=gen_seconds,
            margin_seconds=margin_seconds,
            release_seconds=release_seconds,
            n_items=len(gens),
            sum_input_tokens=sum_in,
            sum_output_tokens=sum_out,
            peak_mem_gb=peak,
            invalid_count=invalid,
        )
        self.last_timing = timing
        self.last_peak_mem_gb = peak
        self.timings.append(timing)
        return gens


def write_margins_csv(path: Path, rows: Sequence[MarginRow], *, dead_only: bool = True) -> Path:
    """Write ``dpo_margins.csv`` with pair_id,margin (DEAD rows) plus audit columns in a sidecar."""
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    selected = [r for r in rows if (r.pair_role == "dead" if dead_only else True)]
    # One margin per pair_id (DEAD); reject duplicates
    by_pair: dict[str, MarginRow] = {}
    for r in selected:
        if r.pair_id in by_pair:
            raise BackendError(f"duplicate margin for pair_id={r.pair_id}")
        by_pair[r.pair_id] = r
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", "margin"])
        w.writeheader()
        for pid in sorted(by_pair):
            w.writerow({"pair_id": pid, "margin": f"{by_pair[pid].margin:.12g}"})
    tmp.replace(path)
    audit = path.with_name("dpo_margins_audit.csv")
    with audit.open("w", encoding="utf-8", newline="") as f:
        fields = [
            "pair_id",
            "item_id",
            "pair_role",
            "margin",
            "logp_assigned",
            "logp_baseline",
            "model",
            "revision",
            "n_prompt_tokens",
            "seconds",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for pid in sorted(by_pair):
            r = by_pair[pid]
            w.writerow({k: getattr(r, k) for k in fields})
    return path


def load_margins_csv(path: Path) -> dict[str, float]:
    import csv

    path = Path(path)
    out: dict[str, float] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = str(row["pair_id"])
            if pid in out:
                raise BackendError(f"duplicate pair_id in margins: {pid}")
            margin = float(row["margin"])
            if not math.isfinite(margin):
                raise BackendError(f"non-finite margin for {pid}")
            out[pid] = margin
    return out


def assert_not_mock_backend(backend: Any) -> None:
    """Production path refuses mock / synthetic backends."""
    name = getattr(backend, "__name__", None) or type(backend).__name__
    if name in {"mock_backend", "MockBackend"} or getattr(backend, "is_mock", False):
        raise BackendError("production mode rejects mock backends")
    if getattr(backend, "synthetic", False):
        raise BackendError("production mode rejects synthetic backends")
