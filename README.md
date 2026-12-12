# Computational Reasoning (RC): StaleState-Py

When a Python program holds both a variable's current value and a stale one, how does a language model represent the two, and which one drives its answer?

**Status:** v1.1 design + [addendum](docs/design_v1.1_addendum.md). Engineering on `rc-v1.1`. No competent-model GPU result yet.

## Links

- Design (PI-owned): [docs/design_v1.1.md](docs/design_v1.1.md)
- Design addendum (supersedes where they differ): [docs/design_v1.1_addendum.md](docs/design_v1.1_addendum.md)
- Experiments index: [docs/experiments.md](docs/experiments.md)
- Runbook (PI-owned): [docs/runbook_v1.1.md](docs/runbook_v1.1.md)
- Runbook status: [docs/runbook_status.md](docs/runbook_status.md)
- Colab rehearsal: [docs/colab_rehearsal.md](docs/colab_rehearsal.md)
- Retired material: [docs/LEGACY.md](docs/LEGACY.md)

## Quick start

Install [uv](https://docs.astral.sh/uv/), run `uv sync --dev` once, then:

```
make lint
make test
make test-heavy
make rehearse          # Qwen3-0.6B dress rehearsal (local / Colab)
```

`make test-gpu` and `scripts/gpu_e0_session.sh` are for GPU machines (rehearsal is stage 0 of the GPU E0 session).

## Pipeline (order)

1. `rc gen items` — triad store (train/dev; test sealed) with oracle rivals and token alignment.
2. `rc gen e0-items` — 1,200 balanced single items (optional `--pairs` for attribution twins).
3. `rc gen export-frontier` — stage-0 frontier prompts + separate answer key (no API).
4. `make rehearse` — Qwen3-0.6B E0→E5(+repr dry) dress rehearsal; stop on first failure.
5. `rc gate freeze` / ledger — PI freeze before spend (`requires_freeze` / G0).
6. `scripts/gpu_e0_session.sh` — stage 0 rehearse, then Qwen3-4B E0 smoke + full round 1.
7. `rc gate check G0` / `rc analyse report` — competence gate packet.
8. `rc e1 probes` then `rc e2 units|sweep|localize|write-sites|test` — probes and interchange (G1).
9. `rc gen e4-items` then `rc e4 train` — 33-run cue-LoRA grid (after PI spend sign-off).
10. `rc e5 attrib` / `rc analyse arms` — in-model attribution + method-1 arm shares.
11. Lanes A–D + repr — `rc analyse post-training`, RvC (`rc.analysis.rvc`), Tier 2 gen, `rc analyse developmental`, `rc repr …`.
12. `rc analyse waterfall` / `rc analyse report` — tables and gate packets.

## Governance

- The PI approves every merge to `main`, every freeze (preregistration, splits, sealed test sets) and every rupee of compute spend.
- LLMs never produce labels or grades. Ground truth comes from executing generated programs.
