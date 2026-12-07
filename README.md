# Computational Reasoning (RC): StaleState-Py

When a Python program holds both a variable's current value and a stale one, how does a language model represent the two, and which one drives its answer?

**Status:** v1.1 design. Step 1 (environment and repository layout) in progress. No results.

## Links

- Design: https://claude.ai/artifact/N9GrNjjgagRkKByhx3e63U
- Runbook: https://claude.ai/artifact/PvDVEJkALC8N3ePSztiLEp
- Build guide: https://claude.ai/artifact/YKBB5nYJLYYFotUoP8MwU8
- Retired material and how to recover it: [docs/LEGACY.md](docs/LEGACY.md)

## Quick start

Install [uv](https://docs.astral.sh/uv/), run `uv sync --dev` once, then:

```
make lint
make test
make test-heavy
```

`make test-gpu` runs the GPU-only tests and is for GPU machines.

## Governance

- The PI approves every merge to `main`, every freeze (preregistration, splits, sealed test sets) and every rupee of compute spend.
- LLMs never produce labels or grades. Ground truth comes from executing generated programs.
