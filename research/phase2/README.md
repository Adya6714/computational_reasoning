# Phase 2 · Computational Reasoning

Status: **PROPOSED** implementations and specs. No freezes. No GPU starts from this tree.

```sh
uv run rc phase2 pins
uv run rc phase2 estimate all
uv run rc phase2 trajectories
uv run rc phase2 s1-dry-run
uv run rc phase2 s2-dry-run
uv run rc phase2 s3-dry-run
uv run rc phase2 val-c-plan
uv run pytest -q tests/test_phase2_*.py
```

See `MASTER_PLAN.md`, `S{1,2,3}_SPEC.md`, `S{4,5,6}_DESIGN.md`, and `HANDOFF.md`.
