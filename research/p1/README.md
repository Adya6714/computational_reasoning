# P1 · Independent checkpoint-history replication (CPU)

Implementation and CPU analyses for the Phase-1 follow-up in `prereg/p1_replication.md`.

```sh
# Tasks 1–4
uv run python research/p1/scripts/run_cpu_analyses.py

# Task 5 datasets
uv run python research/p1/scripts/build_datasets.py --capacity-only
uv run python research/p1/scripts/build_datasets.py

# Confirmatory analysis on Panel A production archive (CPU-only)
uv run python research/p1/scripts/run_confirmatory_analysis.py
```

Outputs land in `research/p1/outputs/`. Scientific summary: `HANDOFF.md`.
Confirmatory deliverables: `research/p1/outputs/confirmatory_analysis/`.

Do not run GPU experiments from this folder.
