# PLAN (Wave 0) — lead
Start: 2026-12-04T01:03:41Z. Budget 24h (stop 2026-12-05T01:03Z). STOP file: `swarm/STOP`.

## True repo state (verified)
- Branch base: the base branch @ c6b821e (== origin/main). Work branch: `swarm/integration` (local only, never pushed).
- 9 guard/skeleton tests pass. Legacy pilot imported to `pilot/legacy/` (unchanged).
- `docs/Implementation_Checklist.md` DOES NOT EXIST in repo (only in git history as `checklist.md` / `RC_Research_Programme_Master_Checklist_and_Handoff.md`, deleted in d1e58e4). Execution order taken from docs/04 §3, docs/05, docs/03 and the prompt. Logged in DOC_FIXES_PROPOSED.md.
- Env: 4 CPU, 15 GB RAM, no GPU, torch 2.6.0 CPU wheel, transformers 4.57.6. No Docker.
- Network: HF reachable only after adding hosts to the session environment (done; user-visible change to a personal env).

## Roles
Single agent plays lead/data/pipeline/interp/analysis/verifier/redteam sequentially (no sub-agents spawned; not authorised by session rules). Consequence: verifier is NOT independent of author. Mitigation: second metric implementations in separate module written without reusing helpers, mutation/null tests, clean-clone rerun in fresh venv. Disclosed in every report.

## Dependency graph
data(skins, evaluator) -> render/score -> model(load, hooks) -> V0 -> {answer samples, E1, E2A} ; skins -> train corpus -> E4 -> competence gate -> E5A/E5B/E1/E2A on trained; trained -> E3A/E6 toy; analysis(stats) used by all.

## Runtime (measured) Pythia-70m: 0.22 s / 200-token fwd (4 threads). 160m ~2.5x, 410m ~6x, 1b ~15x (estimates).

## PENDING-PI (initial)
Labels/diagnoses for real issues, 1.4-1.10 judgments, SUPPORT condition, D1-D15, thresholds, GPU runs, push/merge.
