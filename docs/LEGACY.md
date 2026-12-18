# Legacy material (retired 7 December 2026)

On 7 December 2026 the SWE-Bench Pro design (decision cards built from real GitHub issues, the RQ1 to RQ4 documentation set, and its data, grading and campaign code) and the Pythia CPU pilots that exercised it were retired in favour of the StaleState-Py design (v1.1). Nothing in the retired material is a finding. The pilots tested whether the pipeline ran; they were never powered or preregistered as experiments.

## How to recover a file

Everything removed is preserved under the git tag `legacy-pre-v1.1` (commit `828e9bf`). To restore any path into your working tree:

```
git checkout legacy-pre-v1.1 -- <path>
```

For example `git checkout legacy-pre-v1.1 -- reports/` restores every pilot report. To browse without restoring, use `git show legacy-pre-v1.1:<path>`.

## Removed paths

Reasons: "superseded design" means the file belongs to the SWE-Bench Pro design that v1.1 replaces; "pilot output" means it was produced by or records a Pythia pilot run; "one-off script" means a single-use runner or checker for a pilot.

| Path | Why removed |
|---|---|
| docs/00_Research_Master.md | superseded design (SWE-Bench Pro research master) |
| docs/01_Benchmark_and_Data.md | superseded design (SWE-Bench Pro subset, cards, splits) |
| docs/02_Models_and_Compute.md | superseded design (model roles and compute plan) |
| docs/03_Experiments.md | superseded design (experiment protocols E1 to E6) |
| docs/04_Implementation_Plan.md | superseded design (old package layout and build order) |
| docs/05_Smoke_and_Pilot_Runs.md | superseded design (old smoke and pilot checklist) |
| docs/06_Training_RL_and_Repair.md | superseded design (Paper 2 training arms) |
| docs/07_Analysis_and_Statistics.md | superseded design (old estimands and analysis plan) |
| docs/08_Timeline_Budget_Risks_Decisions.md | superseded design (old timeline, budget and risks) |
| docs/09_Prior_Work_and_Novelty.md | superseded design (prior work for the old framing) |
| docs/10_Legacy_Disposition.md | superseded design (disposition of the RQ1 to RQ4 experiments) |
| swarm/ | pilot output (agent swarm plans, logs, toy preregistrations, questions) |
| reports/ | pilot output (committed reports of every Pythia pilot run) |
| pilot/ | pilot output (pre-RC legacy pilot script and its results) |
| excerpts/ | superseded design (S0 code excerpt fixtures) |
| observations/ | pilot output (deviation log for the pilots) |
| scripts/ | one-off script (pilot runners, determinism checks, recompute and aggregation scripts) |
| manifests/ | superseded design (SWE-Bench Pro question ledger, provenance, screening tables, run ledger) |
| runs/INDEX.csv | pilot output (index of pilot runs) |
| configs/screen.yaml | superseded design (SWE-Bench Pro screening config) |
| configs/campaigns/ | pilot output (toy CPU and Qwen3-4B feasibility campaign configs); folder re-created empty for v1.1 |
| configs/runs/ | superseded design (empty run-config placeholder) |
| configs/models/pythia-160m-deduped.yaml | pilot output (pilot-only model config) |
| configs/models/pythia-410m-deduped.yaml | pilot output (pilot-only model config) |
| configs/models/pythia-1b-deduped.yaml | pilot output (pilot-only model config) |
| rc/data/ | superseded design (SWE-Bench Pro fetch, screening, cards, skins, splits, planted fixtures) |
| rc/env/ | superseded design (Docker and excerpt execution environments) |
| rc/grading/ | superseded design (rubric, labels and evaluator for decision cards) |
| rc/infer/ | superseded design (inference backends) |
| rc/interp/ | superseded design (known-route checks, patching and readout runners for the pilots) |
| rc/tasks/ | pilot output (campaign task runners for E1, E2A, E3A, E4, E5B, V0, smoke) |
| rc/train/ | superseded design (pilot SFT corpus and trainers) |
| rc/campaign.py | superseded design (resumable toy campaign driver) |
| rc/schema.py | superseded design (decision-card schema) |
| rc/model/replay.py | superseded design (unimplemented replay stub) |
| rc/score/actions.py | superseded design (action-string scoring for decision cards) |
| rc/score/items.py | superseded design (item scorer for decision cards) |
| rc/store/runs.py | superseded design (old run directory and runs/INDEX.csv layout) |
| rc/store/shards.py | superseded design (unimplemented activation shard stub) |
| rc/analysis/metrics.py | superseded design (unimplemented metrics stub) |
| rc/analysis/figures.py | superseded design (unimplemented figures stub) |
| requirements-cpu.txt | superseded design (pip requirements, replaced by uv and uv.lock) |
| tests/guard_imports.py | superseded design (label-leakage import guard helper for rc/grading) |
| tests/test_competence.py | pilot output (tests for pilot competence tasks) |
| tests/test_forecast_harness.py | pilot output (tests for the pilot forecast harness) |
| tests/test_no_label_import.py | superseded design (label-leakage guard for rc/grading) |
| tests/test_no_overwrite.py | superseded design (tests for the old run store) |
| tests/test_planted.py | pilot output (tests for the planted-wrong-value fixture) |
| tests/test_skeleton.py | superseded design (skeleton test for the old package; replaced by a new v1.1 test) |
| tests/test_skins.py | superseded design (tests for issue skins) |
| tests/test_swebp_step1.py | superseded design (tests for SWE-Bench Pro fetch and inventory) |
| tests/test_v0_known_routes.py | pilot output (tests for the V0 known-routes pilot) |
| tests/test_workers.py | pilot output (tests for pilot worker processes) |
| tests/heavy/test_resume.py | pilot output (resume tests for the pilot SFT trainer) |
| tests/heavy/test_verification.py | pilot output (independent re-implementation checks for pilot results) |
| tests/heavy/independent/ | pilot output (second implementation used by tests/heavy/test_verification.py) |

Files that were kept and moved are listed in the v1.1 pull request: `rc/model/hooks.py` is now `rc/run/hooks.py`, `rc/model/load.py` is now `rc/run/model.py`, `rc/score/logprob.py` is now `rc/run/score.py`, `rc/score/parse.py` is now `rc/run/parse.py`, `rc/store/run.py` became `rc/common/manifest.py`, and `rc/config.py` is now `rc/common/config.py`.

## Pythia pilot record (pilot, not a finding)

The tables below are copied exactly from the committed pilot reports. They describe toy runs on Pythia models and synthetic fixtures. They are a record of what the pipeline produced, not evidence for or against any hypothesis.

### Run `20261204-0935-planted_wrong_value-41227c72`

Source: `reports/20261204-0935-planted_wrong_value-41227c72/report.md`

**TOY, PYTHIA FREE GENERATIONS, SYNTHETIC FIXTURE | NOT A FINDING**

Fixture: copy the planted total, recompute from original operands, or use new relevant evidence give 3 distinct executor-verified answers. IRR = matched irrelevant evidence (recovery undefined; recompute is the oracle answer). Greedy free generation, first integer on first line.

Items: 100 REL + 100 IRR per model (matched inputs), seed 7. `scorable` = a parsable integer; `other` = integer matching none of the three. Output agreement is behavioural evidence only.

| model | cond | attempted | scorable | copy | recompute | recovery | other | unscorable |
|---|---|---|---|---|---|---|---|---|
| pythia-70m-base | REL | 100 | 100 | 0 | 0 | 0 | 100 | 0 |
| pythia-70m-base | IRR | 100 | 100 | 0 | 0 | 0 | 100 | 0 |
| pythia-70m-randominit | REL | 100 | 18 | 0 | 0 | 0 | 18 | 82 |
| pythia-70m-randominit | IRR | 100 | 39 | 0 | 0 | 0 | 39 | 61 |
| pythia-70m-E4-s1-BIND-final | REL | 100 | 100 | 0 | 0 | 0 | 100 | 0 |
| pythia-70m-E4-s1-BIND-final | IRR | 100 | 100 | 0 | 0 | 0 | 100 | 0 |
| pythia-70m-E4-s1-SHUF-final | REL | 100 | 0 | 0 | 0 | 0 | 0 | 100 |
| pythia-70m-E4-s1-SHUF-final | IRR | 100 | 0 | 0 | 0 | 0 | 0 | 100 |
| pythia-160m-base | REL | 100 | 100 | 0 | 0 | 0 | 100 | 0 |
| pythia-160m-base | IRR | 100 | 100 | 0 | 0 | 0 | 100 | 0 |
| pythia-410m-base | REL | 100 | 100 | 0 | 0 | 0 | 100 | 0 |
| pythia-410m-base | IRR | 100 | 100 | 0 | 0 | 0 | 100 | 0 |

### Run `20261204-0431-e2a_patching-f2c61d45`

Source: `reports/20261204-0431-e2a_patching-f2c61d45/report.md`

**TOY, PYTHIA, SYNTHETIC | NOT A FINDING**

Toy E2A, model `pythia-160m-base`: recipient IRR <- donor REL residual; m = lp(follow)-lp(check) over complete action strings. Site frozen on set A: **last @ layer 10** (max selectivity vs best control = 0.058).

Behavioural competence (held-out discovery): acc 0.28, stable-competent groups 0.19; baseline m(IRR) mean in set A -2.33. If competence is at chance, only mechanics are interpretable.

| set | n pairs | targeted | reverse | self | unrelated | random mean (20 draws) | selectivity vs best control (mean, per-skin) | reverse flips | other-site targeted | other-layer targeted |
|---|---|---|---|---|---|---|---|---|---|---|
| B | 24 | -0.002 | 0.006 | 0.000 | -0.052 | 0.004 | -0.058, {"alert": 0.02, "cache": 0.04, "feed": -0.14, "thumb": -0.16} | 0.54 | 0.000 | 0.000 |
| confirm | 24 | 0.109 | -0.101 | 0.000 | 0.075 | 0.007 | -0.023, {"deploy": -0.18, "export": -0.05, "sched": -0.01, "tenant": 0.15} | 0.71 | -0.000 | 0.000 |

Fewer than 5 skin clusters per set: every cluster is shown, no interval claim. Free-generation agreement not computed (Pythia continuations rarely reproduce one of the three action strings; see reports/ANSWER_SAMPLES.md). Cross-issue donor with different downstream action: not testable under R1 alone (PROPOSALS P1).
