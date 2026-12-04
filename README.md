# Computational Reasoning (RC)

![CI](https://github.com/Adya6714/computational_reasoning/actions/workflows/ci.yml/badge.svg)

How language models represent competing computational states, which state drives a dependent action, why natural errors persist, and whether the mechanism can be improved.

- **PI:** Adya Srivastava (AI Resident, Lossfunk)
- **Status (3 Dec 2026):** design submitted for PI sign-off. No paid compute spent. No experiment run on the new design. Nothing below is a finding.
- **Source baseline:** commit `0062481` (legacy RQ1 to RQ4 designs and PI decision logs). Legacy files are retired by this documentation set and remain recoverable from that commit.
- **Site:** https://adya6714.github.io/computational_reasoning/ (historical until the site refresh lands)

---

## Start here

Use the [Research Master](docs/00_Research_Master.md) for research decisions, the [experiment protocols](docs/03_Experiments.md) for test contracts, and the [run checklist](docs/05_Smoke_and_Pilot_Runs.md) for execution. Share the same Git revision with Cursor and review chats. Start with Pythia CPU V0/S0.

## Read in this order

| # | File | What it answers |
|---|---|---|
| 0 | [docs/00_Research_Master.md](docs/00_Research_Master.md) | What we study, the four fixed RQs, the two papers, what counts as a discovery |
| 1 | [docs/01_Benchmark_and_Data.md](docs/01_Benchmark_and_Data.md) | SWE-Bench Pro subset, issue eligibility, the three views, decision rubric, splits, data schema |
| 2 | [docs/02_Models_and_Compute.md](docs/02_Models_and_Compute.md) | Which models play which role, the compatibility gate, JarvisLabs setup, cost model |
| 3 | [docs/03_Experiments.md](docs/03_Experiments.md) | Six studies, nine experiments, three campaigns: hypothesis, design, controls, ablations, metrics, decision rules |
| 4 | [docs/04_Implementation_Plan.md](docs/04_Implementation_Plan.md) | Code layout, module contracts, build order, code skeletons, tests |
| 5 | [docs/05_Smoke_and_Pilot_Runs.md](docs/05_Smoke_and_Pilot_Runs.md) | Smoke runs (does the pipeline work?) then the signal pilot (what results are we getting?) before scaling |
| 6 | [docs/06_Training_RL_and_Repair.md](docs/06_Training_RL_and_Repair.md) | Paper 2 training arms, optional RL environment, E6 repair levers |
| 7 | [docs/07_Analysis_and_Statistics.md](docs/07_Analysis_and_Statistics.md) | Estimands, clustering, uncertainty, preregistration template, denominator waterfall |
| 8 | [docs/08_Timeline_Budget_Risks_Decisions.md](docs/08_Timeline_Budget_Risks_Decisions.md) | Dated milestones, ₹10,000 allocation, risk register, open PI decisions |
| 9 | [docs/09_Prior_Work_and_Novelty.md](docs/09_Prior_Work_and_Novelty.md) | Nearest prior work and the claims we must not make |
| 10 | [docs/10_Legacy_Disposition.md](docs/10_Legacy_Disposition.md) | Where every legacy RQ1 to RQ4 experiment went |

## Repository layout (target)

```
README.md
docs/                     # this documentation set (source of truth)
decisions/DECISIONS.md    # PI decision register (append-only)
rc/                       # Python package (see docs/04)
configs/                  # model, campaign and run configs (YAML)
tests/                    # unit + instrument tests
data/                     # manifests only; large artefacts live off-repo
web/                      # Next.js site
```

## Package layout

Checklist item 0.3 skeleton (stubs only; no research logic):

```
rc/          config.py schema.py cli.py
rc/data/     swebp.py screen.py select.py splits.py cards.py
rc/render/   prompts.py variants.py
rc/infer/    backends.py
rc/score/    parse.py actions.py logprob.py
rc/store/    runs.py shards.py
rc/model/    hooks.py replay.py
rc/interp/   patching.py readouts.py known_routes.py
rc/env/      excerpt_env.py docker_env.py oracle.py
rc/grading/  labels.py rubric.py
rc/analysis/ metrics.py stats.py figures.py waterfall.py
configs/     models/  runs/  screen.yaml
manifests/
runs/        INDEX.csv
tests/
```

Verify the skeleton:

```bash
pip install -e ".[dev]"
pytest -q
python -m rc.cli --help
```

## Governance

- The PI approves: changes to the RQs or programme direction; frozen hypotheses, benchmark subsets, sample sizes and preregistrations; any paid compute; merges to `main`.
- Code is written in Cursor and reviewed in a separate Claude project. LLMs may find bugs in generator or harness code. **LLMs never produce labels, gold actions or grades.** The PI is the sole annotator unless a second annotator is added by decision.
- Every number in a paper or on the site must trace to a run ID, config hash and data manifest.

## Evidence labels used in all documents

| Label | Meaning |
|---|---|
| **[PUB]** | Published or preprinted finding, with citation |
| **[AUTH]** | Author interpretation in a cited source |
| **[OURS-H]** | Our hypothesis |
| **[OURS-P]** | Proposed experiment or design, not run |
| **[INFRA]** | Implemented and tested infrastructure |
| **[RUN]** | Completed run, with run ID |
| **[OBS]** | Observed result from a completed run |
| **[PI]** | PI-approved decision (dated, in `decisions/DECISIONS.md`) |
| **[OPEN]** | Undecided; needs PI decision |
