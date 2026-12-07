# Runbook status

Status of the runbook's setup steps S0.1 to S0.10 and of Step 2 (S1.1 to S1.7).

| Step | Status |
|---|---|
| S0.1 | blocked |
| S0.2 | blocked |
| S0.3 | blocked |
| S0.4 | blocked |
| S0.5 | blocked |
| S0.6 | blocked |
| S0.7 | blocked |
| S0.8 | blocked |
| S0.9 | blocked |
| S0.10 | blocked |

## Why each step is blocked

- S0.1 to S0.10: the step definitions live in the runbook artifact (https://claude.ai/artifact/PvDVEJkALC8N3ePSztiLEp), which could not be read from this environment, and they are not written anywhere in the repository. Each step's status will be set once the PI confirms what it covers. Step 1 work done so far (uv environment, package layout, CLI, manifest, seeds, CI) is described in the Step 1 pull request.

## Step 2: StaleState-Py Tier 1 program generator (S1.1 to S1.7)

The runbook text for S1.1 to S1.7 could not be read from this environment. The rows below follow the seven
numbered items of the Step 2 task in order. Please correct the mapping if the runbook numbers them differently.

| Step | Covers (Step 2 task item) | Status |
|---|---|---|
| S1.1 | `rc/gen/schema.py`: FactorCell, Program, Item (frozen, JSON round trip) | done |
| S1.2 | `rc/gen/factors.py`, `configs/gen/names.yaml`: balanced 48-cell grid, disjoint equal-length name pools | done |
| S1.3 | `rc/gen/templates/base.py`: Template protocol, LineBuilder, shared donor construction | done |
| S1.4 | Template rules (no randomness, fixed skeletons, fixed NOTE slots, one consumer line) enforced by tests | done |
| S1.5 | Tier 1 templates: R1 (3), R2 (2), R3 (2), two skeletons each, in `rc/gen/templates/` | done |
| S1.6 | Reference case R1.alias_chain_fn reproduces 120, 225, 225, 207 with identical line maps | done |
| S1.7 | `donor_cells` D1 to D3 for every template; `rc/gen/render.py` and the `rc gen render / demo-triad / balance` commands | done |

Not part of Step 2 and not built: the oracle, rivals, triad checks and splits (Steps 3 to 5), and Tier 2 templates.
Open design questions for the PI are listed in the Step 2 pull request description.

## Step 6: E0 competence and calibration (S6.1 to S6.11)

Code: `rc/exp/e0_competence.py`, `rc run score` (alias `rc run campaign`), `rc analyse waterfall`, `rc analyse report`
(alias `rc analyse e0`), `rc gate check`, `configs/campaigns/e0_round1.yaml`. Until Step 2 writes `store/dev`, runs use
the 20 hand-made items in `tests/fixtures/e0_items.jsonl`. CPU smoke on Pythia-70M passes end to end (plumbing only:
Pythia answers no item). No GPU run yet.

| Step | Covers | Status |
|---|---|---|
| S6.0 | GPU runs refuse to start unless the freeze named by `requires_freeze` (G0) is in the ledger | implemented |
| S6.1 | Per-item and per-stage timings in `timing.json`; `--dry-run --timing <run>` replaces the estimate | implemented |
| S6.2 | Round 1 config and runner: generation, rival scoring, one-pass log, resume by item_id, SHA256SUMS | verified on CPU |
| S6.3 | `rc analyse waterfall --run`: outcome table, exits 1 when format failures exceed 10% | verified on CPU |
| S6.4 | Same runner for later rounds; `e0_round2.yaml` onwards depend on round 1 results | planned |
| S6.5 | Thinking-mode sample: refused (P1 renders with thinking off; no think-block stripping) | blocked |
| S6.6 | Random-init baseline: `--random-init` or `model_init: random` | verified on CPU |
| S6.7 | Copy, verify, delete: `SHA256SUMS` is `sha256sum -c` compatible | implemented |
| S6.8 | Outcome waterfall by family, value form, note, dose; state horizon; dose-response; written vs computed | verified on synthetic data |
| S6.9 | `other_audit.jsonl`: up to 50 other-integer outputs from cells above 20% | implemented |
| S6.10 | `difficulty_proposal.yaml` (proposal only; `prereg/difficulty.yaml` is written and frozen by the PI) | implemented |
| S6.11 | G0 packet via `rc.analysis.report.build` with the E0 tables; `rc gate check G0` exits 0, 1 or 3 | verified on CPU |
