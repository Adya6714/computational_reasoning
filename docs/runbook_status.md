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
