# Source-level placeholder / fallback audit (Phase 2)

Status at tip including this commit. Production paths must not silently fall back.

| Location | Kind | Status |
|---|---|---|
| `trajectories.assign_group` | taxonomy | **Real** — exact path match; other/invalid not collapsed to correct |
| `sampling.stratified_by_group_and_family` | sampling | **Real** — hash order; explicitly not first-N |
| `s1_runner.run_dry_production_plan` | dry-run | Planning only; labelled `NO_EXPERIMENTAL_RESULTS` |
| `s1_runner.run_mock_tiny_e2e` | fixture | Real tensors; results not scientific |
| `s1_runner.run_production_extract` | production | Requires offline loader; `allow_download=False` hard refuse |
| `s1_runner.align_counterfactual_program` | spans | Heuristic line spans for CF programs; fails via `align_spans` on ambiguity |
| `s2_runner.build_counterfactual_pair` | units | **Real** distinct CF oracles |
| `s2_runner.run_tiny_e2e` score rows | fixture | Synthetic arm labels for score plumbing only |
| `s2_runner` E2 Engine full sweep | deferred | Import verified; full Engine.sweep on Olmo requires GPU host |
| `s3_contrasts.fixture_compare_checkpoints` | fixture | Random matrices; not science |
| `s4_organism.run_cpu_smoke` | smoke | Real tiny train; `SMOKE_ONLY_NOT_SCIENTIFIC` |
| `billing.A100 … 99.40` | audit constant | Documented double-GST mistake; not used for budgets |
| Answer position | policy | Forbidden for state claims (`FORBIDDEN_FOR_STATE_CLAIMS`) |

No silent `len-2` answer guess in Phase 2 site aligners.
