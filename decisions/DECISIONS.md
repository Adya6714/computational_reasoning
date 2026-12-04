# PI Decision Register (append-only)

Rules: one row per decision; never edit past rows; a reversal is a new row that cites the old ID. Only the PI adds rows.

| ID | Date (IST) | Decision | Evidence / doc | Supersedes |
|---|---|---|---|---|
| P-001 | 2026-11-29 | RQ1 to RQ4 wording fixed; not to be rewritten, narrowed or merged | docs/00 §2 | |
| P-002 | 2026-12-0_ | Consolidated design (6 studies, 9 experiments, 3 campaigns) [approve / reject] | docs/00, docs/03 | legacy RQ designs at 0062481 |
| P-003 | | ₹800 feasibility spend [approve / reject] | docs/02 §7 | |
| P-004 | | Split unit | docs/01 §6 | |
| P-005 | | Primary model | docs/02 §2 | |
| P-006 | | τ values, N, harm tolerance | docs/07 §3 | |

## Open decisions (checklist 0.6)

For feasibility planning, see the proposed [benchmark](../docs/01_Benchmark_and_Data.md#realistic-benchmark-gate), [checkpoint roles](../docs/02_Models_and_Compute.md), and [run checklist](../docs/05_Smoke_and_Pilot_Runs.md). The table below records the original open defaults. Proposed replacements require a PI decision row before confirmation or spending.
When one is decided, add a P-row to the register above and set Status to "decided (P-0xx)".

| ID | Decision | Default | Decide by | Status |
|---|---|---|---|---|
| D1 | Sign off design for feasibility | Approve | 3 Dec | open |
| D2 | Approve 800 rupee feasibility spend | Approve, staged: GPU smoke run first, max 200 rupees | 7 Dec | open |
| D3 | Split unit | Bug family within repository; also report repository-clustered intervals | 5 Dec | open |
| D4 | Primary model (after measurement) | Smallest candidate that passes the gate with enough event yield | 10 Dec | open |
| D5 | Agent scaffold | Minimal scaffold, no forced diagnosis turns | 7 Dec | open |
| D6 | Thresholds (tau), sample sizes, harm tolerance | Set from pilot variance | Before any confirmation run | open |
| D7 | Independent family for E3B | Olmo 3 7B Think if competent, else Qwen3-8B | After E2A verdict | open |
| D8 | Frontier API model and budget | One model, behaviour only | After E3A | open |
| D9 | RL arm in Paper 2 | Defer; supervised arms first | After E4 pilot | open |
| D10 | E6 repair lever | Choose after Paper 1 results | After E3A | open |
| D11 | Second annotator | Merged into D14 | n/a | merged |
| D12 | Dataset config to pin | V2 default (642 rows) unless a reason to use v1 (731 rows) is found; print columns first | 4 Dec, before item 1.1 | open |
| D13 | Primary model candidate | Qwen/Qwen3-4B for smoke and feasibility; revisit Qwen3.5 only if the competence gate fails | 7 Dec | open |
| D14 | Second reader for labels | A human technical peer, never an LLM | 5 Dec, before item 1.10 | open |
| D15 | Rule-stated vs rule-absent prompts | Run both; rule-absent is the primary condition | 5 Dec | open |
