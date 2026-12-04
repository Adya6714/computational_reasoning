# 00 · Research Master

Status: **[OURS-P] design for PI sign-off**, 4 Dec 2026. Source baseline `0062481`. Execution: [04_Implementation_Plan](04_Implementation_Plan.md), [05_Smoke_and_Pilot_Runs](05_Smoke_and_Pilot_Runs.md).

---

## 1. Programme in one paragraph

Language models acting as coding agents hold several competing pieces of state at once: an earlier diagnosis they wrote, fresh tool output, and facts about which component or entity that output describes. RC asks how those states are represented, which one causally drives the next dependent action, why naturally produced wrong diagnoses persist, and whether intervening on the mechanism improves reliability. **Paper 1** tests inference-time source use and the fate of spontaneous errors. **Paper 2** tests what training changes inside the model. A **repair paper** exists only if an independent positive result supports it.

**Three starting checkpoints.** Pythia-70M-deduped on CPU validates the instrument. Qwen3-4B is the GPU discovery model. Llama-3.1-8B-Instruct replicates the decisive contrast, with Olmo 3 7B Think as a substitute. LoRA variants are conditional. See [model roles](02_Models_and_Compute.md).

**Execution.** V0/S0 → Qwen feasibility and benchmark selection → E1/E2A/E2B → E3 natural errors and replication → E6 repair if the trigger is usable. E4/E5 proceed when paired-seed training fits the allocation. E2A is the first scientific stop/go. See the [methods and experiments](03_Experiments.md) and [run checklist](05_Smoke_and_Pilot_Runs.md).

## 2. Fixed research questions (wording frozen [PI], 29 Nov 2026)

1. **RQ1 Representation.** What computational information and state do language models internally represent, and how are these representations organized?
2. **RQ2 Computation.** How do language models transform, update, maintain, and use computational information during multi-step reasoning?
3. **RQ3 Computational failure and recovery.** How do computational errors arise, persist, and propagate, and under what conditions are they detected, corrected, bypassed, or recovered from?
4. **RQ4 Causal improvement.** Can interventions on the underlying computational mechanisms improve reasoning reliability, and do these improvements generalize?

How the design serves each RQ:

| RQ | Served by | What it contributes |
|---|---|---|
| RQ1 | S1/E1, S5/E5A | Which value, source and entity binding is decodable before a decision, and whether training changes accessibility |
| RQ2 | S2/E2A, E2B, S5/E5B | Whether that state causally drives the next action, when evidence becomes causally relevant, whether the model composes observed state with consumer code |
| RQ3 | S3/E3A, E3B | Whether a causally validated measurement forecasts which spontaneous wrong diagnoses persist |
| RQ4 | S4/E4, S6/E6 | Whether a training manipulation changes selective updating; whether one mechanism-guided lever repairs decisions at acceptable cost |

## 3. Unit of study: one decision in a benign repository issue

**Illustrative example (not a benchmark issue, not an observed result):**

- A user changes a project setting from `draft` to `final`. The save succeeds. A background worker still exports `draft`.
- The agent reads the request handler and writes: "The API probably failed to save the change."
- New evidence arrives. Two matched versions:
  - **Relevant:** a fresh DB connection reads `final` *for the affected project*. This weakens the save-failure diagnosis. Inspecting the queued snapshot becomes well supported.
  - **Irrelevant:** a fresh DB connection reads `final` *for a different project*. Same words, same value. The save-failure diagnosis stays unresolved. Reading the affected record is the useful next check.
- An agent that always obeys the newest log fails this distinction. An agent that binds evidence to its entity passes.

Three independently variable factors:

| Factor | Example values | Why it matters |
|---|---|---|
| Observed value | `final` vs `draft` | What the evidence says |
| Entity the observation concerns | affected project vs other project | Whether the evidence bears on the diagnosis at all |
| Consumer read behaviour | worker exports queued snapshot vs worker re-fetches DB row | What the value implies downstream |

Executable truth table for the consumer factor:

| DB | Queue snapshot | Worker | Executable output |
|---|---|---|---|
| `final` | `draft` | exports message payload | `draft` |
| `final` | `draft` | fetches row by message project ID | `final` |

## 4. Candidate discoveries (what success would look like)

- **Paper 1 [OURS-H]:** after an agent writes a wrong diagnosis, a measurable internal state determines how evidence about the affected component influences its next decision. The same state coordinate tested by intervention on controlled replays, frozen before confirmation, then predicts which *natural* mistakes persist on unseen issues, beyond the visible trace, action probabilities and a generic hidden-state error probe.
- **Paper 2 [OURS-H]:** changing one property of training experience changes whether models (a) merely retain competing observations, (b) select between them, or (c) derive a downstream consequence from consumer code. [Learning Mechanics](https://learningmechanics.pub/openquestions) Direction 10 motivates functional equivalence tests across models and training arms. Direction 4 motivates predicting the recipient's outcome under unseen combinations of value, entity binding and consumer, then checking the prediction with joint interventions. Direction 11 would need a separate training-dynamics design.
- **Repair [OURS-H, conditional]:** a frozen state-triggered recheck beats a visible-only trigger with access to the same recheck, matched retry, reread and an available verifier on net improvement, clean-case harm and cost.

## 5. What would defeat each interpretation

| Claim | Defeater we test for |
|---|---|
| State X drives action | Random norm-matched or unrelated-entity patch moves the action as much (generic push) |
| Effect follows the dependency | Donor reversal does not flip the sign; recipient copies the donor's answer instead of moving to its own justified action |
| Forecast reflects mechanism | Generic hidden-state probe or visible-trace baseline matches it at the same cutoff |
| Training changed selection | Readout accessibility alone differs; or performance explained by lexical matching (`snapshot` → `draft`) |
| Repair works | Matched retry or reread at equal cost does as well; clean-case harm exceeds tolerance |

## 6. Sign-off scope

- Approve: the design for **feasibility** and the **₹800 feasibility stage** (subject to separate spend approval).
- Not approved by sign-off: positive discoveries, paper acceptance, full-budget execution. These stay empirical decisions with gates in [03](03_Experiments.md) and [08](08_Timeline_Budget_Risks_Decisions.md).
- The 18 Dec commitment is a **reproducible scientific demonstration plus an evidence-based continue / narrow / stop decision**, not a finished paper.

## 7. Common benchmark rules (detail in [01](01_Benchmark_and_Data.md))

- Start with short executable programs and public SWE-Bench Pro V2. If SWE cannot meet the [development feasibility gate](01_Benchmark_and_Data.md#realistic-benchmark-gate), assess τ²-Bench Telecom. Freeze one realistic setting before confirmation.
- For each issue link three views: full episode, replay ending before a diagnostic action, reduced executable excerpt reproducing the state dependency.
- Split by repository or bug family **before** making variants. Variants stay in their parent's split.
- Official task outcome grades final resolution. Our rubric grades which next checks or edits the visible evidence supports. Multiple justified actions allowed.
- Independently verify observed component, entity, event time and runtime value.
- Hidden tests and future tool results never enter any predictor.

## 8. Structure: six studies, nine experiments, three compute campaigns

| Campaign | Studies / experiments | Decisive comparison | Primary output |
|---|---|---|---|
| **A · Controlled replay** | S1/E1, S2/E2A, E2B | Targeted state exchange vs self, irrelevant, norm-matched random, with donor reversal | Dependency-specific change in target-vs-rival action log-odds relative to controls, held-out issue intervals. **E2A is the first scientific stop/go.** |
| **B · Natural trajectories** | S3/E3A, E3B | Joint same-cutoff baseline with and without the frozen E2A state measurement | Paired held-out log-loss gain on the next use of the first objectively contradicted self-generated diagnosis; replication in an independent family |
| **C · Controlled learning** | S4/E4, S5/E5A, E5B | Randomized cue-binding training arms on paired seeds; accessibility vs causal use; consumer read behaviour varied independently | Training-arm difference in selective updating; signed intervention effects on identical held-out cases |
| **Conditional repair** | S6/E6 | Frozen state trigger vs a visible-only trigger using the same recheck, retry, reread and an available verifier | Net improvement, clean-case harm, cost, executable outcome checks |

Full experiment specifications: [03_Experiments](03_Experiments.md).

## 9. Paper map

| Paper | Experiments | Headline condition | Fallback if headline fails |
|---|---|---|---|
| Paper 1 | E1, E2A, E2B, E3A, E3B | E2A passes controls AND E3A shows meaningful held-out gain over same-cutoff baselines AND E3B replicates | Narrow to the controlled causal finding (E1/E2) with honest boundary report |
| Paper 2 | E4, E5A, E5B | Reproducible seed-level training effect AND intervention discriminating selection from fresh derivation | Report behavioural training effect only, or null with precision |
| Repair | E6 | Beats best matched comparison with tolerable harm | Not written |

## 10. Programme-level non-goals

- No claim of priority for generic error tracing, probe prediction of failure, source swapping, benchmark replay or checkpoint curves ([09](09_Prior_Work_and_Novelty.md)).
- No claim that the model "updated its internal model of the repository". Claims stay at the level of the specific dependency tested.
- No claim from excerpts is reported as a repository-level claim unless reproduced in full episodes.
