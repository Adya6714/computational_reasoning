# RC Programme, RQ2: Experimental Designs (all experiments)

- **Date:** 1 December 2026
- **Status:** designs for PI review following the 1 Dec decision to design all RQ2 experiments. Nothing frozen, no compute spent, no repository touched.
- **Contents:** index and shared infrastructure, then one design per experiment (RQ2-V1, RQ2-E1 to RQ2-E8).


---

## RC Programme, RQ2 Experimental Designs: Index and Shared Infrastructure

- **Date:** 1 December 2026
- **PI:** Adya Srivastava
- **PI decision recorded (1 Dec 2026):** go ahead with **all** RQ2 candidate experiments (E1 to E8 and validation step V1) into full experimental design. See `RC_RQ2_PI_Decision_Log.md`.
- **What this does not do:** it does not freeze any hypothesis, threshold, sample size, benchmark, model or preregistration. No compute is spent and no repository is touched. Every design element below is **[Proposal]** unless marked otherwise.
- **RQ2 (fixed wording, 29 Nov):** "How do language models transform, update, maintain, and use computational information during multi-step reasoning?"
- **Sources:** RQ2 Landscape and Evidence Ledger (27 Nov); Programme Synthesis and Decision Register (29 Nov); RQ1 Experimental Design (29 Nov); RQ1 PI Decision Log (30 Nov).
- **Skills used:** Experimental Designer (structure of every design: estimand, units, controls, analysis, falsification, PI checklist) and Adversarial Reviewer (the "risks and alternative explanations" section of each document). Both were loaded in this conversation on 27 Nov. No new literature search was run for these designs; all citations come from the 27 Nov dossier and the 29 Nov synthesis, with their read labels.

---

### 1. Naming

RQ1 already uses E1 to E6, and the programme synthesis uses PROG-E0 to PROG-E5. To avoid collisions, this package uses **RQ2-E1 to RQ2-E8** and **RQ2-V1**.

| ID | Short name | Document | Dossier direction |
|---|---|---|---|
| RQ2-V1 | Validation testbed for token-axis methods | `RQ2_V1_Validation_Testbed.md` | I1 |
| RQ2-E1 | Read policy: copy, recompute, shortcut, pre-commitment | `RQ2_E1_Read_Policy.md` | RD1 |
| RQ2-E2 | Dependent updates: eager vs lazy | `RQ2_E2_Dependent_Updates.md` | RD2 |
| RQ2-E3 | Execution order under premise permutation | `RQ2_E3_Execution_Order.md` | RD4 |
| RQ2-E4 | Fixed-operand operation swap | `RQ2_E4_Operation_Swap.md` | RD5 |
| RQ2-E5 | Internal depth vs externalisation point | `RQ2_E5_Depth_vs_Externalisation.md` | RD3 |
| RQ2-E6 | Composition regime in pretrained reasoning models | `RQ2_E6_Composition_Regime.md` | RD6 |
| RQ2-E7 | Control components: trajectory vs accuracy | `RQ2_E7_Control_Dissociation.md` | RD7 |
| RQ2-E8 | Tool-result integration | `RQ2_E8_Tool_Integration.md` | RD8 |

---

### 2. How the experiments cover RQ2

RQ2 has four verbs. The dossier added two splits: the **depth axis** (layers inside one forward pass) versus the **token axis** (the written trace), and **routing** (which information is read) versus **scheduling** (which operation or behaviour comes next).

| RQ2 part | Experiments | Axis |
|---|---|---|
| **Transform** (what operation is applied to a value) | E4 operation swap; E6 composition regime | Depth |
| **Update** (how a value changes over steps) | E2 dependent updates | Depth (no CoT) and token |
| **Maintain** (how a value persists and is retrieved) | E1 read policy; E3 execution order; E5 depth vs externalisation | Token (E1); both (E3, E5) |
| **Use / control** (what decides what is read or computed next) | E7 control components; E8 tool integration; E1's read edge (routing) | Token |

Mechanism taxonomy IDs (dossier Section 3) tested by each experiment:
- **E1:** R1 copy, R2 recompute, R3 shortcut, R4 pre-commitment/backward, R5 mixture; Y1/Y2 redundancy.
- **E2:** S2 query-time aggregation, S4 suppression, S6 external memory; K1 associative composition.
- **E3:** K2 layer-serial vs K4 token-serial; C5 query-driven order.
- **E4:** C3 operation selection; T1/T4 heuristic or lookup arithmetic.
- **E5:** K4 token-serial composition; depth allocation.
- **E6:** K1 to K3.
- **E7:** C4 behaviour scheduling; C8 stop/continue.
- **E8:** C6 delegation gate; R1/R2 applied to tool outputs.

---

### 3. Register status and overlaps (stated openly)

The 29 Nov decision register is **Proposed, not approved**. Your 1 Dec decision supersedes it for RQ2 design purposes. Where the register advised against an experiment, the document says so and states what the design must do to justify it.

| ID | 29 Nov register (Proposed) | Novelty status (27 Nov audit) | What the design must add to be defensible |
|---|---|---|---|
| E1 | MODIFY: merged into PROG-E1 as the correct-run baseline; W vs S alone REJECTED (DR-14) | Substantial overlap behaviourally; potentially novel narrowed | P channel, per-item mixture weights, pre-commitment split, read-edge localisation, program execution. **Shares items and code with PROG-E1** |
| E2 | DEFER | Potentially novel (dependent updates) | Guo et al. replacement design as the null |
| E3 | DEFER | Potentially novel | Causal timing, not probes |
| E4 | DEFER | Potentially novel (narrow) | Fixed-operand swap, cross-step reuse |
| E5 | **REJECT** for now (substantial overlap) | Substantial overlap | Per-item mechanistic link only; behavioural depth limits treated as known |
| E6 | DEFER | D4 overlap; D5 unresolved | Procedural tasks; matched baselines for back-patching |
| E7 | **REJECT** (replication only) | Localisation likely established | Replication plus explicit accuracy vs trajectory dissociation |
| E8 | DEFER | Potentially novel (integration) | Run as an extension of E1's design |
| V1 | Required infrastructure | Not a standalone contribution | Positive control for E1 and E3 |

---

### 4. Shared infrastructure

All RQ2 experiments run on one infrastructure, shared with RQ1 (Study A/B) and PROG-E0 to E4. This follows the RQ1 design's recommended architecture and DR-06/DR-07 (Proposed).

#### 4.1 Task environments

| Environment | Derived from (established sources) | Ground truth | Used by |
|---|---|---|---|
| **D-GEN** (procedural programs) | Kudo et al. assignment chains (Findings EACL 2026); Panda et al. procedures; Wu, Geiger & Millière binding chains (ICML 2025); iGSM DAG format (Ye et al.); DSR-Bench op sequences | Python executor; every intermediate value and dependency edge | E1, E2, E3, E4, E5, E6, E8, V1 |
| **F-EXEC** (traced program execution) | CRUXEval; LiveCodeBench execution split; REval programs; CoRE as reference | `sys.settrace` instrumented interpreter plus an independent second tracer | E1 (flagship), E3, E8 |
| **S-STATE** (state tracking) | Permutation/S5 word problems (Li, Guo & Andreas, ICML 2025); boxes (Kim & Schuster ACL 2023; Tang et al. code); DSR-Bench | Group arithmetic / box simulator | E2, E6 |
| **P-PATH** (controlled latent steps) | Path-finding with controlled latent steps (Xu et al. 2604.06427); iGSM DAGs | Graph solver | E5 |
| **C-SEARCH** (control-heavy) | Countdown / Stream of Search (Gandhi et al.); ZebraLogic with solver propagation logs; MATH-500 (split named) | Solvers; program checks on final answers | E7 |
| **T-TOOL** (tool scaffold) | D-GEN and F-EXEC items with a calculator / Python tool; τ²-Bench style call format (Gong et al. 2610.09624) | Executor | E8 |

**D-GEN dials (logged per item):** depth (number of operations); width (live variables); fan-out; write-to-read distance; number of independent copies of a value; premise order; query position (before or after the updates); operation type (copy, lookup, add, subtract, multiply, dependent update); distractor count; value regime (single-token values on each target tokenizer).

**Benchmark derivation rules (Benchmark agent, 27 Nov; Proposed):**
1. Item-level provenance map to the source benchmark.
2. Executable program over explicit state.
3. Ground truth only from executor or solver; no human or LLM step labels.
4. Executor agreement with the source answer on all retained items, plus a second implementation on a sample.
5. Store the partial order where step order is not unique.
6. Intervention-ready counterfactual pairs: one-value differences at equal token length.
7. Per-item knobs logged.
8. Contamination controls: fresh values and names, template-hash splits, a verbatim-source arm.
9. Score internals against executor states, never against model CoT text.
10. Behavioural gate first: mechanistic analysis on steps the model gets right; failures go to RQ3.

**MATH rule:** any use of MATH names the split (PRM800K moved 4,500 test problems into training).

#### 4.2 Models (all Proposed; DR-05 unresolved)

| Role | Candidate | Why |
|---|---|---|
| Primary | **Qwen3-8B** | Dense; thinking on/off on the same weights; used by Gong 2026 and Liu & Honavar 2026; circuit-tracer PLTs exist for Qwen-3 0.6B to 14B (SECONDARY); comparable with Kudo and Bhupatiraju & Nyaupane |
| Development only | Qwen3-1.7B / Qwen3-4B | Code validation; never reported as evidence |
| Second family (mandatory for core claims) | Olmo 3 7B Think, or Llama-3.1-8B-Instruct as fallback | Kudo shows written-value dependence is family-dependent |
| E7 only | DeepSeek-R1-Distill-Qwen-14B / -Llama-8B | Where Venhoff et al. and Thought Anchors localised components; replication must use the same models |
| Scale check (later) | Qwen3-14B | Only after a core result; 14B with backward passes is tight on 40 GB |

**Open conflict:** the 25 Nov model report recommends Qwen3.5-9B (hybrid); the synthesis recommends Qwen3-8B. Hybrid recurrent-state interventions are prefill-only in current tooling. This is your call (DR-05).

#### 4.3 Tooling (DR-16, Proposed)

| Layer | Tool | Use |
|---|---|---|
| Generation | **vLLM** | Hook-free trace generation; store all traces (batching is non-deterministic) |
| Ground truth | Python executor; `sys.settrace` tracer plus a second tracer | Values and dependency edges |
| Interventions (core) | **PyTorch forward hooks on Hugging Face models + nnsight** | Activation patching, path patching, attention suppression, teacher-forced replay |
| Subspace methods (only if needed) | **pyvene** | DAS / interchange with linear, low-rank maps |
| Exploration (optional) | TransformerLens 3.0 (record version; defaults changed) | Quick inspection |
| Hypothesis generation only | circuit-tracer (Qwen-3 PLTs), SAELens | Candidate sites; never evidence of use; cannot see QK routing |
| Robustness | CoAx-style conditional co-ablation (Gong et al. 2607.01940) | Backup pathways |
| Statistics | Python: statsmodels (mixed-effects), item-clustered bootstrap, TOST equivalence tests, FDR / max-statistic permutation | All analyses |

**Proposed repository modules** (in `reasoning-computation`, for Cursor to build after your approval):
```
generators/   d_gen.py  f_exec_ingest.py  s_state.py  p_path.py  c_search.py  t_tool.py
executor/     tracer_settrace.py  tracer_second.py  verify_agreement.py
parser/       trace_parser.py  value_alignment.py  collision_rule.py
models/       load.py  thinking_toggle.py  replay.py  compat_gate.py
interventions/ patch.py  path_patch.py  attn_block.py  interchange.py  das.py  steer.py  coax.py
controls/     random_direction.py  random_site.py  random_init_model.py  renaming.py  position_shift.py
analysis/     mixed_models.py  bootstrap.py  tost.py  timing_profiles.py  signatures.py
registry/     items.parquet  runs.parquet  provenance.yaml
```

#### 4.4 Gates every experiment inherits
1. **Compatibility gate** (25 Nov report §4.3): parity with reference outputs, identity patch, replay fidelity above 99%, hooks during generation.
2. **RQ2-V1 validation** for token-axis claims (E1, E3, E8).
3. **Known-result positive control** (DR-17): Kudo-style written-value dominance on D-GEN in the primary model.
4. **Behavioural gate:** per-step accuracy measured before any mechanistic run.
5. **Yield pilot:** generation only; sets sample sizes by simulation.

#### 4.5 Shared evidence standard (DR-08, Proposed)
- A "transformation" claim needs **computational-role evidence**: a constrained (linear, low-rank) interchange whose output follows a specific non-identity function across many counterfactual values.
- Every learned subspace is compared against a random-init model and a random subspace.
- Every null needs a passing positive control and an equivalence bound.
- **Unit of analysis:** the item. Prompts and samples are clustered within items.
- **Sites:** chosen on a discovery split and tested on a disjoint confirmation split.
- **Ablations:** at least two types are reported, with direct and total effects.
- **Generality:** replication on a second family before any general claim.

---

### 5. Build order and dependencies

```
Gates (compat, positive control) ── V1 ──┬── E1 ── E8
                                          └── E3
D-GEN ──┬── E2 (needs no V1; no CoT)
        ├── E4 (no CoT)
        ├── E6 (S-STATE)
        └── E5 (P-PATH; thinking on/off)
C-SEARCH ── E7 (separate models; resampling)
```

- **Cheapest first:** E2 and E4 (short prompts, no CoT, single-token values).
- **Blocked by V1:** E1, E3 and E8 must not report token-axis claims before V1 passes.
- **Most expensive:** E7 (resampling) and E5 (item-matched mode comparison).
- **Shared with other RQs:** E1 shares items, models and intervention code with PROG-E1 and RQ1-E1. A single run can serve all three if you approve the merge (decision X-1 below).

---

### 6. Compute budget (all INFERENCE; no measurements)

Assumption: A100-40GB at about ₹84/hour (25 Nov model report, SECONDARY, before GST). Single primary family.

| Item | GPU-hours | ₹ (approx.) |
|---|---|---|
| Gates + positive control | 4 to 6 | 340 to 500 |
| V1 (small models trained from scratch + method validation) | 3 to 6 | 250 to 500 |
| E1 | 12 to 20 | 1,000 to 1,700 |
| E2 | 6 to 10 | 500 to 850 |
| E3 | 10 to 16 | 850 to 1,350 |
| E4 | 6 to 10 | 500 to 850 |
| E5 | 12 to 20 | 1,000 to 1,700 |
| E6 | 8 to 14 | 670 to 1,200 |
| E7 | 20 to 35 | 1,700 to 2,950 |
| E8 | 8 to 12 | 670 to 1,000 |
| **Total, one family** | **89 to 149** | **about 7,500 to 12,600** |
| Second-family replication of surviving core contrasts | +30 to 50% | +2,300 to 6,300 |

**Implication [Interpretation]:** running all nine on one family uses most or all of the ₹10,000 credits, and second-family replication does not fit. Every design is still written in full, but the order in which experiments receive compute is a decision for you (X-3). The cheapest path to an informative result is gates, then E2 and E4, then V1 and E1.

---

### 7. Cross-experiment decisions for the PI

| ID | Decision | Options |
|---|---|---|
| X-1 | Merge RQ2-E1 with PROG-E1 and RQ1-E1 into one run on shared items? | Merge / keep separate |
| X-2 | Primary model (DR-05) | Qwen3-8B / Qwen3.5-9B / Llama-3.1-8B-Instruct |
| X-3 | Order in which experiments receive compute | Cost-first (E2, E4, V1, E1, ...) / priority-first / other |
| X-4 | Adopt the shared evidence standard (Section 4.5) for all RQ2 claims? | Adopt / modify |
| X-5 | Second family: Olmo 3 7B Think or Llama-3.1-8B-Instruct? | |
| X-6 | Keep E5 and E7 despite the register's REJECT recommendation, under the narrowed claims in their documents? | Keep / defer / drop later |
| X-7 | Paper Investigator full reads before any freeze: Jia & Mu 2609.25366; Guo 2609.38866; Qu & Gomes 2609.17804; Zhong 2601.17593; Cox 2603.01437; Xu 2604.06427; Kurtulush 2608.09942; Scalena 2606.13603; Bhupatiraju & Nyaupane 2609.27038 | Approve / subset |
| X-8 | Dated re-search for scoops immediately before any freeze | Approve |

---

## RQ2-V1: Validation Testbed for Token-Axis Methods

- **Status:** design for PI review. Nothing approved beyond the 1 Dec decision to design all RQ2 experiments. No sample size, threshold or model is frozen.
- **Type:** infrastructure and positive control. **Not a standalone contribution** (novelty audit, 27 Nov).
- **Blocks:** RQ2-E1, RQ2-E3, RQ2-E8. These must not report token-axis claims until V1 passes.

### 1. Claim
- **If V1 passes:** "Our intervention designs (written-value vs source factorial, read-edge blocking, per-node causal timing) recover the true read policy and computation order in models where these are known by construction, with stated error rates."
- **If V1 fails:** "These designs cannot separate copy from recompute (or recover timing) even when the answer is known." In that case E1, E3 and E8 must be redesigned before any compute goes to them.

### 2. Question
Do the token-axis methods we plan to use (2 x 2 W x S conflict, attention-edge blocking, interchange timing, on-policy edits) recover known ground-truth pathways? With what false-positive and false-negative rates?

### 3. Why RQ2 needs this
- RQ2's "maintain and use" questions are token-axis questions: how a later position obtains a value written earlier.
- **No ground-truth benchmark exists for token-axis mechanisms** (methods audit, 27 Nov). InterpBench, Tracr and MIB validate single-pass circuits on short prompts.
- **Redundancy makes nulls uninterpretable.** Under OR-redundancy, noising finds neither route (Heimersheim & Nanda 2024). Self-repair hides necessity (McGrath 2023; Rushing & Nanda 2024).
- Readability layer and necessity layer differ (Jiang 2606.00926, ABSTRACT).
- So V1 calibrates what a "copy weight" or a "timing" estimate means before we trust it on Qwen3.

### 4. Closest prior work
- Shalev Merin 2610.28498 (ABSTRACT): validates its own clamp and minimal-pair tests on small transformers with known answers.
- InterpBench (Gupta et al. 2407.14494); Tracr (Lindner et al. 2301.05062): compiled or SIIT-trained known circuits.
- MIB (Mueller et al. 2504.13151): method benchmarking for circuit and variable localisation.

### 5. Benchmarks and testbed models

#### 5.1 Known-pathway models (three constructions; choose at least two)
| Construction | How the pathway is made known | Strength | Weakness |
|---|---|---|---|
| **A. Data-forced small transformers** | Train 4 to 8 layer models from scratch on D-GEN variants where only one route can solve the task: copy-only (source removed after writing), recompute-only (written value randomised during training so it is uninformative), mixture (route chosen by a per-item marker) | Realistic training; closest to Wu, Geiger & Millière's setup | Route is known behaviourally, not weight-level |
| **B. Compiled (Tracr / RASP)** | Compile a program that reads either the written token or the operands | Exact ground truth | Weights unlike trained models |
| **C. Planted pathways in a pretrained model** | Fine-tune a small pretrained model (Qwen3-1.7B) with copy-only or recompute-only data, then verify the route with ablation of the other input | Closest to the target regime | Ground truth weaker; risk of residual mixture |

#### 5.2 Tasks
D-GEN chains with single-token values: write step `a = b + c`, later read step `d = a * 2`. Dials: write-to-read distance; number of copies of `a`; presence of operands near the read.

### 6. Design

#### 6.1 Methods under test
1. **W x S factorial** (E1's core): edit the written value, the source operands, both, or neither.
2. **Read-edge blocking:** attention suppression from the read position to the written token vs to the operands.
3. **Interchange timing** (E3's core): earliest (layer, position) at which a donor's value transfers.
4. **On-policy vs off-policy edits:** for construction C only.

#### 6.2 Outcomes
- Estimated copy weight versus true route, per item and per model.
- Timing error in layers and positions.
- **False-positive rate:** the method claims copy in a recompute-only model.
- **False-negative rate:** the method misses copy in a copy-only model.
- Behaviour under redundancy (two copies).

#### 6.3 Controls
- Random-direction patches; random-site patches.
- Random-init model of the same architecture.
- Mixture models with known mixing proportion (sweep 0, 0.25, 0.5, 0.75, 1).

### 7. Analysis and pass criteria (thresholds set by PI)
- Calibration plot: estimated vs true copy weight over the mixture sweep.
- **Proposed pass criterion:** monotone calibration, with absolute error below a PI-set margin. Both FP and FN rates below PI-set ceilings for single-copy items.
- Redundant items are reported separately (expected to fail single-route tests by design).
- **If construction A and C disagree,** report both; E1's claims are then scoped to the agreeing regime.

### 8. Tooling
- PyTorch / HF training scripts for the small models.
- Tracr for construction B.
- nnsight for interventions, with the same `interventions/` modules E1 and E3 will use. **The point is to validate the exact code, not a reimplementation.**

### 9. Compute (INFERENCE)
- Small models (about 10M to 50M parameters): minutes to an hour each on one A100.
- Construction C fine-tunes at 1.7B: 1 to 3 hours.
- **Total:** about 3 to 6 A100-hours (about ₹250 to 500).

### 10. Risks and alternative explanations
- **Toy-to-real gap:** passing V1 is necessary, not sufficient. Add the natural-model positive control from the index (Kudo-style written-value dominance on Qwen3-8B).
- **Training may not produce a pure route.** Verify purity by behavioural tests (remove the other input and check failure) before using a model as ground truth.
- **Compiled weights are atypical.** Use B only as a sanity check.

### 11. Dependencies
- Needs D-GEN and the `interventions/` modules.
- Runs right after the compatibility gate.

### 12. PI decisions
1. Which constructions (A, B, C) to build.
2. Pass criteria: calibration margin, FP and FN ceilings.
3. Whether V1 results are reported in a paper's appendix (recommended) or kept internal.

---

## RQ2-E1: Read Policy on the Token Axis (Copy, Recompute, Shortcut, Pre-commitment)

- **Status:** design for PI review. Nothing frozen.
- **Register (29 Nov, Proposed):** MODIFY. Merge into PROG-E1 as the correct-run baseline. Do not claim "written value vs source" alone (DR-14).
- **Novelty (27 Nov):** substantial overlap behaviourally; potentially novel in the narrowed mechanistic form below.
- **Shares** items, models and code with PROG-E1 and RQ1-E1 (decision X-1).
- **Requires** RQ2-V1 to pass.

### 1. Claim
If supported, the paper-level claim is:
> "When a later step needs a value the model has already written, its dependence splits into measurable weights on:
> - (a) the written token (copy);
> - (b) the source operands (recompute);
> - (c) a shortcut that skips the intermediate;
> - (d) an answer committed before the step.
>
> The weights vary per item with write-to-read distance, step difficulty, redundancy and thinking mode. We localise the attention edge that implements the copy route."

If the main hypothesis fails, the claim becomes: "Read policy is item-level discrete (bimodal), not a mixture."

### 2. Research question and hypotheses
**Question:** On correct natural runs, how does a later dependent step obtain a value already written in the trace?

| ID | Hypothesis | Prediction |
|---|---|---|
| H1a | Copy weight rises with step difficulty and falls with write-to-read distance | Interaction of difficulty and distance on the W weight |
| H1b | Jia & Mu's "bypass" splits into recompute-from-source (easy steps) and pre-committed answer (hard steps) | When W and S are both edited, the residual dependence correlates with a pre-commitment probe on hard steps |
| H1c | Thinking-on runs rely more on copy than thinking-off runs on the same items | W weight higher in thinking-on runs |
| H1d (redundancy) | W weight rises with the number of written copies of the value | Dose-response in copy count (Kang et al.: one copy edited moves 9.4 to 21.1%, both 100%) |

**Competing explanations:** R1 copy; R2 recompute; R3 shortcut; R4 pre-commitment or backward derivation; R5 per-item mixture.

### 3. How it serves RQ2
- **RQ2 part:** *maintain and use.* This is the central read operation that links a stored intermediate to its later use.
- **Taxonomy IDs:** R1 to R5; Y1/Y2 (redundancy) via CoAx.
- **RQ1 link:** RQ1-E1 asks in what format the value sits at the read site (pointer vs payload). RQ2-E1 asks which source the read draws on.
- **RQ3 link:** PROG-E2 runs the same factorial on the model's own wrong values. RQ2-E1 is its correct-run reference.
- **RQ4 link:** the localised read edge is a candidate intervention site.

### 4. Closest prior work and novelty boundary
| Paper | What it shows | What E1 adds |
|---|---|---|
| Kudo et al. (Findings EACL 2026) | Written values drive later steps with recency; family-dependent | Source conflict; P channel; per-item weights; program traces |
| Bhupatiraju & Nyaupane 2609.27038 (ABSTRACT) | 76.9% of stated steps are load-bearing in Qwen3-4B | Splitting the non-load-bearing remainder into recompute vs pre-commitment |
| Zhu, Wang & Sui 2505.04955 (FULL) | 73.8% swaps propagate; failures are shortcut or reconstruction | Pretrained model, not a format-finetuned one; read-edge localisation |
| Jia & Mu 2609.25366 (ABSTRACT) | Bypass vs propagate tracks difficulty | Decomposing bypass |
| Cox et al. 2603.01437 (ABSTRACT) | Answers often pre-committed before CoT | Pre-commitment as a covariate per step |
| Kang et al. (submitted, COLM 2026) | Copy agreement; attention routing suppresses edited values | Redundancy dose-response on natural correct runs |

**Novelty boundary:** E1 is not new unless it delivers all three: (a) an independent source manipulation that splits "bypass"; (b) continuous per-item weights; (c) a localised read path.

### 5. Benchmarks and ground truth
- **Primary diagnostic:** D-GEN chains with controlled distance, copy count and difficulty; single-token values.
- **Flagship generality arm:** F-EXEC (CRUXEval / LiveCodeBench-exec / REval programs), parseable `line: var = value` traces; mechanistic subset limited to single-token values.
- **Ground truth:** executor values and dependency edges. Each target edge is a pair: write step w (value v, sources S) and consumer step c.
- **Collision rule:** f(v') must differ from f(v), from f(S') and from common single-slip answers. Otherwise copy and recompute make the same prediction and the item is dropped.
- **Item schema (per edge):** item id, source benchmark id, v, sources, consumer op, distance, copy count, difficulty (depth and operand size), thinking flag, token positions of write and read.

### 6. Models
- Qwen3-8B, thinking on and off (same weights).
- Second family for replication (X-5).
- Development on Qwen3-1.7B / 4B.

### 7. Design

#### 7.1 Units and selection
- **Unit:** a dependency edge on a correct natural run (the model wrote v correctly and later consumed it).
- **Runs:** generated once with vLLM and stored.
- **Mode comparison:** item-matched across modes. An edge enters the mode comparison only if both modes produced it correctly.

#### 7.2 Interventions (teacher-forced replay unless stated)
| Arm | Manipulation | Copy predicts | Recompute predicts | Pre-commitment predicts |
|---|---|---|---|---|
| W | Replace the written v with v' (same token length) | f(v') | f(v) | answer unchanged |
| S | Replace the source operands so they imply v'' (trace kept) | f(v) | f(v'') | answer unchanged |
| W+S | v' written, sources imply v'' | f(v') | f(v'') | unchanged |
| P | Transplant the pre-write activation state from a donor run with v' (positions before v is written) | depends on format (RQ1) | | |
| Block-W | Suppress attention from consumer to the written token | output degrades | unchanged | unchanged |
| Block-S | Suppress attention from consumer to source tokens | unchanged | degrades | unchanged |
| Copies | Insert or remove an extra written restatement of v (1, 2, 3 copies) | W weight rises | | |

- **On-policy arm:** resample from the prefix until the model itself writes v' (where reachable). This tests whether off-policy edit artefacts drive the results (Macar et al. 2025: off-policy edits give "no effect" 24.5 to 27.6% vs 11.4% on-policy).
- **Free-running arm:** continue generation after the W edit. Record whether the model repairs, follows or ignores the edit, using program checks.

#### 7.3 Measurements
- **Primary:** logit difference at the consumer's value token between the copy-, recompute- and unchanged-predicted values, per arm.
- **Per-item weights:** fit a three-component model (W, S, residual) to the four factorial cells. Report each weight with a bootstrap interval.
- **Covariates:**
  - pre-commitment probe score at the consumer step: a linear probe on the final-answer value, trained on a separate split (Cox-style);
  - no-CoT solvability of the item.
- **Robustness:** CoAx co-ablation of candidate backup heads on the read edge.

#### 7.4 Controls and baselines
- Random-token edit of equal length.
- Edit of a non-dependency value.
- Random-direction activation patch, norm-matched.
- Unrelated-item donor for P.
- Renaming (tests the lexical route).
- Position shift (tests the positional route).
- Perplexity of edited traces (plausibility match).
- Random-init model through the same pipeline (for any learned subspace).

### 8. Analysis plan
- **Estimands:**
  - the mean W, S and residual weights;
  - their dependence on distance, difficulty, copy count and mode.
- **Model:** mixed-effects regression of weight on moderators, with item random effects; item-clustered bootstrap.
- **Shape test:** is the per-item weight distribution unimodal (mixture) or bimodal (discrete strategies)? Use a dip test plus a two-component mixture fit. Pre-register this choice.
- **Multiple comparisons:** moderators are pre-declared. Exploratory layer and edge sweeps use FDR control.

**Falsification:**
- H1a fails if the difficulty × distance interaction is within a PI-set equivalence margin.
- H1b fails if, on hard steps, the residual is not associated with the pre-commitment probe beyond difficulty.
- H1c fails if mode differences sit within the equivalence margin.
- H1d fails if there is no monotone dose-response in copy count.

**Interpretation gates:**
- V1 passed.
- Kudo-style positive control passed.
- Replay fidelity above 99%.

### 9. Tooling
- vLLM (generation)
- nnsight (W/S/P patching, attention suppression)
- `parser/collision_rule.py`
- `interventions/coax.py`
- statsmodels
- Logit lens only to choose P sites on the discovery split.

### 10. Compute (INFERENCE)
- Generation: 2 to 4 h.
- Replay factorial: 4 cells plus 3 blocks plus copies, at about 2k tokens.
- **Total:** about 12 to 20 A100-hours (₹1,000 to 1,700). The F-EXEC arm adds the most.

### 11. Risks and alternative explanations
- **Edit detection:** the model notices an implausible edit and recomputes, which looks like recompute. Mitigations: the on-policy arm; plausibility matching; the free-running arm reports explicit corrections.
- **Format-induced copying:** a trace template may train copying. Mitigation: two prompt formats.
- **Distance confounded with position and length.** Mitigation: padding with neutral statements at fixed length.
- **Multi-token values in F-EXEC:** use the mechanistic subset only.
- **P arm null** (Dalton's internal interventions failed): pre-declared fallback to W/S plus blocking.

### 12. PI decisions
1. Merge with PROG-E1 and RQ1-E1 (X-1)?
2. Include the P arm, or keep it in RQ1-E1 only?
3. Equivalence margins and the shape-test choice.
4. Is the F-EXEC arm in the first run or a later generality run?

---

## RQ2-E2: Dependent Updates (Eager vs Lazy Computation of Running Values)

- **Status:** design for PI review. Nothing frozen.
- **Register (29 Nov, Proposed):** DEFER.
- **Novelty (27 Nov):** replacement updates are covered by Guo et al. 2609.38866 (near-full scoop). Dependent (computed) updates are potentially novel.
- **Cost:** one of the two cheapest RQ2 experiments (no CoT needed; short prompts).

### 1. Claim
If supported:
> "When a variable is updated by computing on its old value (x = x + 2; x = 3x), pretrained LMs compute each running value [eagerly at the update line / lazily when the query arrives / by associative composition of the update operations]. The choice depends on chain length and query position. This differs from replacement updates, where the old value persists and failures are selection errors."

If null (dependent updates behave exactly like replacement updates): "Guo et al.'s selection account extends to computed updates." This is a narrower but publishable confirmation.

### 2. Research question and hypotheses
**Question:** In a chain of dependent updates to one variable, when and where does each intermediate running value become causally available?

| ID | Hypothesis | Prediction |
|---|---|---|
| H2a | Lazy re-execution at the query for short chains, eager for long chains | Interchange at update lines transfers v_k only for long chains; for short chains, transfer happens only at the query position |
| H2b | Placing the query before the updates induces eager computation | Query-first items show transfer at update lines |
| H2c | Associative composition of operations (Li, Guo & Andreas) | Prefix-patching signature matches the associative pattern rather than the sequential one |

**Competing explanations:**
- **Eager:** each value is computed as its line is read; the old value persists (Guo's account, extended).
- **Lazy:** the chain is re-executed at the query (Tang's query-time aggregation, extended).
- **Associative composition** of the update operations.
- **Shortcut:** only the final operation is applied correctly.

### 3. How it serves RQ2
- **RQ2 part:** *update*. This is the only RQ2 experiment that directly tests how a value changes over steps.
- **Taxonomy IDs:**
  - S2 query-time aggregation;
  - S4 suppression;
  - S6 external memory (CoT arm);
  - K1 associative composition.
- **RQ1 link:** staleness (RQ1 O3/A2) and the format of the running value.
- **RQ3 link:** natural wrong running values are a clean source of propagation events.

### 4. Closest prior work
| Paper | What it covers | Gap |
|---|---|---|
| Guo et al. 2609.38866 (FULL partial) | Replacement updates; current value decodable; failure is selection; query placement varied (repair 93% vs 9%, App B.10 digest) | Updates that require computation |
| Tang et al. 2605.30233 (FULL) | Query-time aggregation; REMOVE suppression tag | Arithmetic updates |
| Oh & Demberg 2606.08644 (FULL) | Rebinding at readout for swaps | Chains of computed updates |
| Li, Guo & Andreas 2025 (FULL) | Associative composition for permutations | Pretrained models on arithmetic updates |
| Qiao et al. 2603.12271 (ABSTRACT) | Interference under many updates | Mechanism for computed updates |

### 5. Benchmarks and ground truth
- **D-GEN dependent-update chains:** `x = 3; ... x = x + 2; ... x = x * 3; ... print(x)`. Operations are drawn from {+k, -k, *k, mod m}, sized so all running values stay single-token on both tokenizers.
- **Replacement controls (Guo-style):** `x = 3; ... x = 5; ...`, length-matched.
- **Derived variants:**
  - DSR-Bench op sequences (counter and stack sizes as running values);
  - boxes with numeric attributes (Kim & Schuster / Tang format).
- **Dials:**
  - chain length k (2 to 8);
  - distractor count between updates;
  - query position (first or last);
  - number of variables (1 to 3);
  - operation mix.
- **Ground truth:** executor running value v_k after every update.

### 6. Models
- Qwen3-8B, thinking off for the core (no CoT, so the computation must happen inside forward passes).
- Thinking-on arm: is the running value written down, and does the read then follow E1's policy?
- Second family for replication.

### 7. Design

#### 7.1 Conditions
Factorial over:
- update type (dependent vs replacement);
- chain length;
- query position.

Behavioural gate first: per-length accuracy. The mechanistic analysis uses lengths where accuracy is above a PI-set floor.

#### 7.2 Interventions
1. **Line-level interchange:** at update line k, patch the residual stream (positions of the update tokens, layers L) from a donor item whose v_k differs. If the final answer follows f(patched v_k), the value was computed at line k (eager).
2. **Query-level interchange:** the same patch at the query position only. Transfer only here indicates lazy evaluation.
3. **Prefix patching signatures:** Li et al.'s method (patch prefixes of increasing length, measure restoration) to classify sequential vs associative vs parallel.
4. **Attention suppression:**
   - query → line k (does the query read the update line?);
   - query → earlier lines (is the old value read?).
5. **Old-value probe plus interchange:** is the superseded value still decodable (Guo) and still causally usable?

#### 7.3 Measurements
- **Timing profile:** for each k, the earliest (layer, position) with transfer above the random-direction control.
- **Classification per item:** eager / lazy / associative / unclear. The rules are pre-declared.
- **Old-value persistence:** decodability and causal use.

#### 7.4 Controls
- Random-direction patches.
- Random-position patches.
- Unrelated-donor patches.
- Single-token value check.
- Operation-balance check.
- Replacement-update arm as the known-result positive control (it should reproduce Guo's pattern).

### 8. Analysis plan
- **Estimand:** proportion of items with the eager signature, as a function of chain length × query position × update type.
- **Model:** mixed-effects logistic regression with item random effects.
- **Falsification:**
  - "Eager" fails if no interchange at update lines transfers v_k above the control, while query patches do.
  - "Lazy" fails if transfer at update lines is reliable.
  - "Different from replacement" fails if the classification distributions for dependent and replacement updates are equivalent within a PI-set margin.
- **Alternative check:** associative composition can look lazy under position patching. Use prefix-patching signatures to separate the two.

### 9. Tooling
- D-GEN dependent-update module.
- nnsight for interchange and suppression.
- `analysis/signatures.py` (Li et al. signature fitting).
- Probes (scikit-learn) only as localisers.

### 10. Compute (INFERENCE)
- Short prompts (under 300 tokens).
- Interchange over about 36 layers × a few positions per line × k lines.
- **Total:** about 6 to 10 A100-hours (₹500 to 850).

### 11. Risks and alternative explanations
- **Running values may not exist as discrete states.** The model may use heuristic magnitude codes (Lindsey; Nikankin), so interchange of an exact value fails. Mitigation: interchange donors that differ by one step; also measure graded transfer.
- **Tokenisation:** multiply chains grow quickly. Restrict values to single-token ranges.
- **Thinking-off accuracy may be too low** for long chains. Use the behavioural gate.

### 12. PI decisions
1. Range of chain lengths and the operation set.
2. Include boxes and DSR-Bench variants, or D-GEN only?
3. Rules for classifying an item as eager or lazy, and the equivalence margin.

---

## RQ2-E3: Execution Order Under Premise Permutation

- **Status:** design for PI review. Nothing frozen.
- **Register (29 Nov, Proposed):** DEFER.
- **Novelty (27 Nov):** potentially novel. No causal-timing study found; Zhong et al. 2601.17593 shows DAG structure is decodable, not when nodes are computed.
- **Requires** RQ2-V1 (timing method validated).

### 1. Claim
If supported:
> "With values and dependency graph held fixed and only premise order permuted, the time (layer and token) at which each intermediate is causally computed follows [dependency order / text order / query-driven order]. Writing a chain of thought changes the order to the written order."

If null: "Causal timing tracks text order regardless of dependencies," which means no internal scheduling beyond reading order.

### 2. Research question and hypotheses
**Question:** Does internal computation follow the dependency DAG, the textual order of premises, or the query (lazy, backward)?

| ID | Hypothesis | Prediction |
|---|---|---|
| H3a | Without CoT, pretrained models compute lazily at the query | Most nodes become causally available only at the query position, in dependency-depth order across layers |
| H3b | With CoT, execution follows the written order regardless of premise order | Timing matches the order in which the model writes steps |
| H3c | Eager dependency-ordered computation (buffered until operands appear) | Node timing equals max(position of last operand) plus a fixed layer offset, regardless of query position |

**Competing explanations:**
- eager in text order;
- eager in dependency order;
- lazy query-driven (Hong et al.'s "lazy reasoning");
- a mixture that depends on depth.

### 3. How it serves RQ2
- **RQ2 part:** *maintain and use* plus *control*: what is computed when, and what decides it.
- **Taxonomy IDs:**
  - K2 layer-serial;
  - K4 token-serial;
  - C5 query-driven order.
- **RQ1 link:** RQ1-E4 asks whether dependency structure is represented. E3 asks whether it governs computation order.
- **RQ3 link:** the blast radius of an error depends on order.

### 4. Closest prior work
| Paper | Covers | Gap |
|---|---|---|
| Zhong et al. 2601.17593 (ABSTRACT) | Node depth, distance and adjacency probe-decodable; steering fixes some errors | When each node is computed; causal timing |
| Hong et al. 2411.04105 (FULL) | Query-driven 13-head circuit, length-2 chains | Longer DAGs; permutation |
| Ye et al. Physics 2.1 (FULL partial) | Necessary variables decodable before the question (toy) | Pretrained models; causal |
| Chen et al. 2402.08939 (SECONDARY) | Premise order affects accuracy | Mechanism |
| Jiang 2606.00926 (ABSTRACT) | Readability layer differs from necessity layer | Motivates causal, not probe, timing |

### 5. Benchmarks and ground truth
- **D-GEN DAG programs** (iGSM-style; Ye et al. format re-generated):
  - 4 to 10 nodes, depth 2 to 5;
  - single-token values (mod-23 arithmetic as in iGSM, or small integers);
  - one queried node.
- **Permutations:** for each DAG, k permutations of premise order, chosen so that:
  - (i) some keep topological order;
  - (ii) some reverse it (operands appear after their consumer's definition);
  - (iii) some interleave distractors.
  The query goes first or last.
- **Derived variants:** PrOntoQA / PrOntoQA-OOD proofs (fictional ontologies); ProofWriter depth splits.
- **F-EXEC arm (generality):** reorder independent statements in real programs.
- **Ground truth:** full DAG, node values, and all valid topological orders (derivation rule 5).

### 6. Models
- Qwen3-8B, thinking off (core) and thinking on (H3b).
- Second family.

### 7. Design

#### 7.1 Interventions
1. **Per-node causal timing:** for each node n, interchange from a donor that differs only in n's value. Patch at each (layer, position) in a preregistered site family:
   - n's definition line;
   - n's operand lines;
   - the query position;
   - in CoT runs, the written step.

   **Timing(n)** = the earliest site where the final answer moves to f(donor n).
2. **Attention suppression:** query → each premise line (is the premise read at query time?).
3. **DAG probe baseline:** Zhong-style probes for node depth, for comparison only.

#### 7.2 Measurements
- Timing(n) in (layer, token) coordinates.
- Rank correlation of timing with:
  - (a) text order;
  - (b) dependency depth;
  - (c) distance to the query.

#### 7.3 Controls
- Random-direction patches.
- Random-site patches.
- Donor that differs in an irrelevant node.
- **Operand-availability constraint:** a node cannot be computed before its operands appear in the text. Permutations are designed so text order and dependency order disagree only where the operands are available.

### 8. Analysis plan
- **Estimand:** partial correlation of timing with dependency depth, controlling for text position (and the reverse).
- **Model:** mixed-effects with item and node random effects.
- **Falsification:**
  - "Dependency-ordered" fails if timing tracks text order with no dependency-depth effect beyond the margin.
  - "Lazy" fails if most nodes transfer at their definition lines.
- **V1 gate:** timing must recover known order in the testbed before interpretation.

### 9. Tooling
- D-GEN DAG and permutation module.
- nnsight.
- `analysis/timing_profiles.py`.
- Probes for the baseline.

### 10. Compute (INFERENCE)
- Many sites per item (nodes × positions × layers). A preregistered site family keeps this manageable.
- **Total:** about 10 to 16 A100-hours (₹850 to 1,350).

### 11. Risks and alternative explanations
- **Superposition of many nodes:** interchange of one node may move others. Use donors differing in exactly one node value along one path.
- **Unknown timing granularity:** a single forward pass may do everything at the query. In that case the layer axis carries all the information; report layer timing.
- **CoT order is chosen by the model.** In the CoT arm, the written order itself is the outcome. Analyse it as a dependent variable too.

### 12. PI decisions
1. DAG size range and value regime (mod-23 vs small integers).
2. Number of permutations per DAG.
3. Include PrOntoQA / ProofWriter arms in the first run?
4. Site family to preregister.

---

## RQ2-E4: Fixed-Operand Operation Swap (Per-Step Operation Selection)

- **Status:** design for PI review. Nothing frozen.
- **Register (29 Nov, Proposed):** DEFER.
- **Novelty (27 Nov):** potentially novel in the narrow form. Qu & Gomes 2609.17804 localise an "Operation Planning" stage but never swap the operation with fixed operands.
- **Cost:** one of the two cheapest RQ2 experiments.

### 1. Claim
If supported:
> "Inside multi-step computation, there is an interchangeable operation variable in mid layers. Swapping it while holding operands fixed makes the model execute the donor's operation (op'(a, b) instead of op(a, b)). The same variable transfers across steps of a trace, so it behaves like a reusable operation code rather than a token-bound operator identity."

If null: "Operation identity is fused with operands or bound to the operator token," which means no abstract operation variable exists.

### 2. Research question and hypotheses
**Question:** Is there a per-step operation variable that can be swapped independently of operands, and is it shared across steps?

| ID | Hypothesis | Prediction |
|---|---|---|
| H4a | An abstract operation variable exists in mid layers | Interchange at some site yields op'(a, b) above control |
| H4b | It is reusable across steps (task-vector-like) | Donor from step j transfers to step k of another trace |
| H4c (competitor) | Operation is token-bound | Swaps work only at the operator token position, not downstream; no cross-step transfer |
| H4d (competitor) | Operation is fused with operands (lookup) | No site yields op'(a, b); swaps produce neither answer |

### 3. How it serves RQ2
- **RQ2 part:** *transform* plus *control*. Which operation is applied, and what selects it.
- **Taxonomy IDs:**
  - C3 operation selection;
  - T1 heuristic ensembles;
  - T4 reused lookup features.
- **RQ1 link:** control state (RQ1 C1; function vectors).
- **RQ3 link:** wrong-operation errors are the "systematic" error class (programme D3).
- **RQ4 link:** an operation variable would be a steering target for systematic errors.

### 4. Closest prior work
| Paper | Covers | Gap |
|---|---|---|
| Qu & Gomes 2609.17804 (FULL partial, digest) | Operation Planning stage in a layer band; heads H+ / H-; ablating H+ drops accuracy to 0.06 vs random ≥ 0.98 | No fixed-operand swap; no cross-step reuse |
| Yang et al. 2505.14530 (FULL partial) | Subtask vectors transfer across tasks (mean strength 0.66 on Llama-3.1-8B) | Operand-fixed swap inside one trace |
| Hendel et al. 2310.15916 (FULL) | Task vectors for single-step ICL (80 to 90% retained) | Multi-step |
| Yugeswardeenoo et al. 2510.13908 (ABSTRACT) | Operator precedence linearly encoded; partial swap changes precedence | Operation identity itself |
| Lippl et al. 2510.15987 (FULL) | Primitive vectors change behaviour frequency | Computational-role swap |

### 5. Benchmarks and ground truth
- **D-GEN operator-swap pairs:** `a = 7; b = 3; c = a OP b; d = c + 2` with OP in {+, -, *, max, min, mod}.
  - Pairs differ only in OP, with the same token length.
  - Operands are chosen so that each OP gives a distinct single-token answer (collision rule).
- **Multi-step traces:** chains of 3 to 6 operations, with the swap at step k.
- **Derived arms:**
  - GSM-Symbolic templates with an operator change (Qu & Gomes's P1-style pairs as the anchor);
  - CLRS-Text steps with alternative operations where defined.
- **Ground truth:** executor.

### 6. Models
- Qwen3-8B, thinking off (core) and thinking on.
- Second family.
- **Anchor replication:** Qu & Gomes's layer band in the primary model, as a known-result positive control.

### 7. Design

#### 7.1 Interventions
1. **Site search on the discovery split:**
   - residual stream at the operator token and at the result position, across layers;
   - attention-head outputs in the Qu & Gomes band.
2. **Interchange:** patch from the donor (OP') into the recipient (OP).
   - **Success** = output equals OP'(a, b).
   - **Partial** = output moves toward OP'(a, b) in logit difference.
3. **DAS (pyvene), linear and low-rank only:** learn a subspace for "operation". Evaluate on held-out operands and held-out operator pairs.
4. **Cross-step transfer:** donor operation variable from step j of trace A into step k of trace B.
5. **Cross-format transfer:** donor from D-GEN into GSM-Symbolic-derived items.

#### 7.2 Measurements
- Interchange-intervention accuracy (IIA) for OP'(a, b).
- Logit difference.
- IIA versus subspace rank (capacity curve).
- Cross-step and cross-format IIA.

#### 7.3 Controls
- Random-init model (Sutter et al.).
- Random subspace of equal rank.
- **Lookup-table alternative causal model** aligned to the same sites: does it fit equally well?
- **Operand-swap control:** swap operands instead of the operation. The operation site should not move it.
- Held-out operands.

### 8. Analysis plan
- **Primary estimand:** IIA at the best confirmation-split site versus random-init and random-subspace controls.
- **Model:** item-clustered bootstrap CIs.
- **Falsification:**
  - H4a fails if IIA at every preregistered site is within the margin of the random-init control.
  - H4b fails if cross-step IIA is within the margin of zero while within-step IIA succeeds.
- **Disambiguation:** H4c (token-bound) is supported if success is confined to the operator-token position.

### 9. Tooling
- D-GEN operator module.
- nnsight (patching).
- pyvene (DAS).
- `controls/random_init_model.py`.
- circuit-tracer on Qwen3 PLTs for candidate features only (hypothesis generation).

### 10. Compute (INFERENCE)
- Short prompts; DAS training is light at low rank.
- **Total:** about 6 to 10 A100-hours (₹500 to 850).

### 11. Risks and alternative explanations
- **Collision:** two operations can give the same answer on some operands. Use the collision rule.
- **Digit tokenisation:** Qwen tokenises digits individually. Restrict to single-digit answers or define a multi-digit rule (MIB skipped arithmetic on Qwen and Gemma for this reason).
- **DAS vacuity:** keep maps linear and low-rank; report the capacity curve and the random-init baseline.
- **Steering style rather than computation** (the Lippl-type concern): measure the exact OP'(a, b) answer, not behaviour frequency.

### 12. PI decisions
1. Operation set and value regime.
2. Include DAS, or residual patching only?
3. Equivalence margins.
4. Replicate the Qu & Gomes anchor in the same run?

---

## RQ2-E5: Internal Depth vs Externalisation Point

- **Status:** design for PI review. Nothing frozen.
- **Register (29 Nov, Proposed):** **REJECT for now** (substantial overlap). Kept by PI decision (1 Dec) under the narrowed claim below. Decision X-6 asks whether to keep it after the cheaper experiments.
- **Novelty (27 Nov):** substantial overlap. The behavioural core is covered by Kurtulush 2608.09942 and Xu et al. 2604.06427. Only the per-item mechanistic link is open.

### 1. Claim
If supported (narrowed):
> "On tasks with controlled serial depth, the deepest intermediate a model computes causally inside one forward pass (thinking off) predicts, item by item, the first intermediate the same model writes down when thinking is on. Surface difficulty cues do not explain this beyond internal depth."

**Not claimed:** "models have a latent depth ceiling" (known) or "depth does not scale with difficulty" (known: Csordás; Hu et al.).

If null: "Externalisation is driven by surface difficulty or formatting habits, not by internal capacity."

### 2. Research question and hypotheses
**Question:** Does the model write down intermediates where its single-pass computation runs out?

| ID | Hypothesis | Prediction |
|---|---|---|
| H5a | Externalisation tracks internal depth | Per-item internal depth D_int predicts the first written intermediate index beyond surface cues |
| H5b (competitor) | Surface-cue driven | Prompt length and number of mentioned quantities predict externalisation as well as D_int does |
| H5c (competitor) | Habit driven | Thinking mode writes all intermediates regardless of depth |

### 3. How it serves RQ2
- **RQ2 part:** *maintain*, and the division of labour between depth and tokens. This is the dossier's core synthesis: serial depth seems to come from the token axis.
- **Taxonomy IDs:** K4 token-serial composition; depth allocation (C-family adaptive compute).
- **RQ1 link:** RQ1 O2 (division of labour between trace and activations); X3.
- **RQ3 link:** errors should appear where internal depth is exceeded.
- **RQ4 link:** latent-depth extension by training (Ashuach et al. 2611.31015).

### 4. Closest prior work
| Paper | Covers | Gap |
|---|---|---|
| Kurtulush 2608.09942 (ABSTRACT) | Preregistered; no-CoT accuracy falls with per-item serial depth; CoT flat | No mechanism; depth estimated, not controlled |
| Xu et al. 2604.06427 (ABSTRACT) | Controlled latent steps; ceiling about 5 (Qwen3-32B fine-tuned) to 7 (frontier, few-shot) | No per-item link to externalisation |
| Csordás et al. 2505.13898 (FULL); Hu et al. 2512.14064 (ABSTRACT) | No adaptive depth | Item-level |
| Yang et al. 2505.14530 (FULL partial) | Layer-wise subtask scheduling for two-step composites | Externalisation |
| Ashuach et al. 2611.31015 (ABSTRACT) | Auxiliary loss gives at least 5x deeper latent reasoning; computation finishes before CoT | Pretrained model without the auxiliary loss |

### 5. Benchmarks and ground truth
- **P-PATH:** path-finding with controlled latent steps (Xu et al. design re-generated); serial depth 1 to 8.
- **D-GEN DAGs** with exact serial depth (longest dependency path) decoupled from surface size:
  - **long but shallow:** many independent quantities, depth 2;
  - **short but deep:** few quantities, depth 6.
- **GSM-Symbolic arm:** known template depth (external validity).
- **Ground truth:** exact depth per item; intermediate values per node.

### 6. Models
- Qwen3-8B, thinking off and thinking on, same weights.
- Item-matched. Mode-dependent item failure is handled by analysing items correct in the relevant mode.
- Second family with a thinking toggle (Olmo 3 7B Think's no-think behaviour must be verified).

### 7. Design

#### 7.1 Measuring internal depth D_int (thinking off)
For each node at depth d, run an interchange from a donor that differs only in that node. D_int = the largest d at which the swap moves the final answer in the predicted way (computational-role evidence), using E3's timing machinery.

#### 7.2 Measuring the externalisation point (thinking on)
- Parse the trace and align it to executor nodes.
- E_idx = depth of the first intermediate written.
- Also record which intermediates are skipped (never written).
- **Filler arm:** thinking on with filler tokens only, to separate compute positions from content.

#### 7.3 Controls
- Surface covariates: prompt length; number of quantities; number of operations; lexical difficulty.
- Random-donor patches.
- Two prompt formats (to test the habit explanation).

### 8. Analysis plan
- **Estimand:** the partial association between D_int and E_idx, controlling for surface covariates.
- **Model:** mixed-effects ordinal regression with item random effects.
- **Falsification:**
  - H5a fails if adding D_int to a surface-only model does not improve held-out prediction of E_idx beyond a PI-set margin.
  - H5c is supported if E_idx is constant (always the first node).

### 9. Tooling
- P-PATH and D-GEN depth modules.
- vLLM (both modes).
- nnsight (interchange).
- `parser/value_alignment.py`.
- Mixed models.

### 10. Compute (INFERENCE)
- Item-matched generation in two modes, plus a filler arm.
- Interchange per node per item.
- **Total:** about 12 to 20 A100-hours (₹1,000 to 1,700).

### 11. Risks and alternative explanations
- **Formatting habit:** Qwen3 thinking mode may write everything. Then E_idx has no variance, the experiment is uninformative, and H5c holds trivially.
  - **Pilot gate:** check E_idx variance on 50 items before full compute.
- **D_int depends on the interchange method.** Requires V1-style validation of timing.
- **Overlap risk:** reviewers may see this as confirmatory of Kurtulush and Xu. The per-item mechanistic link must be the headline.

### 12. PI decisions
1. Keep, defer or drop after the E_idx-variance pilot (X-6).
2. Depth range and surface-decoupling design.
3. Second family with a usable thinking toggle.

---

## RQ2-E6: Composition Regime in Pretrained Reasoning Models (Associative, Serial or Shortcut)

- **Status:** design for PI review. Nothing frozen.
- **Register (29 Nov, Proposed):** DEFER.
- **Novelty (27 Nov):**
  - Factual multi-hop (D4) has substantial overlap: Liu 2601.03542; Biran 2406.12775; Shi 2611.01519.
  - Toy-to-pretrained transfer (D5) is unresolved after a light search.
  - **A second novelty pass is needed before freeze.**

### 1. Claim
If supported:
> "On procedural multi-step tasks (no memorised facts), pretrained reasoning models without CoT compose steps by [associative log-depth composition for state tracking / layer-serial chaining plus a parallel shortcut for arithmetic chains]. The per-instance mixture weights are measured with path interventions and matched-compute baselines."

**What it adds:** the first test of whether toy-model composition signatures (Li, Guo & Andreas; Saparov et al.) appear in pretrained reasoning models on procedural tasks, plus a corrected back-patching baseline.

### 2. Research question and hypotheses
**Question:** How do pretrained reasoning models chain repeated transformations inside forward passes?

| ID | Hypothesis | Prediction |
|---|---|---|
| H6a | State tracking (permutations) uses associative composition | Prefix-patching profile matches the associative (AA or PAA) signature, not the sequential one |
| H6b | Arithmetic chains use serial chaining plus a shortcut | Blocking the serial path leaves residual accuracy that blocking the shortcut path removes; both are needed for full accuracy |
| H6c | Back-patching gains are partly generic extra compute | Random-patch and matched-compute baselines recover part of the reported fix rate |

**Competing explanations:**
- K1 associative;
- K2 layer-serial;
- K3 parallel recall then extraction;
- shortcut only.

### 3. How it serves RQ2
- **RQ2 part:** *transform*, specifically repeated transformations (brief category A: repeated transformations; B: serial vs parallel).
- **Taxonomy IDs:** K1 to K3.
- **RQ1 link:** compressed formats (RQ1 M5: transition maps rather than states).
- **RQ3 link:** depth-exceeded failures.
- **RQ4 link:** curricula change which algorithm is learned (Li et al.: a parity curriculum converts AA to PAA).

### 4. Closest prior work
| Paper | Covers | Gap |
|---|---|---|
| Li, Guo & Andreas 2503.02854 (FULL) | AA / PAA signatures; Pythia-160M finetuned; natural-language variant unclear (App E) | Pretrained reasoning models |
| Saparov et al. 2412.04703 (FULL) | Path-merging in toys | Pretrained |
| Biran et al. 2406.12775 (FULL) | Back-patching fixes 32 to 66% with oracle layer choice; no random baseline seen | Matched baselines; procedural tasks |
| Liu et al. 2601.03542 (FULL) | Answer before bridge in 37 to 70% of instances | Procedural tasks without memorised shortcuts |
| Lindsey et al. 2025 (FULL sections) | Two-hop plus shortcut edge in parallel | Population estimates |
| Forner et al. 2606.18164 (FULL partial) | CoT state-tracking learning dynamics in a solvable toy model | Pretrained |

### 5. Benchmarks and ground truth
- **S-STATE:** permutation / S3 / S5 word problems (Li et al. format re-generated, natural-language realisation); boxes with moves; DSR-Bench queue and stack sequences.
- **D-GEN arithmetic chains:** k-step chains with shortcut-controlled items. An item is "shortcut-free" if the final answer cannot be produced by applying only the last operation, or by a memorised fact, to the first operand. This is checked by an executor-based collision test.
- **Ground truth:** prefix states after every step.

### 6. Models
- Qwen3-8B, thinking off.
- Second family.
- **Comparison point:** a Pythia-160M fine-tuned replication of Li et al., as the known-result positive control for the signature method.

### 7. Design

#### 7.1 Interventions
1. **Prefix patching signatures** (Li et al. §2.3): patch the residual stream from corrupted to clean over prefixes of increasing length at each layer. Fit the profile to the sequential, parallel, associative and parity-associative templates.
2. **Two-path block** (arithmetic chains):
   - block the serial path (attention edges from step k's result position to step k+1's consumer);
   - separately block the shortcut path (direct edges from operands to the answer position);
   - and both together.
3. **Back-patching with baselines:**
   - Biran's back-patch (later-layer state into an earlier layer);
   - a random-patch baseline (a donor from an unrelated item);
   - a matched-compute baseline (repeat the same layer's computation without new information, for example by patching the same-layer state).
   - Report the fix rate under oracle and under preregistered layer choice.

#### 7.2 Measurements
- Signature fit (likelihood of each template).
- Accuracy under each path-block cell.
- Back-patch fix rates relative to the baselines.

#### 7.3 Controls
- Random-init model.
- Random-site patches.
- Pythia replication as the positive control.
- Item-level shortcut test.

### 8. Analysis plan
- **Estimands:**
  - signature classification per task family;
  - per-instance serial vs shortcut weights from the 2 × 2 block (interaction term);
  - back-patch gain over baselines.
- **Model:** item-clustered bootstrap; preregistered templates.
- **Falsification:**
  - H6a fails if the profile matches the sequential template.
  - H6b fails if the block interaction is null.
  - H6c fails if the baselines recover none of the gain.

### 9. Tooling
- S-STATE and D-GEN modules.
- nnsight.
- `analysis/signatures.py`.
- Pythia replication script.

### 10. Compute (INFERENCE)
- Prefix patching over length × layer for about 30 to 100 token sequences.
- **Total:** about 8 to 14 A100-hours (₹670 to 1,200).

### 11. Risks and alternative explanations
- **Signatures are necessary, not sufficient** (Li et al.'s own caveat): other log-depth schemes can produce the same profile.
- **Natural-language realisations blur the signatures** (Li App E). Include a symbolic realisation arm.
- **Thinking off may be too inaccurate for long chains.** Use the behavioural gate.

### 12. PI decisions
1. Approve a second novelty pass on D5 before freeze.
2. Which task families: permutations only, or also boxes, DSR-Bench and arithmetic?
3. Include the Pythia positive-control replication?

---

## RQ2-E7: Control Components (Trajectory Influence vs Accuracy Necessity)

- **Status:** design for PI review. Nothing frozen.
- **Register (29 Nov, Proposed):** **REJECT** (replication only). Kept by PI decision (1 Dec) under the narrowed claim below (X-6).
- **Novelty (27 Nov):** localisation is likely established; the dissociation has substantial overlap.
- **Cost:** the most expensive RQ2 experiment (resampling).

### 1. Claim
If supported:
> "Components reported to control verification, backtracking and stopping in reasoning models change the reasoning trajectory far more than they change correctness. Their effect on accuracy is confined to [hard items / none]."

This is measured as two separate estimands on the same items and components.

**The contribution is the dissociation with item-level controls, replicated on components localised by others.** Localisation itself is not claimed.

### 2. Research question and hypotheses
**Question:** When a control component is removed or steered, does correctness change, or only the trajectory?

| ID | Hypothesis | Prediction |
|---|---|---|
| H7a | Control components are trajectory-dominant | Large Δtrajectory, Δaccuracy within the margin on easy and medium items |
| H7b | Accuracy necessity is difficulty-dependent | Δaccuracy is non-zero only on hard items (consistent with Jia & Mu's difficulty effect) |
| H7c (competitor) | Components are load-bearing | Δaccuracy scales with Δtrajectory |

### 3. How it serves RQ2
- **RQ2 part:** *control and routing*: what decides what is computed next.
- **Taxonomy IDs:** C4 behaviour scheduling; C8 stop/continue.
- **RQ3 link:** verification and detection versus correction.
- **RQ4 link:** whether steering control components can improve reliability (the programme's "models that catch and fix their own mistakes").

### 4. Closest prior work (components to replicate)
| Paper | Component | Model |
|---|---|---|
| Venhoff et al. 2506.18167 (FULL) | Backtracking, uncertainty and example-testing steering vectors | R1-Distill Qwen-1.5B/14B, Llama-8B |
| Venhoff, Arcuschin et al. 2510.07364 (FULL) | Behaviour timing; bias-only 76.8 vs full 84.4 on MATH500 | Qwen2.5-32B base vs QwQ-32B |
| Lee et al. 2504.14379 (ABSTRACT) | About three previous-token heads disable self-verification | CountDown R1-style model |
| Scalena et al. 2606.13603 (ABSTRACT) | Commitment boundary well before trace end | Reasoning models |
| Zhao et al. 2510.24941 (ABSTRACT) | Decorative steps (True Thinking Score) | Several |
| Koh et al. 2609.03633 (FULL) | Injected end-of-thinking regenerated up to 33.9%; attention bias reduces it | R1 distills, Qwen3-14B, QwQ-32B |
| Zulaika et al. (ICML 2026; ID unverified) | "Backtracking decorative" | **Do not cite beyond the abstract** |

### 5. Benchmarks and ground truth
- **C-SEARCH:**
  - Countdown (Stream of Search generator; solver-verified expressions);
  - ZebraLogic (SAT-solver-verified grids; logged propagation);
  - MATH-500 (named split) as the external arm, same as Venhoff and Bogdan.
- **Difficulty strata:** Countdown operand count and target distance; Zebra grid size; MATH level.
- **Ground truth:** final answers by solver or program check.
- **Trajectory annotation:** rule-based detectors for backtrack, verify and stop events (keywords plus structural checks: re-computation of an earlier expression; explicit check of a candidate). **No LLM labels** (programme rule). Detector precision is audited by the PI on a sample.

### 6. Models
- **Replication models** must match the source papers: R1-Distill-Qwen-14B and/or R1-Distill-Llama-8B (Venhoff; Bogdan).
- **Primary RC model arm:** Qwen3-8B thinking on, with components re-localised using the same published method.

### 7. Design

#### 7.1 Components and interventions
1. **Replicate localisation:** reproduce each source paper's vector or heads with its method. This is the positive control: the published Δtrajectory must reproduce.
2. **Interventions per component:**
   - ablation (mean and resample, two types);
   - steering at ±α (dose-response);
   - for stop: an attention bias on the end-of-thinking token (Koh).
3. **On-policy resampling:** n rollouts per item per condition from fixed prefixes (n to be set by power simulation).
4. **Trajectory-matched comparison:** compare accuracy on rollouts with equal trace length (within ±10%) across conditions. This isolates accuracy effects not explained by length.

#### 7.2 Measurements (two estimands, kept separate)
- **Δaccuracy:** pass@1 difference, item-clustered.
- **Δtrajectory:** change in backtrack / verify / stop event rates and in trace length.
- **Ratio and stratified effects** by difficulty.

#### 7.3 Controls
- Random direction (norm-matched).
- Random heads (layer-matched).
- Prompt-only baseline ("double-check your work").
- Compute-matched sampling baseline (self-consistency at equal tokens).

### 8. Analysis plan
- **Model:** mixed-effects for Δaccuracy and Δtrajectory jointly, with item random effects; difficulty × condition interaction.
- **Falsification:**
  - H7a fails if Δaccuracy is outside the equivalence margin on easy and medium items.
  - H7b fails if the difficulty interaction is null.
  - H7c is supported if Δaccuracy tracks Δtrajectory across doses.
- **Replication gate:** if a source paper's Δtrajectory does not reproduce, that component is reported as a failed replication and excluded from the dissociation.

### 9. Tooling
- vLLM with steering hooks (or HF generate with nnsight for interventions).
- Rule-based event detectors.
- `interventions/steer.py`, `attn_block.py`.
- Mixed models.

### 10. Compute (INFERENCE)
- Resampling dominates: items × conditions × rollouts × long traces.
- **Total:** about 20 to 35 A100-hours (₹1,700 to 2,950), even at reduced scale (14B models, capped trace length).
- **This is the largest single cost in RQ2.**

### 11. Risks and alternative explanations
- **Event-detector validity:** keyword detectors may miss implicit verification. Audit precision and recall on a PI-annotated sample.
- **Off-manifold steering** produces generic degradation. Use random-direction controls and dose-response.
- **Pre-emption:** Scalena, Zhao and Zulaika already argue "decorative". The defence is the controlled two-estimand design on replicated components with difficulty strata.

### 12. PI decisions
1. Keep after the cheaper experiments, or defer (X-6)?
2. Replication model(s): R1-Distill-Qwen-14B, R1-Distill-Llama-8B, or both?
3. Which components: steering vectors only, or also verification heads (Lee)?
4. Rollout count (after power simulation) and trace-length cap.

---

## RQ2-E8: Tool-Result Integration (Compute vs Delegate)

- **Status:** design for PI review. Nothing frozen.
- **Register (29 Nov, Proposed):** DEFER.
- **Novelty (27 Nov):** potentially novel for the integration mechanism. The call gate is covered (Gong 2610.09624; Cheng et al. 2605.14038); conflicts are covered only behaviourally (Cheng et al. 2601.09760).
- **Extends** RQ2-E1's design. **Requires** RQ2-V1.

### 1. Claim
If supported:
> "When a tool returns a value, the next step's dependence splits between the tool output (copy), the model's internal pre-call estimate, and recomputation from the operands. The weights shift with how strongly the tool output conflicts with an internal estimate that we can decode and causally verify."

If null: "Tool outputs are copied regardless of the internal state" (pure delegation).

### 2. Research question and hypotheses
**Question:** Does the model hold an internal estimate before calling a tool? When the tool returns, does the next step copy, reconcile or ignore the result?

| ID | Hypothesis | Prediction |
|---|---|---|
| H8a | An internal estimate exists before the call | A pre-call probe decodes the answer above control, and interchanging that state changes post-call behaviour when the tool result is ambiguous |
| H8b | Integration is conflict-sensitive | Copy weight on the tool output falls as conflict with the internal estimate grows (dose-response over the tool-error magnitude) |
| H8c (competitor) | Pure copy | The tool output is followed regardless of conflict |

### 3. How it serves RQ2
- **RQ2 part:** *use* and *control* in tool-assisted reasoning (brief category F).
- **Taxonomy IDs:**
  - C6 delegation gate;
  - R1/R2 applied to tool outputs (the tool output plays the role of the written value).
- **RQ3 link:** tool-memory conflicts as error sources.
- **RQ4 link:** tool-trust calibration as a reliability fix.

### 4. Closest prior work
| Paper | Covers | Gap |
|---|---|---|
| Gong et al. 2610.09624 (FULL) | Call gate in Qwen3-8B: a layer-24 vector flips calls on minimal pairs; removal suppresses 36.7% on τ²-Bench | Integration of the returned value |
| Cheng et al. 2605.14038 (ABSTRACT) | Tool-need belief and call action decodable, nearly orthogonal | Post-call use |
| Cheng et al. 2601.09760 (ABSTRACT) | Tool-memory conflicts, behavioural | Mechanism |
| "When to Trust Tools?" 2604.08281 (SECONDARY, not opened) | Tool trust calibration in math | **Must be read before freeze** |

### 5. Benchmarks and ground truth
- **T-TOOL:** D-GEN and F-EXEC items that need one arithmetic or evaluation step, solved with a calculator or Python tool in Qwen3's native tool-call format.
- **Tool-output manipulation:**
  - correct output;
  - output off by a small error;
  - output off by a large error;
  - output of the wrong type.
  All manipulated outputs come from a controlled tool stub.
- **Ground truth:** executor (the true value) and the injected tool value, both known.
- **Collision rule** as in E1.

### 6. Models
- Qwen3-8B (native tool calling; the same model as Gong et al., so their gate can be reused as a site anchor).
- Second family with tool calling.

### 7. Design

#### 7.1 Interventions
1. **Tool-output factorial** (E1's W × S analogue):
   - tool value T edited or not;
   - operands S edited or not, so that copy, recompute and pre-call-estimate predictions differ.
2. **Pre-call state interchange:** transplant the residual state at the call position from a donor whose operands imply a different value (P-channel analogue).
3. **Read-edge blocking:** suppress attention from the post-call consumer to the tool-output tokens vs to the operand tokens.
4. **Conflict dose:** sweep the tool-error magnitude.

#### 7.2 Measurements
- Per-item weights on the tool output, the pre-call estimate and the operands.
- Probability that the model explicitly flags the tool output (program-checked from the trace).
- Pre-call probe accuracy (a localiser only).

#### 7.3 Controls
- Random-token tool output.
- Unrelated-donor transplant.
- Random-direction patch.
- No-tool baseline (the same item solved without a tool).
- Gong et al.'s call vector, replicated as a positive control for site access.

### 8. Analysis plan
- **Model:** mixed-effects regression of copy weight on conflict magnitude, with item random effects.
- **Falsification:**
  - H8b fails if the slope is within the margin.
  - H8a fails if the pre-call interchange has no effect above control when the tool output is ambiguous.
- **Gates:** V1 passed; E1's pipeline validated on the same model.

### 9. Tooling
- T-TOOL scaffold (tool stub, native chat template with tool calls).
- vLLM.
- nnsight.
- E1's `interventions/` and `parser/` modules reused.

### 10. Compute (INFERENCE)
- **Total:** about 8 to 12 A100-hours (₹670 to 1,000), assuming E1's code is reused.

### 11. Risks and alternative explanations
- **Tool-call format artefacts:** fixed templates may train copying. Vary the scaffold.
- **Implausible tool errors:** a wildly wrong output may trigger rejection for surface reasons. Use the dose sweep with plausibility matching.
- **Scope:** single-call tasks only. Multi-call agent trajectories are out of scope (Gong's 36.7% attenuation on τ²-Bench warns about transfer).

### 12. PI decisions
1. Run after E1 as an extension, or in parallel?
2. Tool types: calculator only, or Python execution too?
3. Read 2604.08281 before freeze (recommended).
