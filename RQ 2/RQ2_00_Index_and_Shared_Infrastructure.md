# RC Programme, RQ2 Experimental Designs: Index and Shared Infrastructure

- **Date:** 1 December 2026
- **PI:** Adya Srivastava
- **PI decision recorded (1 Dec 2026):** go ahead with **all** RQ2 candidate experiments (E1 to E8 and validation step V1) into full experimental design. See `RC_RQ2_PI_Decision_Log.md`.
- **What this does not do:** it does not freeze any hypothesis, threshold, sample size, benchmark, model or preregistration. No compute is spent and no repository is touched. Every design element below is **[Proposal]** unless marked otherwise.
- **RQ2 (fixed wording, 29 Nov):** "How do language models transform, update, maintain, and use computational information during multi-step reasoning?"
- **Sources:** RQ2 Landscape and Evidence Ledger (27 Nov); Programme Synthesis and Decision Register (29 Nov); RQ1 Experimental Design (29 Nov); RQ1 PI Decision Log (30 Nov).
- **Skills used:** Experimental Designer (structure of every design: estimand, units, controls, analysis, falsification, PI checklist) and Adversarial Reviewer (the "risks and alternative explanations" section of each document). Both were loaded in this conversation on 27 Nov. No new literature search was run for these designs; all citations come from the 27 Nov dossier and the 29 Nov synthesis, with their read labels.

---

## 1. Naming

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

## 2. How the experiments cover RQ2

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

## 3. Register status and overlaps (stated openly)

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

## 4. Shared infrastructure

All RQ2 experiments run on one infrastructure, shared with RQ1 (Study A/B) and PROG-E0 to E4. This follows the RQ1 design's recommended architecture and DR-06/DR-07 (Proposed).

### 4.1 Task environments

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

### 4.2 Models (all Proposed; DR-05 unresolved)

| Role | Candidate | Why |
|---|---|---|
| Primary | **Qwen3-8B** | Dense; thinking on/off on the same weights; used by Gong 2026 and Liu & Honavar 2026; circuit-tracer PLTs exist for Qwen-3 0.6B to 14B (SECONDARY); comparable with Kudo and Bhupatiraju & Nyaupane |
| Development only | Qwen3-1.7B / Qwen3-4B | Code validation; never reported as evidence |
| Second family (mandatory for core claims) | Olmo 3 7B Think, or Llama-3.1-8B-Instruct as fallback | Kudo shows written-value dependence is family-dependent |
| E7 only | DeepSeek-R1-Distill-Qwen-14B / -Llama-8B | Where Venhoff et al. and Thought Anchors localised components; replication must use the same models |
| Scale check (later) | Qwen3-14B | Only after a core result; 14B with backward passes is tight on 40 GB |

**Open conflict:** the 25 Nov model report recommends Qwen3.5-9B (hybrid); the synthesis recommends Qwen3-8B. Hybrid recurrent-state interventions are prefill-only in current tooling. This is your call (DR-05).

### 4.3 Tooling (DR-16, Proposed)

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

### 4.4 Gates every experiment inherits
1. **Compatibility gate** (25 Nov report §4.3): parity with reference outputs, identity patch, replay fidelity above 99%, hooks during generation.
2. **RQ2-V1 validation** for token-axis claims (E1, E3, E8).
3. **Known-result positive control** (DR-17): Kudo-style written-value dominance on D-GEN in the primary model.
4. **Behavioural gate:** per-step accuracy measured before any mechanistic run.
5. **Yield pilot:** generation only; sets sample sizes by simulation.

### 4.5 Shared evidence standard (DR-08, Proposed)
- A "transformation" claim needs **computational-role evidence**: a constrained (linear, low-rank) interchange whose output follows a specific non-identity function across many counterfactual values.
- Every learned subspace is compared against a random-init model and a random subspace.
- Every null needs a passing positive control and an equivalence bound.
- **Unit of analysis:** the item. Prompts and samples are clustered within items.
- **Sites:** chosen on a discovery split and tested on a disjoint confirmation split.
- **Ablations:** at least two types are reported, with direct and total effects.
- **Generality:** replication on a second family before any general claim.

---

## 5. Build order and dependencies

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

## 6. Compute budget (all INFERENCE; no measurements)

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

## 7. Cross-experiment decisions for the PI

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
