# RC Programme, RQ3: Experiment Registry, Index and Shared Infrastructure

- **Date:** 1 December 2026
- **PI:** Adya Srivastava
- **Status:** design documents for PI review.
  - PI decision RQ3-PI-01 (1 Dec 2026) keeps all nine RQ3 experiments in the registry and asks for a design document for each.
  - **No experiment is prioritised, frozen, scheduled or run by this decision.**
  - No hypothesis, threshold, sample size, benchmark, model or preregistration is frozen. No compute spent. No repository touched.
- **RQ3 (fixed wording, 29 Nov):** "How do computational errors arise, persist, and propagate, and under what conditions are they detected, corrected, bypassed, or recovered from?"
- **Skills used:** Experimental Designer, loaded and followed for every protocol (its 11-section format). Novelty Auditor and Adversarial Reviewer were not run in this pass; see Section 8.
- **Sources:**
  - `RC_RQ3_Failure_Recovery_Dossier_2026-11-27` (taxonomy, evidence, candidate experiments)
  - `RC_Programme_Synthesis_and_Decision_Register_2026-11-29` (DR-01 to DR-20; Nguyen et al. and Kang et al. full reads; F-EXEC and D-GEN proposals)
  - `RC_RQ1_Experimental_Design_2026-11-29` (S/P/W/C notation, D-GEN, F-EXEC, control standards)
  - `RC_Model_Selection_Report_2026-11-25`

---

## 1. The nine experiments at a glance

| ID | Title | One-line question | RQ3 clause it serves | Role |
|---|---|---|---|---|
| **X3-0** | Instrument validation | Can our intervention panel tell propagation, repair, bypass, recomputation, reconstruction and accident apart when we know the answer by construction? | All (measurement validity) | Gate for X3-1 to X3-8 |
| **X3-1** | Recovery anatomy on natural errors | When a model goes on correctly after its own wrong intermediate value, what actually happened inside, and does disagreement between redundant evidence trigger it? | *persist, propagate, corrected, bypassed, recovered* | Core |
| **X3-2** | Natural vs injected errors | Do errors we insert behave like errors the model makes itself? | *arise* (validity of the error source) | Core (validity) |
| **X3-3** | Origin census | Is a natural error usually "right value present but not selected" or "right value never computed"? | *arise* | Extension |
| **X3-4** | Detection-gating reconciliation | Why do error signals the model clearly has usually fail to trigger a fix, and when do they succeed? | *detected, corrected* | Extension |
| **X3-5** | Origin type and fate | Does the kind of error (slip, wrong operand, stale value) decide whether it spreads or gets fixed? | *arise → propagate / recovered* | Extension |
| **X3-6** | Propagation geometry | How do dependency structure, distance and fan-out shape how far an error spreads, and how is the wrong value carried? | *persist, propagate* | Extension |
| **X3-7** | Self-conditioning dissected | Why do errors already in the context cause more errors: corrupted state, imitation, or commitment? | *propagate* (to non-dependent steps) | Extension |
| **X3-8** | Post-training and recovery | Does reasoning post-training (SFT vs RLVR) change *how* models respond to their own errors? | *conditions* under which errors are recovered | Extension |

### 1.1 Mapping to earlier programme names

To avoid ID clashes:
- RQ1 uses E1 to E6.
- The 29 Nov synthesis uses PROG-E0 to PROG-E5.
- RQ3 uses X3-0 to X3-8.

| RQ3 ID | Same as / overlaps | 29 Nov register position | Open conflict for PI |
|---|---|---|---|
| X3-0 | PROG-E0 positive-control gate (E0-PC); 25 Nov E0 | Pursue (infrastructure) | None |
| X3-1 | PROG-E2 (natural-error anatomy + consistency-gating, DR-03, DR-10) **and** PROG-E3 (predictive bridge, DR-11), merged here as Part B | Pursue (headline) | None |
| X3-2 | PROG-E4 (DR-09) | Pursue (component of Paper A) | None |
| X3-3 | Register: "origin census → MODIFY: one attribute measured inside E2" | Modify | **Yes.** RQ3-PI-01 keeps it as a standalone design. Proposal: run its cheap arm inside X3-1 and its full arm standalone |
| X3-4 | Register DR-15: detection-gating reconciliation **deferred** | Defer | **Yes.** Kept by RQ3-PI-01 |
| X3-5 | Register DR-15: origin type predicts fate **deferred** (thin cells) | Defer | **Yes** |
| X3-6 | Register: propagation geometry → MODIFY (moderator inside E2) | Modify | **Yes.** Same pattern as X3-3 |
| X3-7 | Register DR-15: self-conditioning **deferred** | Defer | **Yes** |
| X3-8 | Register: Paper C (stage checkpoints) **deferred** | Defer | **Yes** |

These conflicts are recorded in `RC_RQ3_PI_Decision_Log.md`. I have not resolved them. RQ3-PI-01 keeps every experiment designed; *when* each one runs is a separate later decision.

### 1.2 Dependency graph

```
              X3-0 Instrument validation (gate)
                          |
        +-----------------+------------------+
        |                 |                  |
     X3-1 Core         X3-2 Validity     (behavioural parts of X3-6, X3-7
   anatomy + bridge   natural vs injected  can start after the yield pilot)
        |                 |
   +----+------+----------+------+
   |           |          |      |
 X3-3        X3-4       X3-5   X3-6 (mechanistic arm)
 origin      gating     type    geometry
   |
   +--> X3-8 (runs the X3-1 battery across checkpoints)

 X3-7 self-conditioning: mostly independent (behavioural first)
```

- **Hard prerequisites:** the X3-0 gate and the model compatibility gate (25 Nov §4.3) before any mechanistic claim in any experiment.
- **X3-1 is the source of natural-error events** for X3-2, X3-3, X3-4, X3-5 and X3-6. Harvesting once and reusing the events is the main cost saving.

---

## 2. Shared vocabulary (used in every document)

### 2.1 Positions (from the RQ1 design, unchanged)

```
Prompt (source)            Model's written trace                     Consumer
a = 7                      c = 7 + 12 = 19   d = 19 * 2 = 38          "d =" ...
b = 12                         ^      ^  ^        ^
c = a + b                      |      |  |        consumer position C
d = c * 2                      |      |  written value position W
                               |      pre-write position P (last token before "19")
                               source tokens S
```

- **v:** the correct value of a node (from the executor).
- **v′:** the wrong value the model wrote (natural) or that we inserted (injected).
- **v″:** a different wrong value, used for specificity swaps.
- **f(·):** the executor's downstream function. f(v) is the correct downstream value; f(v′) is the value implied by following the error.
- **Event:** one wrong intermediate value v′ ≠ v at node k in one sampled trace, with at least one later step that depends on node k (the "dependency edge", 25 Nov).

### 2.2 Response types (from the RQ3 dossier §3.6)

| Code | Response | Program-only label (behaviour) | Intervention signature (internals) |
|---|---|---|---|
| R1 | Propagation | Downstream value = f(v′) | Downstream tracks v′ under v′→v″ swaps |
| R2 | Repair | Downstream = f(v) after v′ was written | Blocking the read edge C→W removes recovery; v′→v″ swap leaves the outcome correct |
| R3 | Bypass | Downstream = f(v), no restatement | Blocking C→W, v′→v″ swap and source counterfactual: all no effect on routing to W |
| R4 | Recomputation from source | Downstream = f(v) | Output tracks a counterfactual source with the trace teacher-forced |
| R5 | Reconstruction (re-copy) | Downstream = f(v), and an earlier correct copy of v exists | Blocking attention to the earlier copy removes recovery |
| R6 | Accident | Final answer correct, some downstream emitted value wrong | Not reproduced under resampling; v′→v″ changes the outcome |
| R7 | Detected, not corrected | R1 or partial, with an error signal present | Probe or verbal flag present |
| R8 | Fake correction | Verbal correction, value still wrong | Verbal marker, wrong value |
| P-latent | Latent carry of v | Downstream = f(v) | P transplant from a v′ run removes recovery (P carries v) |

**Behavioural labels vs mechanistic labels.**
- The program can label R1, R6 and R8 from the trace alone.
- It **cannot** separate R2, R3, R4, R5 and P-latent; all of them look like "downstream = f(v)".
- Those need the intervention panel. This is the whole point of X3-0 and X3-1.

---

## 3. Benchmarks and task families (what we must build)

All three are proposals that inherit DR-06 and DR-07 from the 29 Nov register (Proposed, not approved).

### B-DGEN: D-GEN-RQ3 (controlled procedural chains)
- **Derived from:**
  - Kudo et al. (Findings EACL 2026) assignment chains: `v = d`, `v = d ± v`, single-digit values, distractors.
  - Panda et al. 2605.00817 procedures: look-back k, length.
- **RQ3 additions on top of the RQ1 D-GEN:**
  1. **Dependency graph export:** for every node, its parents, children, depth to answer and fan-out.
  2. **Redundancy dial:** 0, 1 or 2 extra independent restatements of a value (written copy, restated source line, a parallel derivation). Needed for consistency-gating (X3-1).
  3. **Error-type planting** for X3-5:
     - operand-selection traps (two similarly named variables);
     - stale-value traps (reassignment);
     - operation slips (harder operations, carries).
  4. **Difficulty dial:** chain length, operand size, look-back distance, distractor count. Target step-error rate 20 to 40% (25 Nov proposal).
  5. **Collision rule** (G5).
  6. **Trace format** `name = expr = value` per line, so emitted values parse 1:1 to nodes.
  7. **Value regime:** single-digit core (mod 10) for mechanistic work; a multi-digit tier with a stated last-digit rule.
- **Ground truth:** deterministic interpreter, plus an independent second implementation on a sample.

### B-FEXEC: F-EXEC-RQ3 (traced Python execution)
- **Derived from:** CRUXEval (800 short functions), the LiveCodeBench execution split (date-split), and REval programs.
- **Ground truth:** `sys.settrace` records every local after every executed line; a second tracer checks a sample.
- **RQ3 additions:**
  - **Line-level trace format:** `line N: x = value`.
  - **Input re-sampling:** fresh inputs per evaluation, outputs re-executed (contamination control).
  - **Counterfactual inputs:** pairs that change exactly one intermediate value on a known dependency path.
  - **Mechanistic subset:** programs whose traced values are small ints or bools.
  - **Behavioural tier:** everything else.
- **Role:** generalisation of D-GEN findings to real code. CoRE (Findings ACL 2026) reports large output-vs-process gaps in frontier models, so natural intermediate errors should be plentiful. **8B yield is unmeasured.**

### B-ANCHOR: positive-control anchors (reused, not built)
- Kang et al. copy-agreement edit (re-implemented on D-GEN): the injected-error replication target.
- Kim & Schuster boxes / Tang et al. boxes (code released): state-update errors.
- CICM (Guo et al.): stale-binding origin type.
- Sinha et al. retrieve-then-compose task (re-implemented): self-conditioning anchor for X3-7.

### Not used as primary
- GSM8K, MATH, ProcessBench, PRM800K, BIG-Bench Mistake, CHAINED. Reason: no executor, contamination, or LLM-derived labels.
- They can serve as external sanity checks only.

---

## 4. Shared tools and code to build (G1 to G14)

All are proposals. Cursor writes the code; the PI audits parsers (sole annotator); LLMs may only act as bug-finders (programme rule).

| ID | Module | What it does | Key requirements | Used by |
|---|---|---|---|---|
| **G1** | `dgen_rq3` generator | Builds D-GEN-RQ3 items with all dials and a dependency graph | Seeds; versioned; derivation note citing Kudo and Panda | All |
| **G2** | `fexec` tracer | Ingests CRUXEval / LiveCodeBench / REval programs; re-samples inputs; `sys.settrace` tracing; second tracer | Agreement check; timeout and side-effect sandbox | X3-0, X3-1, X3-2, X3-3, X3-6 |
| **G3** | `executor.counterfactual` | Given (node k, value v′), recomputes every downstream value f(v′) and the implied final answer | Works for D-GEN and F-EXEC graphs | All |
| **G4** | `trace_parser` + aligner | Parses model output into (node, value) pairs; aligns to graph nodes; flags parse failures | Deterministic; parse-failure rate audited by PI on a sample | All |
| **G5** | `collision` checker | Accepts an event only if f(v′) ≠ f(v), and f(v′) ≠ answers from any single common slip (off-by-one, operator swap) elsewhere in the chain | Pre-declared slip list | All |
| **G6** | `outcome_classifier` | Program-only behavioural label: R1, R6, R8, "recovered (R2 to R5, P-latent undetermined)", other-new-error | No LLM; versioned rules | All |
| **G7** | `harvester` | vLLM sampling (k samples per item); extracts natural events; logs no-CoT solvability per item | Item-level bookkeeping; thinking on/off; trace length cap | X3-1 to X3-6, X3-8 |
| **G8** | `injector` | Text-level injection: (a) arbitrary v′ (Kang/Yee style); (b) likelihood-matched v′ from the model's own top-k at that position. Activation-level injection: patch W from a donor run | Logs the injected token's log-probability | X3-0, X3-2, X3-6, X3-7 |
| **G9** | `panel` (nnsight + torch hooks) | The intervention panel. **(i)** residual patching at S, P, W, C with layer ranges; **(ii)** v′→v″ swap at W; **(iii)** read-edge blocking C→W by resample-based attention suppression; **(iv)** blocking attention to earlier copies; **(v)** source counterfactual with the trace teacher-forced; **(vi)** P transplant; **(vii)** path patching on candidate heads; **(viii)** conditional co-ablation | Random-direction, random-site and unrelated-donor controls built in; off-manifold distance logged | X3-0, X3-1, X3-3, X3-4, X3-5, X3-6, X3-8 |
| **G10** | `resampler` | N free-running continuations from a fixed prefix; program-checked outcomes | Fixed N and seeds | X3-1 (bridge, R6 check), X3-2, X3-6 |
| **G11** | `probes` | Step-correctness probe at W and C; Nguyen-style final-step probe; trace-level last-token probe; control tasks (Hewitt & Liang); text-only baseline (Villuri) | Trained on discovery split only | X3-1 (bridge), X3-3, X3-4 |
| **G12** | `gate` | Model compatibility checks (parity, identity patch, replay fidelity > 99%, hooks during generation) | 25 Nov §4.3 | All |
| **G13** | `stats` | Item-clustered bootstrap; mixed-effects logistic / multinomial; TOST equivalence; max-statistic permutation / FDR; power simulation from pilot data | Item = unit of analysis | All |
| **G14** | `registry` | Logs commit, config, model hash, dataset hash, seeds, decoding params, environment, exclusions, deviations | Required for every run | All |

### 4.1 Third-party tools (no build, version-pinned)
- **PyTorch forward hooks:** the ground-truth path.
- **nnsight:** patching and attention interventions.
- **pyvene:** DAS, only where needed.
- **vLLM:** generation.
- **Hugging Face Transformers:** replay.
- **Not core:** SAELens and TransformerLens. These are the 29 Nov proposals (DR-16).

### 4.2 Which experiments need what

| | G1 | G2 | G3 | G4 | G5 | G6 | G7 | G8 | G9 | G10 | G11 | G12 | G13 | G14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| X3-0 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | | ✓ | ✓ | ✓ | | ✓ | ✓ | ✓ |
| X3-1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| X3-2 | ✓ | (✓) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | | ✓ | ✓ | ✓ |
| X3-3 | ✓ | (✓) | ✓ | ✓ | ✓ | ✓ | ✓ | | ✓ | | ✓ | ✓ | ✓ | ✓ |
| X3-4 | ✓ | | ✓ | ✓ | ✓ | ✓ | ✓ | (✓) | ✓ | | ✓ | ✓ | ✓ | ✓ |
| X3-5 | ✓ | | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | | | ✓ | ✓ | ✓ |
| X3-6 | ✓ | (✓) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | | ✓ | ✓ | ✓ |
| X3-7 | ✓ (+ new task) | | ✓ | ✓ | | ✓ | | ✓ | (✓) | | | ✓ | ✓ | ✓ |
| X3-8 | ✓ | | ✓ | ✓ | ✓ | ✓ | ✓ | | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

**Experiment-specific additions** (described in each document):
- X3-3: constrained value-subspace fitting.
- X3-4: steering module and a redundancy index.
- X3-7: an error-history constructor.
- X3-8: checkpoint loader and teacher-forced cross-checkpoint replay.

---

## 5. Models (open decision DR-05)

- **Primary (M1):** undecided.
  - The 29 Nov register proposes Qwen3-8B (thinking toggle, best tooling).
  - The 25 Nov model report proposed Qwen3.5-9B.
  - Your stated preference is for the latest tweakable models.
- **Second family (M2):** mandatory for any general claim. Olmo 3 7B Think is proposed; Llama-3.1-8B-Instruct is the fallback.
- **Development model:** Qwen3-1.7B or Qwen3-4B. Code validation only; never reported as evidence.
- **X3-8 needs** Olmo 3 7B SFT and RLVR checkpoints specifically.
- **Every document is written model-agnostically.** Tokenizer-dependent rules (single-digit values on Qwen; three-digit grouping on Olmo) are flagged where they matter.

---

## 6. Cross-cutting design rules (all nine experiments)

1. **Unit of analysis = item.**
   - Events are nested in traces, and traces are nested in items.
   - Use item-clustered inference (G13). Effective n is the number of items.
2. **Discovery / confirmation split.**
   - Sites, layers and probe directions are chosen on discovery items.
   - All confirmatory tests run on disjoint items.
   - Split by item template as well as by item, to stop template leakage.
3. **Natural-error arm required** in every experiment that makes a claim about natural failure (proposed DR-09).
4. **Constrained interventions only.**
   - Residual patching and linear / low-rank maps.
   - Every learned subspace gets a random-init model control (Sutter et al.) and a random-subspace control (Makelov et al.).
5. **Positive control passing before any null is interpreted** (X3-0; proposed DR-08).
6. **No LLM-generated labels.** The program executor and parser only.
7. **Within-item comparisons** wherever difficulty could confound, because difficulty explains most propagation variance (Jia & Mu).
8. **Rescue and break accounting** for every intervention: correct runs broken, error runs fixed.
9. **Thresholds, margins and sample sizes** are left blank and set by the PI after pilots and power simulation (programme rule).
10. **Compute figures** in these documents are planning ranges carried from the 27 Nov dossier and the 29 Nov register. They are assumptions, not measurements, and pilots replace them.

---

## 7. Compute envelope (planning assumptions)

**Basis:** A100-40GB at about ₹84/hour before GST (25 Nov model report). Ranges are carried from the 27 Nov dossier §14 and the 29 Nov register §13.2. **These are not measurements.**

| Experiment | GPU-hours (range) | Notes |
|---|---|---|
| Shared: gate + yield pilot | 5 to 11 | Counted once |
| X3-0 | 3 to 6 | |
| X3-1 (incl. bridge) | 14 to 25 | Harvest reused by X3-2 to X3-6 |
| X3-2 | 3 to 6 | Reuses harvest |
| X3-3 | 5 to 10 | |
| X3-4 | 4 to 8 | |
| X3-5 | 8 to 15 | Needs its own harvest per type |
| X3-6 | 3 to 8 behavioural; +10 mechanistic | |
| X3-7 | 2 to 5 | Long contexts |
| X3-8 | 15 to 30 | Two checkpoints |
| Second-family replication (X3-1 core) | 8 to 15 | |
| **Total if all run** | **~70 to 150** | **Exceeds the ~119-hour total programme budget at the upper end; RQ3's earlier planning share was 30 to 50 hours** |

**Implication for the PI:** keeping all nine designed is free. Running all nine is not compatible with the current ₹10,000 envelope alongside RQ1, RQ2 and RQ4. A scheduling decision is needed later (see the decision log).

---

## 8. Still needed before any experiment is frozen

- **Novelty Auditor** on X3-1, X3-2 and X3-3 (dated re-search immediately before freeze; DR-18).
- **Full reads** carried over from the register:
  - Phan et al. 2603.16331;
  - Mehrafarin et al. 2604.23351;
  - Kumaran et al. 2604.22271;
  - Bhupatiraju & Nyaupane 2609.27038;
  - "Can Reasoning Models Detect Changes to their CoT?" 2606.22085.
- **Adversarial Reviewer** on the X3-1 hypothesis set (H1a to H1d) and the X3-0 classification rules.
- **Yield pilot** (generation only) to set difficulty dials and sample sizes.

---

## 9. Document list

| File | Experiment |
|---|---|
| `RC_RQ3_X3-00_Index_and_Shared_Infrastructure.md` | This file |
| `RC_RQ3_X3-0_Instrument_Validation.md` | X3-0 |
| `RC_RQ3_X3-1_Recovery_Anatomy_Natural_Errors.md` | X3-1 |
| `RC_RQ3_X3-2_Natural_vs_Injected_Errors.md` | X3-2 |
| `RC_RQ3_X3-3_Origin_Census.md` | X3-3 |
| `RC_RQ3_X3-4_Detection_Gating_Reconciliation.md` | X3-4 |
| `RC_RQ3_X3-5_Origin_Type_and_Fate.md` | X3-5 |
| `RC_RQ3_X3-6_Propagation_Geometry.md` | X3-6 |
| `RC_RQ3_X3-7_Self_Conditioning.md` | X3-7 |
| `RC_RQ3_X3-8_Post_Training_and_Recovery.md` | X3-8 |
| `RC_RQ3_PI_Decision_Log.md` | Approved RQ3 decisions only |
