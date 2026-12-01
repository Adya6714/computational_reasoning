# Experimental Protocol X3-1: Recovery Anatomy on Natural Errors (with Consistency-Gating and the Predictive Bridge)

- **Status:** design for PI review under RQ3-PI-01. Nothing frozen. Not scheduled.
- **Maps to:**
  - PROG-E2: natural-error read-channel and response anatomy, consistency-gating (DR-03, DR-10).
  - PROG-E3: predictive bridge (DR-11).
  - 25 Nov Direction 1: E2 and E5.
  - RQ3 dossier direction R3-1 (with R3-9, correct-via-wrong-path, folded in).
- **Depends on:** model gate (G12); X3-0 pass; yield pilot.
- **Feeds:** X3-2, X3-3, X3-4, X3-5, X3-6 (reuse of harvested events), X3-8, and RQ4 (fix target).

---

## 0. At a glance

| Item | Content |
|---|---|
| **Claim it would let us make** | "When model M1 continues correctly after its own wrong intermediate value, the recovery is mostly [repair / bypass / recomputation / reconstruction / latent carry] (with estimated proportions and CIs). Recovery is [or is not] triggered by disagreement between the written value and independent evidence for the correct value. These causal measurements [do / do not] predict free-running recovery beyond hidden-state probes." All bracketed parts are unknown until the data exist |
| **Question** | What happens inside the model after it writes a wrong intermediate value: which channel does the next dependent step read, what kind of response produces a correct continuation, and what triggers it? |
| **How it serves RQ3** | It is the direct test of RQ3's "persist, propagate … corrected, bypassed, or recovered" on the model's **own** errors. It is also the only RQ3 experiment that separates those outcomes **causally** rather than behaviourally |
| **Benchmarks** | B-DGEN with the redundancy dial (mechanistic core); B-FEXEC (realistic tier) |
| **Tools to build** | G1 to G14. New: redundancy manipulation in G1, event-level panel scheduler, bridge dataset builder |

---

## 1. Scientific objective

### 1.1 Background (what is and is not known)
- **Behavioural recovery is well documented on injected errors:**
  - Kang et al. (GPT-OSS-20B): Correction 66.6%, Follow-through 11.7% (F).
  - Yee et al.: copy errors recovered 95 to 99%, propagated errors 26 to 54% (F).
  - Phan et al.: implicit recovery 41 to 70% (A/F).
  - Jia & Mu: bypass, correct and propagate rates (F, partial).
- **Kang et al.** also show:
  - edits are noticed through attention routing (clean attention gives 73.3% counterfactual output vs 21.1% free);
  - a single edited copy moves the output 9.4 to 21.1% of the time, two edited copies 100%.
- **Mehrafarin et al.** show hidden states of wrong CoT runs can yield the correct answer under external patching. That is sufficiency only.
- **Nguyen et al. (EMNLP 2026)** predict recoverability from probes, with AUC .77 to .91. This is correlational, with LLM-assisted labels.
- **Not known:** on **natural** errors, which channel carries the value forward; what kind of recovery happens; and what triggers it.

### 1.2 Hypotheses

**H1a, recovery composition.** Most natural recoveries are recomputation from sources (R4), reconstruction from an earlier copy (R5) or latent carry of v (P-latent), not repair of the written value (R2).

**H1b, consistency-gating (29 Nov DR-10, headline).**
- **Claim:** recovery from a natural wrong value happens when an independent source of evidence for v disagrees with W, and that disagreement suppresses the consumer's reliance on W.
- **Independent evidence** means a restated source line, an earlier or parallel correct copy, or a P state carrying v.
- **Predictions:**
  - (i) recovery probability rises with the number of disagreeing independent sources (dose-response);
  - (ii) blocking the consumer's attention to that source removes recovery;
  - (iii) the consumer's attention to W drops when disagreement is present.

**H1c, predictive bridge.** The per-event causal dependence weights on W, S and P predict free-running recovery beyond all of:
- (a) a Nguyen-style probe;
- (b) a step-correctness probe;
- (c) item difficulty and no-CoT solvability;
- (d) the initial preference for the wrong answer.

**H1d, correct answer via wrong path (folded R3-9).** Among final-correct traces that contain a wrong intermediate under strict program labels, most are recomputation (R4), not compensating errors (R6).

### 1.3 Competing explanations

| ID | Explanation | Distinguishing signature |
|---|---|---|
| CE1 | Pure copy: W is always followed | Recovery near zero; no dose-response |
| CE2 | Bypass: W is never read | Blocking C→W and v′→v″ swaps have no effect, even without disagreement |
| CE3 | Latent carry regardless of disagreement | P transplant controls recovery; redundancy count has no effect |
| CE4 | Accident | Not reproduced under resampling; v′→v″ swap changes the outcome |
| CE5 | Repair via critique (Phan's account) | Detector-like signal at or after W; blocking C→W removes the trigger; recovery independent of external redundancy |
| CE6 | Difficulty or competence confound | Recovery explained by no-CoT solvability and difficulty alone |

### 1.4 Intended inference
- Causal claims about response type, for M1 (and M2 if replicated), on the tested task families and natural errors.
- **Not:** claims about all reasoning; claims that "the model verifies"; claims about injected errors (that is X3-2).

## 2. Design overview

- **Units:**
  - **item:** a generated program;
  - **trace:** one sampled run of an item;
  - **event:** one wrong intermediate value in a trace with a dependent consumer.
  - **Analysis unit:** item. Events are clustered within items.
- **Parts:**
  - **Part A, anatomy and consistency-gating:** the intervention panel on harvested events, plus a redundancy manipulation.
  - **Part B, predictive bridge:** free-running resampling from post-error prefixes; prediction models.
  - **Part C, correct-via-wrong-path census (H1d):** prevalence and panel classification on final-correct traces with wrong intermediates.

**Factors (Part A):**

| Factor | Levels | Purpose |
|---|---|---|
| Error source | Natural (harvested) | Core. Injected arms are X3-2 |
| Redundancy count R | 0, 1, 2 independent agreeing sources for v, added by teacher-forced insertion of a restatement **after** the natural error and **before** the consumer, with W fixed | H1b dose-response |
| Redundancy kind | Restated source line; earlier copy of v; parallel derivation | Which evidence triggers recovery |
| Read-edge block | None; block C→W; block C→redundant source; block C→S | H1b(ii), CE2 |
| Panel arm | W patch; v′→v″; S counterfactual (teacher-forced); P transplant (from a natural correct run of the same item); earlier-copy block | Response classification |
| Thinking mode | On, off (same weights, if M1 supports it) | Mode comparison (programme priority) |
| Task family | D-GEN (core); F-EXEC (realistic) | Generalisation |

**Comparisons:**
- **Within item:** error events vs matched correct runs of the same item, at the same node (control for difficulty).
- **Within event:** across R levels and block conditions.

## 3. Data and sampling

### 3.1 Benchmarks
- **B-DGEN (core):**
  - single-digit values;
  - difficulty dial tuned so that 20 to 40% of items show at least one natural intermediate error (25 Nov proposal);
  - redundancy dial;
  - dependency graph export.
- **B-FEXEC (realistic):**
  - mechanistic subset (small int/bool state) for Part A;
  - full behavioural tier for Part B and Part C prevalence.

### 3.2 Harvest (G7)
- **Samples:** k samples per item (k set by the yield pilot), thinking on and off, fixed decoding settings.
- **Event extraction:**
  - parse the trace (G4);
  - flag nodes where the emitted value ≠ v given that the node's parents were emitted correctly. This is the "origin" rule, so inherited errors are not counted as new;
  - keep events with a dependent consumer and passing the collision check (G5).
- **Per-item record:**
  - no-CoT solvability (thinking off, answer only, n samples);
  - difficulty features (length, depth, operand size).
- **Matched controls:** for each event, a correct run of the same item where node k = v (needed for the P transplant and for within-item comparison). Events without a matched correct run are kept for behavioural analysis but excluded from the P arm.

### 3.3 Splits
- **Discovery items:** layer and site selection; probe training for Part B.
- **Confirmation items:** all confirmatory tests.
- **Split rule:** by template and item, so no template appears in both splits.

### 3.4 Sample size
- **Target:** a number of events per cell (thinking mode × redundancy level) set by power simulation from the yield pilot.
- **Planning assumption only** (27 Nov dossier §14, a4): about 100 events per arm gives about 80% power for a 60% vs 40% difference before clustering; about 150 to 250 per arm after clustering.
- **Not frozen.**

### 3.5 Tools and code to build

| Tool | X3-1-specific work |
|---|---|
| G1 | Redundancy insertion templates (three kinds), with the guarantee that the inserted line restates **v** (the correct value) and does not change the dependency graph |
| G7 | Origin rule; matched-correct-run finder; no-CoT solvability logger |
| G9 panel | Event-level scheduler: runs the full arm set per event with controls; records per-arm effects |
| G10 resampler | N free-running continuations per event from the post-error prefix (N fixed in advance); program-checked outcomes |
| G11 probes | (a) Nguyen-style probe (MLP on the final step state; matches Nguyen's baseline design); (b) step-correctness probe at W and at C; (c) text-only baseline; trained on discovery only |
| Bridge dataset builder (new) | One row per event: E2 dependence weights, probe scores, difficulty features, initial wrong-answer logit, resampled outcome |

## 4. Controls and baselines

| Control or baseline | Alternative it addresses |
|---|---|
| X3-0 pass (instrument validity) | All instrument artefacts |
| Matched correct run of the same item | Difficulty confound (CE6); gives the "normal" read profile |
| No-CoT solvability covariate and stratification | Recovery = the model already knew the answer (the Dalton issue) |
| Resampling base rate from the pre-error prefix | Recovery explained by sampling variance |
| Random-direction / random-site / unrelated-donor (built into G9) | Generic perturbation |
| Redundancy insertion that restates an **irrelevant** variable (same length, same position) | Length and position effects of the insertion |
| Redundancy insertion that restates **v′** (agreeing with W) | Separates "more evidence" from "disagreeing evidence" (key H1b contrast) |
| Perplexity of teacher-forced insertions | Off-policy insertion surprise |
| Collision rule (G5) | Inflated "recovery" when f(v′) = f(v) |
| Probe baselines (Part B) | Mechanism measures merely re-encode what probes already see |

## 5. Measurements

- **Behavioural outcome per event (G6):** R1, R6, R8, recovered, other-new-error.
- **Response type per recovered event:** from the panel signature (Index §2.2), using the decision rule validated in X3-0.
- **Dependence weights per event:** w_W, w_S, w_P.
  - Each is the share of the consumer's logit shift toward the arm's implied answer, normalised by the clean-to-counterfactual range.
  - A multinomial model gives per-item route weights across the factorial.
- **Disagreement effect:** recovery probability as a function of R and kind; attention mass from C to W with and without disagreement.
- **Bridge metrics:** incremental AUROC and log-likelihood of adding the dependence weights to the baseline model; item-clustered CIs.
- **Part C:** prevalence of correct-final traces with a wrong intermediate (strict labels), and panel classification of those traces.

## 6. Analysis plan

- **Primary analysis 1 (H1a):** proportions of R2, R3, R4, R5 and P-latent among recovered natural events, with item-clustered bootstrap CIs, on confirmation items. Reported by thinking mode and task family.
- **Primary analysis 2 (H1b):**
  - mixed-effects logistic regression of recovery on R (0, 1, 2), evidence kind (disagreeing vs agreeing-with-v′ vs irrelevant), thinking mode, and no-CoT solvability, with item random intercepts;
  - the **dose-response slope for disagreeing evidence** is the pre-declared contrast;
  - separately, the effect of blocking C→(redundant source) on recovery.
- **Primary analysis 3 (H1c):**
  - logistic model of the free-running outcome;
  - baseline = probes + difficulty + no-CoT solvability + initial wrong-answer preference;
  - full = baseline + dependence weights;
  - incremental AUROC on held-out items with item-clustered bootstrap.
- **Secondary:**
  - channel weights vs write-to-read distance and fan-out (this links to X3-6);
  - attention-mass analysis;
  - Part C prevalence;
  - D-GEN vs F-EXEC comparison.
- **Multiple comparisons:** the three primary contrasts are pre-declared; secondaries are exploratory with FDR.
- **Robustness:**
  - exclude events with high off-manifold distance;
  - mean vs resample suppression;
  - restrict to items with zero no-CoT solvability;
  - second family (M2).
- **Visualisation:**
  - stacked bars of response types by condition;
  - dose-response curves;
  - incremental ROC.

## 7. Power and feasibility

**Unknowns that the yield pilot must measure:**
- natural intermediate error rate per item under each mode;
- recovery rate among events;
- events per item (clustering);
- availability of matched correct runs.

**Known risks:**
- Thinking mode may make errors rare: Goel et al. report 1.2% error-condition accuracy in thinking mode on their task, i.e. thinking may *also* rarely recover.
- If recovery is rare, H1a and H1b have few events. Then the difficulty dial is raised once, and F-EXEC is used where process errors are frequent.

**Compute [planning assumption]:** 14 to 25 A100-40GB hours. This covers harvest, panel and resampling, and is carried from the 29 Nov register (E2 + E3).

**Storage:** selective capture at S, P, W, C and redundant-source positions only.

## 8. Falsification criteria and decision gates

**Pre-interpretation checks:**
- X3-0 passed (or its partial-pass consequences applied);
- minimum events per cell reached;
- parse-failure rate under the ceiling;
- collision-safe outcome rate reported.

| Hypothesis | Supports | Contradicts | Inconclusive |
|---|---|---|---|
| H1a | R2 share below a PI-set fraction; R4, R5, P-latent dominate | R2 is the largest class, with CI excluding the threshold | Wide CIs; many "undetermined" events |
| H1b | Positive dose-response slope for disagreeing evidence (CI > 0) **and** blocking C→source removes recovery, while agreeing-with-v′ and irrelevant insertions show no slope | Slope within the equivalence margin of 0 (TOST) **or** blocking leaves recovery unchanged | CI spans both |
| H1c | Incremental AUROC CI excludes 0 and exceeds the margin | Incremental value within the equivalence margin | Wide CI |
| H1d | R4 is the majority among correct-via-wrong-path traces | R6 is the majority | Too few events |

**What each pattern would mean:**
- **H1b fails:** recovery is not disagreement-driven. Then the bypass and recompute proportions (H1a) are the finding (29 Nov minimum publishable unit).
- **H1c fails:** report the anatomy and drop "mechanism predicts recovery".

## 9. Reproducibility checklist

Record all of the following (G14):
- harvest seeds and decoding parameters;
- item and event IDs;
- the origin rule version;
- matched-run pairing;
- insertion templates;
- every panel arm's raw outputs;
- probe training splits and hyperparameters;
- resampling seeds;
- the bridge model specification;
- all exclusions;
- deviations from protocol.

## 10. Risks and open decisions

- **Natural-error yield and recovery rarity** (highest risk).
- **P transplant needs a matched correct run** of the same item; some events will lack one.
- **Redundancy insertions are teacher-forced** (off-policy). Mitigations: perplexity covariate; insertion phrasing sampled from the model's own restatement style on correct runs.
- **Response types may be mixtures** rather than discrete. Report continuous route weights as well as labels.
- **Pre-emption:** Phan, Mehrafarin and Nguyen are close. Full reads are pending (DR-18).
- **Proposed change, needs PI approval:** fold R3-9 (correct-via-wrong-path) into X3-1 as Part C rather than keeping it a separate experiment.

## 11. PI approval checklist

- [ ] Hypotheses H1a to H1d and the primary contrasts
- [ ] Origin rule for event extraction (error counted only where the parents were correct)
- [ ] Redundancy manipulation design (three kinds; agreeing and irrelevant controls)
- [ ] Bridge baselines (Nguyen-style probe, step probe, difficulty, no-CoT solvability, initial preference) and the equivalence margin
- [ ] Thinking on/off both in the confirmatory set
- [ ] Event targets per cell (after the yield pilot)
- [ ] Inclusion of Part C (R3-9 folded in)
- [ ] Model M1 and second family M2 (DR-05)

## Key references
- Kang, Musker, Feiman & Pavlick 2026 (submitted to COLM 2026).
- Nguyen, Pham & Nguyen, EMNLP 2026.
- Yee et al. 2405.15092.
- Phan et al. 2603.16331.
- Mehrafarin et al., Findings EMNLP 2026.
- Dalton 2611.13552.
- Jia & Mu 2609.25366.
- Goel et al. 2608.07528.
- Kudo et al., Findings EACL 2026.
- RQ3 dossier §3, §8, §9; 29 Nov register §6.
