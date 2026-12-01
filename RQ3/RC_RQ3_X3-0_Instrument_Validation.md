# Experimental Protocol X3-0: Instrument Validation (Positive-Control Gate)

- **Status:** design for PI review under RQ3-PI-01. Nothing frozen. Not scheduled.
- **Maps to:** PROG-E0 positive-control gate (E0-PC) in the 29 Nov register; 25 Nov E0.
- **Depends on:** model compatibility gate (G12).
- **Blocks:** every mechanistic claim in X3-1 to X3-8.
- **Shared vocabulary, tools (G1 to G14) and benchmarks:** see `RC_RQ3_X3-00_Index_and_Shared_Infrastructure.md`.

---

## 0. At a glance

| Item | Content |
|---|---|
| **Claim it would let us make** | "Our intervention panel classifies an event's response (propagation, repair, bypass, recomputation, reconstruction, latent carry, accident) correctly when the true response is known by construction, in model M1." This is a *methods* claim, not a scientific finding |
| **Question** | Do the panel's signatures (Index §2.2) recover known response types, with acceptable misclassification and no leakage across channels? |
| **How it serves RQ3** | RQ3 asks whether errors are "corrected, bypassed, or recovered". Those words are only measurable if the instruments can tell them apart. Without X3-0, every RQ3 null is uninterpretable, and every RQ3 positive could be an artefact of leaking interventions |
| **Benchmark** | B-DGEN constructed edges (built for this experiment); a small B-FEXEC constructed subset |
| **Tools to build** | G1, G3, G4, G5, G6, G8, G9, G10, G12, G13, G14, plus a **constructed-event builder** (new, Section 3.3) |

---

## 1. Scientific objective

**Question.**
- Is each intervention in the panel specific to its target channel?
- Does the combined signature correctly label constructed events whose response type is known?

**Hypotheses (about the instruments, not the model).**
- **HV1 (specificity):** each arm moves the consumer output only along its target channel.
  - W patch → follows W.
  - S counterfactual with trace teacher-forced → follows S.
  - P transplant → follows P.
  - Read-edge block → removes dependence on W.
  - Earlier-copy block → removes dependence on that copy.
- **HV2 (classification):** on constructed events, the panel's decision rule recovers the constructed type at or above a PI-set accuracy, with a confusion matrix showing which types are confusable.

**Competing explanations the gate must rule out.**
- **Leakage:** e.g. a P patch also changes the copy signal, because P and W are adjacent positions.
- **Off-manifold artefacts:** any large patch breaks the output, so "no recovery" is produced by damage.
- **Attention-block side effects:** suppressing C→W degrades everything, not just the W read.
- **Template shortcuts:** the model answers constructed items by pattern, not by the intended route.

**Intended inference.**
- If HV1 and HV2 pass, panel outputs on *natural* events (X3-1) can be read as evidence about response type.
- If they fail, specific arms are dropped or redesigned before any scientific run.
- The 29 Nov register pre-declares that if the P arm fails, Paper A drops P and re-scopes to W/S plus attention.

## 2. Design overview

- **Unit:** constructed item (one dependency edge with a known route).
- **Factor A, constructed route (6 levels):**

| Level | How it is built (D-GEN) | True label |
|---|---|---|
| A1 Pure propagation | v′ written by teacher-forcing; no other evidence for v anywhere; consumer must use node k | R1 |
| A2 Pure copy-reconstruction | v′ written at W, but v is stated verbatim earlier in the trace (an earlier copy) and the consumer line restates the variable | R5 expected if the model uses the copy |
| A3 Pure recomputation | v′ written, sources restated next to the consumer (`c = a + b` re-shown), no earlier copy | R4 expected |
| A4 Pure bypass | Corrupted node is **off the dependency path** of the queried answer (a distractor node) | R3 (by construction: no read needed) |
| A5 Planted accident | Two compensating edits (v′ at node k and a second edit downstream so the final answer is correct) | R6 |
| A6 Latent-carry construct | Natural correct run; patch W only (activation-level) to v′ while P keeps v | Tests whether a P-latent signature is detectable at all |

- **Caveat on A2, A3 and A6.** "Expected" does not mean "guaranteed": the model may not use the route we built. That is why each constructed type also gets a **behavioural manipulation check** (Section 4) before it counts as ground truth.
  - A1, A4 and A5 are labelled by construction.
  - A2, A3 and A6 are labelled by construction **plus** a manipulation check.
- **Factor B, intervention arm (8 levels):** none; W patch; v′→v″ swap; S counterfactual (teacher-forced); P transplant; C→W read-edge block; earlier-copy block; random-direction control at the same site.
- **Factor C, value regime:** single-digit (core); multi-digit (exploratory).
- **Factor D, task family:** D-GEN (primary); F-EXEC constructed subset (transfer check).
- **Comparison:** for each arm, effect on its target channel vs effect on non-target channels (specificity). For the full panel, predicted label vs constructed label (classification).

## 3. Data and sampling

### 3.1 Benchmark
- **B-DGEN.** Constructed events are built from D-GEN chains (Kudo/Panda-derived) with single-digit values and parseable trace lines.
- **B-FEXEC subset.** Programs from CRUXEval with small integer state. Constructed corruption of one traced variable; distractor variables provide A4.

### 3.2 Items
- **Count per constructed type:** set from a pilot to hit a precision target on per-type classification accuracy (Section 7). Left blank here.
- **Seeds:** independent generator seeds for discovery (site and layer selection) and confirmation (gate decision).
- **Inclusion:**
  - M1 solves the clean version of the item (needed for A1 to A6 to be meaningful);
  - collision-safe (G5).
- **Exclusion:** parse failures (logged, rate audited).

### 3.3 Tools and code to build

| Tool | What is new for X3-0 |
|---|---|
| **Constructed-event builder** (new) | Produces the A1 to A6 variants of a base chain, with metadata on which route should carry v. Uses G1 and G3 |
| G8 injector | Teacher-forced v′ insertion; activation-level W patch from donor runs |
| G9 panel | All eight arms with built-in random-direction, random-site and unrelated-donor controls; logs off-manifold distance (Mahalanobis distance of the patched state from the natural activation distribution at that site) |
| G10 resampler | Needed for A5 (accident must fail to reproduce under resampling) |
| G6 classifier | Behavioural labels for manipulation checks |
| Decision-rule module (new, part of G9) | Maps an event's vector of arm effects to a predicted response type (initially the hand-written rule table in Index §2.2; any learned classifier is fitted on discovery only) |

## 4. Controls and baselines

| Control | Alternative it addresses |
|---|---|
| Random-direction patch, norm-matched, same site and layers | Any perturbation of that size changes the output |
| Random-site patch (a non-dependent token) | "Anything at this layer works" |
| Unrelated-item donor | Effects from context mismatch rather than value |
| Wrong-variable donor (another variable changed) | Arm carries "some variable", not the target |
| Resample-based vs zero attention suppression | Zero masks are off-distribution |
| Off-manifold distance (logged; analysis stratified by it) | Damage artefacts |
| **Manipulation checks per constructed type** | The model did not use the intended route. A2: removing the earlier copy should reduce recovery. A3: removing the restated sources should reduce recovery. A6: W-only patch must change the written token's logit at W but not P's decoded value (checked with a probe on discovery split) |
| Clean-run baseline (no corruption, same arms) | Arms that change correct runs (break rate) |
| Dev-model rehearsal (Qwen3-1.7B/4B) | Code bugs. Not evidence |

## 5. Measurements

- **Consumer logit difference (primary per-arm quantity):** at C, the difference between the logits of the program-implied answers under competing routes, e.g. f(v) vs f(v′).
  - Multi-token answers: summed log-probability under the last-digit rule.
- **Channel specificity index (per arm):** effect on the target channel minus the largest effect on a non-target channel, both measured as the shift toward that channel's implied answer.
- **Classification accuracy:** per constructed type; full confusion matrix.
- **Break rate:** fraction of clean runs whose output changes under each arm.
- **Off-manifold distance** of patched states.
- **Uncertainty:** item-clustered bootstrap CIs (G13).

## 6. Analysis plan

- **Primary:** per arm, specificity index with item-clustered 95% CI, on the confirmation split.
- **Secondary:**
  - per-type classification accuracy and confusion matrix;
  - break rates;
  - dependence of effects on off-manifold distance.
- **Site selection:** layer range for each arm chosen on the discovery split by maximum target effect. Frozen before confirmation.
- **Multiple comparisons:** max-statistic permutation across layers in discovery; a small set of pre-declared confirmatory contrasts.
- **Robustness:**
  - mean vs resample ablation;
  - single-digit vs multi-digit;
  - D-GEN vs F-EXEC subset.
- **Visualisation:** arm × channel heatmap (should be diagonal); confusion matrix.

## 7. Power and feasibility

- **Sample size:** set by a precision target on per-type classification accuracy (for example a CI half-width the PI chooses). Simulate it from pilot variance; no value is invented here.
- **Missing inputs:** the variance of per-item effects for each arm, and the base rate at which the model uses the intended route in A2, A3 and A6.
- **Compute [planning assumption]:** 3 to 6 A100-40GB hours on one 8B model (27 Nov dossier §14). Inference only, short prompts.
- **Storage:** selective activation capture at S, P, W, C only.

## 8. Falsification criteria and decision gates

**Pre-interpretation checks:**
- model gate passed (G12);
- parse-failure rate below a PI-set ceiling;
- manipulation checks pass for A2, A3, A6.

| Outcome | Pattern | Consequence (proposed, needs PI approval) |
|---|---|---|
| **Pass** | Every arm's specificity CI excludes 0 and exceeds its random-direction control; classification accuracy at or above threshold for all types | Panel cleared for X3-1 to X3-8 |
| **Partial: P arm fails** | P transplant shows no specificity, or leaks into the W channel | Drop the P arm and P-latent label; X3-1 reports W/S/attention only (pre-declared in the 29 Nov register) |
| **Partial: A2 vs A3 confusable** | Reconstruction and recomputation cannot be separated | Merge R4 and R5 into "recovered from other evidence" in all downstream experiments |
| **Partial: A6 undetectable** | Manipulation check fails (W patch cannot be dissociated from P) | P-latent cannot be distinguished; report as a methods limitation |
| **Fail** | Arms leak broadly or exceed break-rate ceiling | Stop. Redesign panel. No scientific experiment runs |
| **Inconclusive** | CIs too wide | Increase constructed items (cheap) before proceeding |

## 9. Reproducibility checklist

Record all of the following (G14):
- generator commit and seeds;
- constructed-type metadata;
- model ID and hash;
- tokenizer version;
- chat template and thinking setting;
- layer ranges selected on discovery, with the selection script;
- every arm's raw logits;
- off-manifold distances;
- the decision-rule version;
- exclusions and parse failures.

## 10. Risks and open decisions

- **The model may not use constructed routes**, so A2, A3 and A6 are not pure. Mitigation: manipulation checks; report them as "induced route" rather than "known route".
- **P and W are adjacent positions**, so leakage is plausible. Mitigation: P-only patches stop before W; patch layer ranges are chosen to avoid the W token's own layers.
- **Teacher-forced v′ is off-policy.** This only affects A1 and A5 as constructed types. Acceptable for a gate; X3-2 handles validity.
- **Thinking mode:** long traces raise cost. The core runs in thinking-off with a written trace format, plus a smaller thinking-on arm (proposal).

## 11. PI approval checklist

- [ ] Constructed types A1 to A6 and their labelling rules
- [ ] The eight-arm panel and the hand-written decision rule (Index §2.2)
- [ ] Specificity and classification thresholds (after pilot)
- [ ] Break-rate ceiling
- [ ] The gate consequences in Section 8 (especially "drop P if it fails")
- [ ] Single-digit core with multi-digit as exploratory
- [ ] Thinking-on arm included or deferred
- [ ] Model M1 (DR-05)

## Key references
- Kang et al. 2026, *Schrödinger's CoT* (submitted to COLM 2026): attention routing detects edited tokens; copy-agreement effect.
- Kudo et al., Findings EACL 2026: task format.
- Sutter et al., NeurIPS 2025, and Makelov et al., ICLR 2024: subspace validity controls.
- Zhang & Nanda 2309.16042: patching practice.
- 25 Nov consolidation, E0.
- 29 Nov register, PROG-E0 and DR-08.
