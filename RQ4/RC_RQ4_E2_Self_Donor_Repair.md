# RC Programme, RQ4-E2: Oracle-free self-donor repair at read sites (Design document)

- **Date:** 1 December 2026
- **PI:** Adya Srivastava
- **Status:** Design for PI review. In the RQ4 registry by PI instruction (1 Dec 2026). Not approved to run; nothing frozen; no compute spent; no repository touched.
- **Skills:** Experimental Designer skill protocol followed (loaded by the coordinating session)
- **Sources used:** RQ4 dossier (27 Nov 2026) sections 3.3, 3.4, 3.6, 7, 9, 11 (D2, D13), 12, 13.0, 13 (E2), 14, 15, 16; RQ4 research notes closest_work_novelty.md [CW], inference_time_and_verification.md [IV], methodology_causal_validity.md [MC]; the 1 Dec shared brief. The Projects tool was not available in this session, so the 29 Nov decision register and the RQ1 design document were not read directly; everything about them comes from the brief.

---

## 0. At a glance

- **Claim (if it succeeds):** a wrong intermediate value can be repaired at the positions that read it, using only the model's own computation (no correct-run donor, no labels at test time), with more rescues than breaks, beating token-matched self-consistency, best-of-N and Nguyen-style probe-guided prefix resampling, and with the gain mediated by the downstream read path.
- **Question:** is a wrong intermediate value repairable at its read site from the model's own recomputation, and does the error travel through the written token (W), the latent state (P), or both (D13 folded in)?
- **RQ4 link:** first half of RQ4 (improve reliability), with a planned second-half test (held-out templates, OOD length, second value type, second family).
- **Benchmarks:** D-GEN (primary) and F-EXEC (second value type and natural-code setting); GSM-Symbolic as an optional stress test where alignment is harder.
- **Model class:** one 7B to 9B model (DR-05 open); Qwen3-4B/1.7B for debugging; second family for L4.
- **Training:** no, except a linear value-to-activation map and probes fitted on a training split (no weight updates to the LM).
- **Estimated cost:** 10 to 20 A100-40GB GPU-hours, about ₹840 to ₹1,680 (dossier §14, estimate), before overhead.
- **Biggest risk:** the self-donor is extra compute in disguise, or works only by switching the model into longer generation; either collapses it into a compute method. Second risk: sub-step alignment across runs fails on F-EXEC or free text.

---

## 1. The claim

Levels from the dossier's proposed 4-level standard (§7.2, HYPOTHESIS, not frozen).

**If it succeeds:**

| Level | What RQ4-E2 could claim | Requirements in this design |
|---|---|---|
| L1 | Self-donor patching at read sites raises accuracy on held-out items | Paired rescue/break, pass@1 at fixed tokens |
| L2 | The gain depends on the donor's content at read sites: it beats a mismatched donor, a norm-matched random direction and the same patch at non-read sites | Controls in §7 |
| L3 | The read-site value representation becomes correct (probe), dependent values become correct, and the gain shrinks when downstream read heads are ablated; localization of read sites independent of the patch method | Mediation with ≥2 ablation types; probe propagation |
| L4 | L3 holds on held-out templates, OOD length, a second value type (F-EXEC) and a second family, at matched compute vs SC/BoN and Nguyen-style resampling | G-common, DR-13 baselines |

- The headline the design is built for: **"oracle-free repair at matched compute"**. Novelty rests on "oracle-free" (dossier §12): no label, correct-run donor or supplied value at test time, and all donor compute counted.
- **D13 sub-claim:** whether text-only, latent-only or both repairs recover errors, by difficulty bin (Jia & Mu axis).

**If it fails, it licenses:**

- "Self-donor repair does not beat token-matched sampling" (TOST), which is a useful negative for the oracle-repair literature (Biran, Mehrafarin) because it says their recoverability does not convert into a deployable fix at equal cost.
- If random-direction patches match self-donor patches: the Mehrafarin random-retention effect generalizes and "the state carries the fix" is not supported.
- If gains appear only with longer outputs: repair is a mode switch (compute), not state repair.
- D13 channel attribution stands on its own even if the repair arms fail (it uses an oracle text-repair arm as an upper bound).

**It can never claim:**

- New computation: the donor is the same model recomputing the same sub-step, so at most information is moved from a cleaner context to the failing run (INFERENCE, [CW] "information transfer, not new computation").
- That a parser-based sub-step extraction is free: it is external structure and must be reported as such.
- Anything about free-form reasoning where sub-steps cannot be aligned.

---

## 2. The scientific question, hypothesis, competing hypotheses

**Question.** Can a wrong intermediate value be repaired at the sites where it is read, using only the model's own computation, with more rescues than breaks, at matched compute against sampling baselines? Through which channel (W, P, or both) does the error propagate?

**Primary hypothesis H2 (HYPOTHESIS, dossier E2):** self-donor patching rescues more wrong items than it breaks correct ones and beats token-matched SC, because only the failing sub-step is recomputed.

**D13 hypothesis H2-D13 (HYPOTHESIS, dossier D13):** on difficult bins (load-bearing CoT) text repair alone recovers most errors; on easy bins latent repair matters more.

| Hypothesis | Prediction | Distinguishing measurement |
|---|---|---|
| H2 self-donor repair | Self-donor net rescue > 0 and > token-matched SC/BoN/Nguyen-style resampling | Primary contrast; compute-matched accuracy |
| H2-alt-a extra compute | Self-donor equals SC at matched tokens (TOST) | Compute-matched comparison |
| H2-alt-b mode switch | Gains only when patched run generates more tokens | Rescue conditional on length shift; pass@1 at fixed tokens |
| H2-alt-c perturbation | Norm-matched random patch gives comparable rescue | Random-direction control |
| H2-alt-d generic content | Mismatched donor (other item) rescues as much | Mismatched-donor control |
| H2-alt-e wrong site | Patch at non-read site works equally | Non-read-site control |
| H2-alt-f pointer/reconstruction (RQ1) | Content patch does not help where values are pointers or recomputed at read time | Stratify by RQ1 format; informative null |
| H2-D13 text vs latent | Text-only ≈ both on hard bins; latent-only adds on easy bins | Channel x difficulty interaction |
| D13-alt entangled channels | Text repair changes later latent states, so channels inseparable without position-specific patching | Position-restricted patches; probe at later positions |

---

## 3. How it associates to RQ4

- **RQ4 (fixed wording):** "Can interventions on the underlying computational mechanisms improve reasoning reliability, and do these improvements generalize?"
- **Which half:** both. The primary contrast is in the first half; the G-common tests (held-out templates, OOD length, F-EXEC, second family) address the second.
- **Mechanism intervened on:** the representation of a computed intermediate value at the positions and layers that read it (RQ1 format and read sites; Direction 1 latent channel P), plus the written token W in the D13 arm.

**Dependencies:**

| On | Needed | If missing |
|---|---|---|
| RQ1 | Value format (content patches only make sense for content codes); provenance/correctness tagging; probes per site | Stratify results by format; if pointers dominate, E2 content arm becomes a predicted null and RQ4-E3 takes over |
| RQ2 | Read sites (read heads, positions, layers) | Localize on discovery by activation patching; L3 weakened (not independent) |
| RQ3 | Which errors propagate vs get corrected; propagation curves | Use RQ4-E0 baseline curves |
| RQ4-E0 / PROG-E0 | D-GEN, F-EXEC, injected-error variants, compatibility gate | Cannot start |
| RQ4-E1 | Whether IV content edits are levers at the read site, and which style (additive vs on-manifold) | Proceed but treat style as a factor |
| RQ4-E7 | E2 is one of the fixes in the head-to-head | n/a |

**Conflicts with the 29 Nov decision register (from the brief; not resolved here):**

- **DR-13:** satisfied by design (pass@1 at fixed tokens; compute-matched SC and BoN; Nguyen-style probe-guided prefix resampling; mediation; OOD; rescue/break).
- **DR-12:** Paper B's arm is to be chosen by a pre-declared rule on PROG-E2 (natural-error anatomy / consistency-gating). E2's consensus-donor arm is close to "consistency gating"; the PI should decide whether E2 is a candidate arm under that rule or runs only if the rule selects it.
- **DR-14:** "probe prediction of recoverability" is rejected as a contribution. E2's probe-gated arm uses a probe only as a trigger; its contribution claim must be the repair, not the prediction.
- **DR-15:** hybrid recurrent carriage deferred. If the primary model is Qwen3.5-9B, E2 patches only residual-stream states and does not patch recurrent (Gated DeltaNet) state.

---

## 4. Evidence base

- Back-patching later-layer states into earlier layers fixes up to 66% of previously wrong 2-hop cases; patch chosen by search (Biran et al. 2406.12775, ABSTRACT).
- Memory injection raises target probability by up to 424% in GPT-2; requires the missing memory (Sakarvadia et al. 2309.05605, ABSTRACT).
- Mehrafarin et al. 2604.23351 (FULL): single-state patches from a CoT run into a direct run; any-of-many recoverability 99.5%/99.7% on GSM8K (Llama-3.1-8B / Qwen2.5-7B), including from wrong CoTs; per-layer peaks about 33 to 35%; norm-matched random direction keeps 20.7% (wording differs between notes; check primary); success 62.5% when output becomes full CoT vs 10.8% answer-only; language-token patches better than math-token patches.
- Error-awareness steering and patching fail; patching destroys coherence (Yuan et al. 2605.09502, ABSTRACT).
- Probe-triggered re-prompt corrects 11.8% of flagged errors, 178 TP / 22 FP (Sun et al. 2507.12379, FULL).
- Reprompt and replace-prior break about as many as they rescue; branch-and-pick 4 rescued / 0 broken on Llama-3.1-8B (Goel et al. 2608.07528, ABSTRACT).
- SC beats debate at equal samples (GSM8K, 9 responses: 88.2 vs 83.0; Huang et al. 2310.01798, FULL numbers).
- D13 evidence: error propagation 16x higher on BBH multistep arithmetic than GSM8K, 98.8% deviance from difficulty (Jia & Mu, ABSTRACT); silent recovery from injected errors (Phan et al. 2603.16331, ABSTRACT); correction works given error location (Tyen et al. 2311.08516, ABSTRACT); faithful iterative computation in multi-step arithmetic (Kudo et al. 2412.01113, ABSTRACT).

**Closest competing work:** Mehrafarin et al. 2026 (FULL); Biran et al. 2024 (ABSTRACT); Yuan et al. 2026 (ABSTRACT, negative). For D13: Jia & Mu; Phan; Tyen.

**Residual gap (INFERENCE, dossier §12; [CW] gap):** no work found repairs a wrong intermediate value using only the model's own computation with rescue/break accounting and held-out generalization; no matched text-only vs latent-only vs both repair at the same step.

**Novelty risk:** Medium (D2 and D13). The oracle line is crowded (2023 to 2026). If the self-donor only works by re-triggering CoT, it collapses into a compute method (dossier §12 notes).

---

## 5. Design overview

**Primary estimand (PROPOSAL):** difference in accuracy between self-donor repair and token-matched SC at an equal total compute budget B (token-equivalents, §9), on held-out test items, with rescue and break reported separately.

**Unit of randomization:** item; all conditions run on every item (paired). Sampling-based arms use fixed seeds per item.

**Unit of analysis:** item; repair events are nested in item (item, step k).

**Factors:**

| Factor | Levels |
|---|---|
| Repair arm | self-donor; consensus donor (k samples); probe-gated re-encoding |
| Gating | ungated (repair every aligned read site); gated by donor/run disagreement; oracle-located (labelled upper bound only) |
| Channel (D13) | text-only; latent-only; both |
| Error source | natural-wrong; injected-wrong at step k (prompt vs forced model-written prefix); correct items (breaks) |
| Task | D-GEN; F-EXEC; (GSM-Symbolic optional) |
| Difficulty bin | D-GEN depth/width bins (Jia & Mu axis) |
| Budget B | 2 to 3 levels, matched across arms |

**Main comparisons:**

| # | Comparison | Purpose |
|---|---|---|
| P1 (primary) | Self-donor (gated) vs token-matched SC | H2 vs H2-alt-a |
| S1 | Self-donor vs BoN (label-free scorer) and vs Nguyen-style probe-guided prefix resampling, at matched B | DR-13 |
| S2 | Self-donor vs mismatched donor, random direction, non-read site | L2 |
| S3 | Consensus donor vs self-donor vs probe-gated re-encoding | Which oracle-free donor works |
| S4 | Text-only vs latent-only vs both, by difficulty bin | D13 |
| S5 | Gated vs ungated vs oracle-located | How much of the oracle ceiling survives |
| S6 | Mediation for the winning arm | L3 |
| S7 | Held-out templates, OOD length, F-EXEC, second family | L4 |

---

## 6. Benchmarks and ground truth

**Suites:**

- **D-GEN (primary):** assignment chains (Kudo et al.; Panda et al. procedures), single-digit values, distractors, dials for write-to-read distance, fan-out, redundancy, width/depth; injection hooks for wrong values in the prompt and in a forced model-written prefix (Direction 1 W channel). Executor ground truth plus second implementation on a sample.
- **F-EXEC:** traced Python execution (CRUXEval 800 functions, LiveCodeBench execution split date-split, REval variable-state tasks; all UNVERIFIED in detail). Ground truth by sys.settrace plus a second tracer; input re-sampling for contamination; counterfactual pairs by re-execution; renaming controls. E2 restricts repair targets to scalar int/bool variables whose value tokenizes to a short span.
- **GSM-Symbolic (optional stress test):** templated, so intermediate values are computable from the template; alignment is harder (dossier E2 G-common). UNVERIFIED in detail.

**Splits (PROPOSAL):** discovery (probes, value-to-activation map, read-site localization, layer choice, gating threshold); confirmation; held-out test; held-out templates; OOD length (more steps than discovery); second value type (F-EXEC). Fresh generator seed for final test.

**Leakage prevention:** donor construction uses only the test item's own context and the model; no ground-truth value is read at test time except in arms labelled oracle. The value-to-activation map and probes are fitted on discovery only. Templates are disjoint across discovery and held-out-template splits.

**Item counts:** ranges set by pilot (§13). Repair needs wrong items; target N wrong items divided by the base error rate gives items to generate (INFERENCE, arithmetic only).

### 6.1 Sub-step alignment across runs (needed for consensus donor, mismatched donor and matched comparison)

**D-GEN:**

- The model is prompted (and, for thinking-off, primed with a forced format prefix) to write one line per assignment: `name = expression = value`. The generator knows every variable name and its assignment index.
- **Alignment key:** (item ID, variable name, assignment occurrence index). Because D-GEN allows reassignment, the occurrence index is needed, not just the name.
- **Parsing:** a deterministic regex parser maps each run's text to keys and to token spans (value token span; operand token spans in later lines). No LLM is used.
- **Read sites for a key:** every later token span where the variable name appears as an operand in the model's own trace, plus the final pre-value token of each dependent line.
- **Unaligned runs:** a run that skips, merges or reorders lines is marked unaligned for the affected keys; those keys are excluded from consensus and the exclusion rate is reported per arm. An alignment rate below a PI-set floor stops the arm on that split.
- **Isolated context for the self-donor:** built by the same parser from the item's own text: the sub-step's operand definitions as written in the prompt (S) and, for operands that are intermediate values, the values the model itself wrote (W). Two donor variants: S-only (recursively expands to source definitions, more tokens) and W-inclusive (cheaper, can inherit upstream errors). The parser is external structure; it is reported as such (dossier D3 note on string-match rules applies here too).

**F-EXEC:**

- The model is asked to write a trace in a fixed format: `line L: var = value` per executed assignment.
- **Ground truth key** from sys.settrace: (function, line number, loop-iteration or call-depth counter, variable name). The model's trace is parsed into the same key by counting occurrences of each (line, variable) pair in order.
- **Alignment check:** a model trace event is aligned only if its (line, var, occurrence) exists in the ground-truth trace (structure check, not value check, so no label leaks). Hallucinated lines or wrong loop counts make events unaligned.
- **Read sites:** later trace events whose source line reads the variable (from a static def-use analysis of the function, computed by the second tracer tooling, not by an LLM), mapped to the corresponding token spans in the model's trace.
- **Isolated context for the self-donor:** a minimal snippet containing the source line and the current values of its read variables as the model itself wrote them, with the question "value of var after line L".
- **Restrictions:** scalar int/bool targets; multi-token values are patched at all value-token positions and, as a variant, only the last one; variable renaming controls applied to rule out name-based shortcuts.

---

## 7. Controls and baselines

| Control or baseline | Alternative explanation it rules out |
|---|---|
| Token-matched SC (majority vote over full samples) | Gain is just extra compute (H2-alt-a) |
| BoN with a label-free scorer (model log-prob or probe score) at matched B; BoN with programmatic verifier reported separately as an oracle ceiling | Selection explains gain |
| Nguyen-style probe-guided prefix resampling (DR-13): resample from the start of the probe-flagged step, matched B; details of the original method UNVERIFIED here, so the implementation follows the brief's description | A cheaper resampling at the flagged step does as well |
| Probe-triggered re-ask (E5_fix fix 5; Sun-style message) | A text intervention does as well (prior: 11.8%, FULL) |
| B-common prompting ("check each intermediate value"; written-state scaffold) | Prompting does as well |
| Thinking on vs off (if toggle) | Native extended reasoning does as well |
| Norm-matched random-direction patch at the read site | Any perturbation helps (H2-alt-c) |
| Mismatched donor (same step type, different item) | Generic "step-like" content helps (H2-alt-d) |
| Patch at a non-read site (same layer, unrelated position; and same position, off-band layer) | Site is irrelevant (H2-alt-e) |
| Zero-strength patch (hooks on) | Hooking changes outputs |
| Output-length monitor; pass@1 at fixed tokens | Mode switch into longer generation (H2-alt-b) |
| Oracle-located and oracle-valued repair (labelled upper bound) | Calibrates how much of the ceiling survives without labels |

---

## 8. Interventions and implementation

**Arm (i) Self-donor.**

1. For each aligned key k in the failing run (or each flagged key, if gated), build the isolated context (§6.1).
2. Run one short forward pass (greedy, small token cap) on the isolated context; cache the residual states at the donor's value-token position over the layer band L_read (chosen on discovery).
3. In the original run, at each read site of k, replace the value-subspace component (or the full residual, as a variant) at layers L_read with the donor's state, then continue generation with hooks active.
4. Count the donor's prefill and generated tokens in the budget.

**Arm (ii) Consensus donor.**

1. Draw k samples (k ∈ {3, 5} proposed) of the full run; align keys across samples.
2. Decode each sample's value for key k from text (W) and from the value probe (P).
3. Majority value m; donor state = mean of read-site states from samples whose value equals m (check on-manifold distance of the mean; if beyond the PI-set radius, use the medoid state instead).
4. Patch m's state at the read sites of the original (greedy) run. Budget counts all k samples.

**Arm (iii) Probe-gated re-encoding.**

1. Fit, on discovery, a value probe at the read site and a value-to-activation map (class-conditional mean state per value per site type; linear map as a variant).
2. At test time, if the probe's decoded latent value disagrees with the written value W at confidence above a threshold set on discovery, re-encode: write the map's state for the latent value into the read sites (trust P over W). A mirror variant writes the state for W (trust W over P) as a control.
3. No donor run, so the budget is the probe cost only.

**Gating options:** ungated (all aligned keys; most expensive); disagreement-gated (self-donor or consensus value ≠ run's value); oracle-located (true wrong step known; labelled ceiling).

**D13 channel arms (after an injected or natural error at step k):**

- **Text-only:** replace the written value token(s) of k with the donor value (or oracle value, labelled) and regenerate from there with no activation patch; the KV cache from the edited token onward is recomputed.
- **Latent-only:** keep the wrong token; patch read-site states with the donor (or oracle-encoded) state.
- **Both:** text replacement plus latent patch.
- **Position-specific variant:** to address D13-alt, restrict latent patches to read sites before or after the first downstream read, and probe P at later positions after text-only repair to measure how much text repair already fixes the latent state.

**Site and strength selection:** read sites, layer band and patch scope (subspace vs full residual) chosen on discovery only; test touched once. On-manifold check for every patch (Mahalanobis distance in discovery PCA space); perplexity under the unintervened model.

---

## 9. Measurements

| Measure | Definition |
|---|---|
| Accuracy at budget B | Final-answer accuracy when total compute ≤ B |
| Token-equivalents | Generated tokens + c · (prefill tokens of extra passes), with c the prefill-to-decode cost ratio set by PI from measured wall-clock on the chosen hardware (dossier §15.2 item 2) |
| Pass@1 at fixed tokens | Single run with cap T on generated tokens (donor tokens counted inside T for repair arms) |
| Rescue / break / net | As in S-common; per item |
| Oracle-gain retention | (acc_arm − acc_base) / (acc_oracle − acc_base) |
| Repair precision | Fraction of patched keys whose donor value equals ground truth (measured offline, not used by the arm) |
| Gate false-positive rate | Fraction of gated repairs on keys that were already correct (Sun et al. report TP/FP; same accounting) |
| Probe propagation | Probe accuracy for k at read site and for dependent values after repair |
| Mediation share | (gain − gain with downstream read heads ablated) / gain; mean and resample ablation |
| Channel shares (D13) | Rescue under text-only, latent-only, both; share = text-only rescue / both rescue |
| Length shift | Tokens generated after repair minus baseline |
| Coherence | Perplexity under unintervened model; unparseable rate; repetition rate |
| Side effects | SE-common on the winning arm: IFEval, MMLU-Pro or tinyBenchmarks; KL to base on neutral text |
| Alignment rate | Aligned keys / total keys, per arm and split |

---

## 10. Analysis plan

- **Primary:** P1, self-donor (gated) vs token-matched SC at a pre-registered budget B*, accuracy difference with item-clustered bootstrap CI (10,000 resamples). Support requires CI > 0; TOST against a PI-set margin tests equivalence (H2-alt-a).
- **Key secondary:** rescue − break > 0 with CI; S1 against BoN and Nguyen-style resampling; S2 controls (random direction must fall outside the equivalence margin of self-donor); S4 D13 interaction (channel x difficulty) by mixed-effects logistic regression.
- **Statistical model:** mixed-effects logistic regression on item-level correctness with fixed effects arm x budget x difficulty (and channel for D13) and random intercepts for item and template; repair-event models nested in item.
- **Multiple comparisons:** Holm across the S2 control contrasts and the three donor arms; FDR for exploratory budget and difficulty interactions.
- **Robustness:** subspace vs full-residual patch; W-inclusive vs S-only donor; k = 3 vs 5; exclude unaligned items vs count them as failures (both reported); thinking on vs off; prompt format variant.
- **Compute curves:** accuracy vs token-equivalents for every arm on one plot (the main figure); rescue/break bars; mediation bars; channel-share plot by difficulty; length-shift histogram split by rescued vs not rescued.

---

## 11. What we have to build

All paths PROPOSAL.

| Item | Path | Notes |
|---|---|---|
| D-GEN trace parser and alignment keys | rc/benchmarks/dgen/align.py | Deterministic regex; occurrence indices |
| F-EXEC trace parser and event keys | rc/benchmarks/fexec/align.py | Uses sys.settrace events and def-use analysis |
| Isolated-context builder (S-only, W-inclusive) | rc/rq4/e2/donor_context.py | External structure; logged |
| Self-donor runner | rc/rq4/e2/self_donor.py | Caches donor states over layer band |
| Consensus donor | rc/rq4/e2/consensus.py | Majority value, mean/medoid state |
| Value-to-activation map and gate | rc/rq4/e2/reencode.py | Fitted on discovery |
| Read-site patcher (subspace/full, multi-position) | rc/common/interventions/patch.py | Shared with RQ4-E1/E3 |
| Text-repair regenerator (D13) | rc/rq4/e2/text_repair.py | Re-prefill from edited token |
| Compute accountant | rc/common/compute/accounting.py | Counts every forward pass and token |
| SC, BoN, Nguyen-style resampling, re-ask baselines | rc/common/baselines/ | vLLM where hook-free |
| Mediation runner | rc/common/mediation/ | nnsight |
| Analysis and figures | rc/rq4/e2/analysis/ | Bootstrap, mixed models, TOST |
| Configs | rc/rq4/e2/configs/ | Per arm, budget, split |

**Reused:** RQ4-E0/PROG-E0 generators and injected-error variants; compatibility gate; RQ4-E1 edit operators and site finder; RQ1 probes and use tests; RQ4-E0 baseline curves.

---

## 12. Tools and models

| Tool | Why |
|---|---|
| Plain PyTorch forward hooks on HF | Ground-truth patching path (DR-16) |
| nnsight | Path patching for mediation |
| vLLM | Hook-free SC/BoN/resampling baselines (fast) |
| HF hooked replay | Patched generation (slower; hooks generally rule out fast serving) |
| Python sys.settrace + second tracer | F-EXEC ground truth |

**Model notes (INFERENCE):**

- **Qwen3-8B:** long thinking traces raise SC/BoN cost; fix the token cap per budget level.
- **Qwen3.5-9B (hybrid):** residual-stream patches are possible at all layers, but read heads exist only in the attention layers (8 of 32 per brief) and recurrent state is not patched (DR-15); read-site definitions must be restricted accordingly.
- **Llama-3.1-8B-Instruct:** directly comparable to Mehrafarin et al. (same model), which helps calibration.
- **Olmo 3 7B (second family):** digit tokenization differs from Qwen; value-token spans and the "last value token" convention must be recomputed per tokenizer; F-EXEC multi-token values make this worse.
- Hooked generation is slower than vLLM sampling; compute accounting uses token-equivalents, not wall-clock, for fairness, and wall-clock is reported separately.

---

## 13. Power, feasibility and compute

**Sensitivity (INFERENCE, dossier S-common back-of-envelope; pilots replace these):**

| Discordant pairs | Paired difference (80% power, α = 0.05) | Approx. items |
|---|---|---|
| 20% | 5 points | about 630 |
| 20% | 10 points | about 160 |
| 10% | 5 points | about 310 |

- Discordance between self-donor and SC is unknown; the pilot estimates it. If both arms rescue similar items, discordance is low and N for a 5-point margin is near the 10% row.
- Repair is evaluated on all items (to count breaks), but rescues come only from wrong items; the base error rate per difficulty bin sets how many items to generate (INFERENCE).
- **Pilot:** Qwen3-4B or 1.7B for alignment and accounting; then about 100 to 200 8B items per bin to estimate alignment rate, discordance, and donor precision.

**Compute (dossier §14, estimates, not measurements):**

| Item | GPU-hours | ₹ |
|---|---|---|
| E2 core (one model) | 10 to 20 (A100-40GB) | 840 to 1,680 |
| Overhead | +30 to 100% | |
| Second family (L4) | +50 to 100% of inference cost | |

- Main cost drivers: donor passes; matched SC arms; hooked generation.
- All 11 RQ4 experiments are estimated at ₹8,000 to ₹19,300 (dossier §14) against about ₹10,000; they do not all fit. E2 is in bundle A (inference-first).
- **Storage (INFERENCE):** donor states are small (one position x layer band per key); consensus needs k runs' read-site states. Cache only the chosen band.

---

## 14. Falsification criteria and decision gates

**Preconditions:**

1. Compatibility gate passed (parity, identity patch, replay fidelity >99%, hooks fire during generation).
2. Alignment rate on discovery above a PI-set floor for D-GEN; F-EXEC proceeds only if it also clears the floor.
3. RQ4-E0 shows injected errors in model-written prefixes propagate above chance (dossier E0 falsification); otherwise E2 loses its target on these tasks.
4. Identity check: patching a run's own state into itself leaves outputs unchanged.
5. RQ1 format result known; if pointers dominate, re-scope (Open decision 2).

**Outcomes (margins PI-set):**

| Outcome | Criterion | Reading |
|---|---|---|
| Support H2 | Net rescue CI > 0; P1 CI > 0 at B*; random direction outside equivalence margin of self-donor; mismatched donor and non-read site lower | Oracle-free repair beats compute-matched sampling (L2) |
| Support L3 | Additionally probe propagation rises and mediation share is substantial (threshold PI-set; no literature threshold exists [MC]) | Mechanistic improvement claim |
| Falsify H2 | (a) net rescue not above 0, or (b) TOST shows equivalence to token-matched SC, or (c) random-direction patch within margin of self-donor (dossier E2) | Repair is compute, perturbation or nothing |
| Mode-switch reading | Rescue confined to items with large length shift; pass@1 at fixed tokens unchanged | Repair is a compute method |
| D13 support | Text-only ≈ both on hard bins and latent-only adds on easy bins (interaction CI excludes 0) | Channel division depends on difficulty |
| Inconclusive | CIs span 0 and margin | Report as underpowered |

---

## 15. Reproducibility checklist

- [ ] Generator seeds, split checksums, alignment parser versions released.
- [ ] Donor contexts (exact strings) logged per item and key.
- [ ] Probe weights, value-to-activation maps, gate thresholds, layer bands released.
- [ ] Sampling seeds for SC/BoN/consensus fixed and released.
- [ ] Compute ledger: every forward pass and token, per arm, per item.
- [ ] Unaligned-key lists released.
- [ ] Pre-registration (primary contrast P1, budget B*, margin) before test.
- [ ] Fresh-seed regeneration of test; independent re-run before "confirmed".

---

## 16. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Extra compute in disguise | Collapses into a compute method | Strict token-equivalent accounting; P1 at matched B |
| Mode switch | Rescue from longer output | Length monitor; pass@1 at fixed tokens |
| Donor inherits upstream errors (W-inclusive) | Low repair precision | S-only donor variant; report precision |
| Alignment failures (F-EXEC, GSM-Symbolic) | Missing data, bias toward easy items | Report alignment rate; analyse both exclusion conventions |
| Pointer or reconstruction format | Content patch cannot work | Stratify by RQ1 format; hand over to RQ4-E3 |
| Coherence damage from patching (Yuan) | Breaks exceed rescues | On-manifold check; subspace patch variant |
| Parser counts as tool use | Overclaim of oracle-free | Report parser as external structure explicitly |
| Abstract-level priors (Yuan, Goel, Nguyen-style method) | Baselines mis-specified | Full reads before freezing |
| Hybrid model limits | Recurrent carriage untouched | State limitation (DR-15) |

---

## 17. Open decisions for the PI

1. **Primary donor arm for pre-registration.** Options: self-donor; consensus donor; probe-gated re-encoding. Trade-off: self-donor is the cleanest "oracle-free recompute"; consensus is closest to SC (harder to beat, overlaps DR-12 consistency gating); re-encoding is cheapest but relies on a probe (DR-14 sensitivity).
2. **Pointer contingency.** If RQ1 shows pointer-like values: (a) run E2 as a predicted null; (b) pause E2 and prioritise RQ4-E3. Trade-off: informative null vs budget.
3. **Cost conversion c and budget B*.** Options: measured wall-clock ratio; FLOP ratio; count prefill tokens as decode tokens (conservative). Trade-off: fairness vs simplicity; a conservative c makes the self-donor harder to win.
4. **Oracle arms.** Report oracle-located and oracle-valued repairs as labelled ceilings, or omit (dossier §16 item 9). Trade-off: calibration vs risk of being read as the result.
5. **Second task.** F-EXEC (natural code, harder alignment) vs GSM-Symbolic (natural language math, hardest alignment) vs both. Trade-off: external validity vs alignment risk and cost.
6. **D13 scope.** Full channel x difficulty grid, or only on D-GEN. Trade-off: cost vs generality of the channel claim.
7. **Relation to DR-12.** Run E2 regardless, or only if the PROG-E2 rule selects a repair arm. Trade-off: speed vs governance consistency.
8. **Equivalence margin and mediation threshold** (dossier §16 item 14). Set from pilots or a priori.

---

## 18. References used

Labels carried from the dossier and notes; links as given there.

- Mehrafarin, Parekh, Konstas 2026, When Chain-of-Thought Fails, the Solution Hides in the Hidden States. [arXiv HTML](https://arxiv.org/html/2604.23351). FULL (numbers); venue UNVERIFIED.
- Biran, Gottesman, Yang, Geva, Globerson 2024, Hopping Too Late. [arXiv 2406.12775](https://arxiv.org/abs/2406.12775). ABSTRACT.
- Sakarvadia et al. 2023, Memory Injections. [arXiv 2309.05605](https://arxiv.org/abs/2309.05605). ABSTRACT.
- Yuan, Su, Zhang, Nian, Zhao 2026, Hidden Error Awareness in Chain-of-Thought Reasoning. [arXiv 2605.09502](https://arxiv.org/abs/2605.09502). ABSTRACT.
- Sun, Stolfo, Sachan 2025, Probing for Arithmetic Errors in Language Models. [arXiv HTML](https://arxiv.org/html/2507.12379v1). FULL.
- Goel, Bandyopadhyay, Shenk 2026, The Knowing-Saying Gap. [arXiv 2608.07528](https://arxiv.org/abs/2608.07528). ABSTRACT.
- Huang et al. 2023, Large Language Models Cannot Self-Correct Reasoning Yet. [arXiv 2310.01798](https://arxiv.org/abs/2310.01798). FULL (numbers).
- Jia & Mu 2026, From Decorative to Load-Bearing. [arXiv 2609.25366](https://arxiv.org/abs/2609.25366). ABSTRACT.
- Phan et al. 2026, Decoding the Critique Mechanism in Large Reasoning Models. [arXiv 2603.16331](https://arxiv.org/abs/2603.16331). ABSTRACT.
- Tyen et al. 2024, LLMs cannot find reasoning errors, but can correct them given the error location. [arXiv 2311.08516](https://arxiv.org/abs/2311.08516v3). ABSTRACT.
- Kudo et al. 2024, LLMs Faithfully and Iteratively Compute Answers During CoT. [arXiv 2412.01113](https://arxiv.org/abs/2412.01113). ABSTRACT.
- Panda, Kadasi, Upperwal, Singh 2026, When LLMs Stop Following Steps. [arXiv 2605.00817](https://arxiv.org/abs/2605.00817). ABSTRACT.
- Snell, Lee, Xu, Kumar 2024, Scaling LLM Test-Time Compute Optimally. [arXiv 2408.03314](https://arxiv.org/abs/2408.03314). ABSTRACT.
- Stroebl, Kapoor, Narayanan 2024, The Limits of Inference Scaling Through Resampling. [arXiv 2411.17501](https://arxiv.org/abs/2411.17501v1). ABSTRACT.
- Shalev Merin 2026, Copied, Mixed or Computed? [arXiv 2610.28498](https://arxiv.org/abs/2610.28498). ABSTRACT.
- Miller, Chughtai, Saunders 2024, Transformer Circuit Faithfulness Metrics Are Not Robust. [arXiv HTML](https://arxiv.org/html/2407.08734v1). FULL.
- McGrath et al. 2023, The Hydra Effect. [arXiv 2307.15771](https://arxiv.org/abs/2307.15771v1). ABSTRACT.
- Rushing & Nanda 2024, Explorations of Self-Repair in Language Models. [arXiv 2402.15390](https://arxiv.org/abs/2402.15390v2). ABSTRACT.
- Vogels et al. 2025, In-Distribution Steering. [arXiv HTML](https://arxiv.org/html/2510.13285v1). FULL summarised.
- Nguyen, Pham & Nguyen, EMNLP 2026 (probe-guided prefix resampling). Named in the brief (DR-13); not in the dossier; content UNVERIFIED here.
- CRUXEval, LiveCodeBench execution split, REval, GSM-Symbolic, IFEval, MMLU-Pro, tinyBenchmarks: named in the brief or dossier; details UNVERIFIED here.
- Programme decision register DR-05, DR-12, DR-13, DR-14, DR-15, DR-16 (29 Nov 2026): content from the 1 Dec brief; document not read in this session.
