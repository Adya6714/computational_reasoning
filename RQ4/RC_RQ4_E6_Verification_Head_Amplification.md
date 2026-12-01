# RC Programme, RQ4-E6: Verification-head amplification (Design document)

- **Date:** 1 December 2026
- **PI:** Adya Srivastava
- **Status:** Design for PI review. In the RQ4 registry by PI instruction (1 Dec 2026). Not approved to run; nothing frozen; no compute spent; no repository touched.
- **Skills:** Experimental Designer skill protocol followed (loaded by the coordinating session)
- **Source basis:** RQ4 dossier (27 Nov 2026) sections 3, 8, 9, 11 (D6), 12, 13.0, 13 (E6), 14, 15; RQ4 notes [CW], [IV], [ET], [MC], [BG]; shared brief of 1 Dec 2026. The Projects tool was not available in this session, so the 29 Nov decision register is cited only as summarised in the brief.

---

## 0. At a glance

- **Claim (if it succeeds):** scaling up a small, independently localized set of "verification" attention heads raises the rate of corrective (wrong to right) revisions and pass@1 at a fixed token budget, beyond same-layer random heads, prompts and compute-matched sampling (target L2, stretch L3).
- **Question:** are verification heads a lever for reliability, or only a lever for verification-looking text?
- **RQ4 link:** first half of RQ4 ("can interventions improve reliability"); mechanism = heads that attend from a candidate answer or check position back to earlier steps.
- **Benchmarks:** D-GEN injected-error variants (prompt channel and forced model-written prefix), F-EXEC traced execution, a CountDown-style task for a Lee et al. bridge; GSM-Symbolic and MATH-Perturb P-Hard as external anchors.
- **Model class:** a reasoning model with visible self-verification (Qwen3-8B thinking on, or Olmo 3 7B Think); model not chosen (DR-05).
- **Training:** no. Inference-only head scaling.
- **Estimated cost:** 6 to 12 A100-40GB GPU-hours, about ₹500 to ₹1,010 (dossier §14, INFERENCE), before second family and 30 to 100% overhead.
- **Biggest risk:** amplification raises confirmatory checking and token count but not corrections (Kang et al. pattern), or raises harmful right-to-wrong flips (Huang et al. pattern). Governance risk: DR-15 defers verification heads.

## 1. The claim

Evidence levels follow the dossier's proposed 4-level standard (§7.2, HYPOTHESIS, not frozen).

**If H6 is supported, by level reached:**
- **L1 (behaviour change):** amplifying the identified heads changes corrective-flip rate and pass@1 at fixed tokens on held-out D-GEN/F-EXEC items, with rescue and break counts reported per item.
- **L2 (mechanism-specific behaviour change):** the effect exceeds same-layer random heads at the same alpha, exceeds amplification of non-verification heads found by the same pipeline, and exceeds a "check your work" prompt and token-matched self-consistency (SC). This is the realistic target.
- **L3 (mechanistic improvement):** additionally, (a) the heads were localized by a method different from the intervention (patching on a contrast set, not scaling), (b) amplification increases attention from check positions to the erroneous step's value tokens (pre-registered internal signature), and (c) ablating the downstream readers of the amplified heads removes most of the gain (mediation, with direct and total effects reported).
- **L4 (generalized):** not targeted here. L4 would need the same head set (or the same localization recipe) to work on a second task family and a second model family; E6 only runs a second family on the winning cell. Any L4 claim would come through RQ4-E10.

**If H6 fails:**
- If suppression (alpha < 1) removes verification but amplification does not add corrections, we can claim "verification heads are necessary but not sufficient for correction" on these tasks. That extends Lee et al.'s necessity result (ABSTRACT) to a pretrained reasoning model and supports Kang et al.'s view (FULL) that reflection is mostly confirmatory.
- If amplification raises verification text and token count only, we can claim the heads control a behaviour, not a computation (consistent with the "behaviour-level steering" pattern in dossier §9.3).

**What E6 can never claim:**
- That the model "verifies better" in a general sense; the evidence is limited to rule-countable revisions on tasks with programmatic ground truth.
- That any gain is a new capability; at best it is better use of existing machinery.
- Anything about textual-step critics (ProcessBench setting) as a primary result.

## 2. Scientific question and hypotheses

**Question:** if a few heads are necessary for self-verification, does amplifying them raise accuracy, or only the frequency of verification text?

**Primary hypothesis (HYPOTHESIS, not approved):**
- **H6:** amplifying identified verification heads raises the corrective-flip rate and pass@1 at fixed tokens, relative to same-layer random heads at the same alpha.

**Competing hypotheses and distinguishing predictions:**

| Hypothesis | Mechanism story | Corrective flips | Confirmatory count | Pass@1 at fixed tokens | Break rate | Same-layer random heads |
|---|---|---|---|---|---|---|
| H6 (lever) | Heads route evidence from earlier steps into the check | Up | May rise | Up | Flat or small rise | No effect or smaller |
| H6-alt-a (confirmatory) | Heads drive the verification ritual, not error detection | Flat | Up | Flat | Flat | Smaller effect on text |
| H6-alt-b (length) | Gains come from extra tokens spent | Up only at unmatched tokens | Up | Flat at matched tokens | Flat | Similar if length also rises |
| H6-alt-c (harm) | Amplified checking overturns correct answers | Up a little | Up | Flat or down | Up, above rescue | n/a |
| H6-alt-d (non-specific perturbation) | Any head scaling in those layers perturbs into longer reasoning | Up | Up | Up | Flat | Similar effect |
| H6-alt-e (task artefact) | Lee et al.'s heads are specific to a mode-collapsed CountDown model | No identifiable head set in a general model | n/a | n/a | n/a | n/a |

H6-alt-d is the main reason the same-layer random-head control is primary rather than secondary.

## 3. How it associates to RQ4

- **RQ4:** "Can interventions on the underlying computational mechanisms improve reasoning reliability, and do these improvements generalize?"
- **Which half:** mainly the first half (can an intervention improve reliability). The generalization half enters only through held-out templates, a second task, and a second family on the winning cell.
- **Mechanism intervened on:** attention heads that read earlier steps from a candidate answer or a verification trigger position (verification heads in Lee et al.; thought-anchor heads in Bogdan et al.; both ABSTRACT [CW]).

**Dependencies:**
- **RQ1** ("What computational information and state do language models internally represent, and how are these representations organized?"): weak. Needed only for the intermediate-value probes used as an optional internal signature.
- **RQ2** ("How do language models transform, update, maintain, and use computational information during multi-step reasoning?"): read heads that attend back to earlier steps; E6 reuses RQ2 localization tooling.
- **RQ3** ("How do computational errors arise, persist, and propagate, and under what conditions are they detected, corrected, bypassed, or recovered from?"): strong. E6 needs RQ3 recovery events (where the model corrects an injected or natural error) to build the localization contrast set. Dossier §15.1 lists E6 as "overlaps RQ3".
- **Other RQ4 experiments:** RQ4-E0 (D-GEN injected-error variants, baseline curves); RQ4-E1 (if the error-awareness arm shows a lever, E6 and E1 overlap); RQ4-E7 (E6 is a candidate arm only if it passes its own gate); RQ4-E10 (transfer, only if E6 reaches L2).

**Conflicts with the 29 Nov decision register (flagged, not resolved):**
- **DR-15 defers verification heads.** E6 directly conflicts. Positioning proposed for PI decision: keep E6 in the registry as a low-cost diagnostic that can be activated only if (a) the PI lifts the deferral or (b) RQ3 or PROG-E2 show that natural recoveries pass through identifiable heads. E6 should not be a headline for Paper B under the current register.
- **DR-14 rejects steering error-awareness directions as a contribution.** The dossier's optional Phan-style "critique vector" arm is a steering-direction intervention close to that rejected item. This document keeps it only as an optional, labelled replication arm and recommends dropping it unless the PI wants it (Open decision 3).
- **DR-13** requires pass@1 at fixed tokens vs compute-matched SC/best-of-N and Nguyen, Pham & Nguyen (EMNLP 2026) probe-guided prefix resampling, plus mediation, OOD and rescue/break accounting. All are built into §7 and §9.
- **DR-12** (Paper B arm chosen by a pre-declared rule on PROG-E2's outcome): E6 is eligible as the Paper B arm only if that rule selects a verification or recovery mechanism.

## 4. Evidence base

**What the literature shows (labels carried from the dossier):**
- Disabling as few as three "previous-token heads" turns off self-verification in a CountDown model trained with the R1 recipe; necessity only, single task, mode-collapsed model (Lee, Sun, Wendler, Viégas, Wattenberg 2025, 2504.14379, ABSTRACT [CW]).
- A "critique vector" is reported to improve error detection and test-time scaling without training; injected arithmetic errors often do not prevent correct final answers even without verbalised correction (Phan et al. 2026, 2603.16331, ABSTRACT [IV]). Numbers, models and controls not retrieved.
- Specialized heads attend from later sentences to high-impact "anchor" sentences; observational (Bogdan, Macar, Nanda, Conmy 2025, 2506.19143, ABSTRACT [CW]).
- Over 90% of reflections in long CoT are confirmatory; corrective reflections usually under 2%; training for reflection mainly improves first answers (Kang et al. 2025, 2510.08308, FULL [IV]). Note: Kang et al. extracted candidate answers with gpt-oss-120b (94% of 426 human-checked correct) and verified by rules [IV]. E6 must not use an LLM for extraction (programme rule).
- Intrinsic self-correction does not improve reasoning without oracles; on CSQA about 39.8% of changes are correct-to-incorrect (Huang et al. 2024, 2310.01798, FULL [IV]).
- Ablating emergent reasoning heads has mixed-sign effects: 7B ablation raised AIME'24 40.0 to 53.3; halving GSM8K-GRPO heads cut AIME'24 13.3 to 3.3 but raised MATH 56 to 63 (Park et al. 2025, 2509.25758, FULL first ~40% [ET]).
- L18 key scaling in Yan et al. moves leaked-item accuracy by -3.8 / +4.4 with no systematic clean-data effect (2601.11061, FULL [ET]): an existence proof that scaling a component can move behaviour bidirectionally, in a different setting.

**Closest competing work:** Lee et al. 2025 (necessity); Phan et al. 2026 (critique vector, may already occupy the amplification direction).

**Residual gap (INFERENCE):** nobody found has shown that amplifying (sufficiency direction) verification heads improves accuracy, with corrective-flip accounting, random-head controls and compute matching ([CW] line 143).

**Novelty risk:** Medium (dossier §12). Phan et al. may already report the amplification result; their full text has not been read. A Literature Scout pass on verification heads is listed as missing (dossier §16 item 17). "Thought Branches" is an unlocated lead (UNVERIFIED).

## 5. Design overview

- **Estimand (primary candidate, PI to decide):** difference in pass@1 at a fixed token budget between "identified heads at alpha*" and "same-layer random heads at alpha*", on held-out confirmation items.
- **Co-primary candidate:** difference in corrective-flip rate per item between the same two arms.
- **Unit of randomization:** item (generator seed). Each item is run under every arm (within-item design), with the same decoding seeds across arms.
- **Unit of analysis:** item, with template as a clustering level; for sampled decoding, item x sample nested within item.
- **Factors:** head set (identified, same-layer random draws, non-verification identified-pipeline heads, none); alpha (grid); task (D-GEN, F-EXEC, CountDown-style); error channel (none, injected in prompt, injected in forced model-written prefix); thinking mode (on; off as a baseline only, Open decision 5).

| Comparison | Arms | Rules out |
|---|---|---|
| Primary | Identified heads alpha* vs same-layer random heads alpha* | Non-specific perturbation (H6-alt-d) |
| Specificity | Identified vs non-verification heads from the same localization pipeline | "Any localized head works" |
| Necessity replication | alpha in {0, 0.5} on identified heads | Failure to find the right heads (positive control for localization) |
| Compute | Identified alpha* vs token-matched SC, best-of-N with programmatic verifier, Nguyen-style probe-guided prefix resampling | Added compute or selection (H6-alt-b) |
| Prompting | Identified alpha* vs "check each intermediate value" prompt vs thinking on | Equal-cost prompting |
| Harm | Break rate vs rescue rate within the identified arm | H6-alt-c |
| Mediation (L3) | Identified alpha* with downstream readers ablated vs not | Gain not routed through the heads' readers |

## 6. Benchmarks and ground truth

**Suites (all Proposed):**
- **D-GEN** (primary): procedural assignment chains (v = d, v = d ± v, single-digit values, distractors) with every intermediate value computed by executor; second independent implementation checks a sample. Injection hooks give a wrong value at step k in (i) the prompt and (ii) a forced model-written prefix, with downstream consequences recomputed. Write-to-read distance and width/depth dials allow stratification.
- **F-EXEC** (second task, different value type): traced Python execution from CRUXEval, LiveCodeBench execution split (date-split) and REval; ground truth by sys.settrace plus a second tracer; inputs re-sampled for contamination control. Injected wrong variable state in a forced prefix.
- **CountDown-style task** (bridge to Lee et al.): procedural target-number puzzles with solver ground truth. Reasoning Gym may contain a suitable generator (UNVERIFIED); otherwise a small in-house generator.
- **External anchors:** GSM-Symbolic and GSM-NoOp (UNVERIFIED details [BG]); MATH-Perturb P-Hard (279 items, ABSTRACT [BG], underpowered for small effects).
- **Not primary:** ProcessBench (labels textual steps; critic setting; [BG] says it cannot alone support a mechanistic claim). Optional side test only.

**Ground truth:** programmatic only. Correctness of each written intermediate value is checked against executor state. No LLM produces labels or judges outputs.

**Splits:**
- **Discovery split:** used for head localization, alpha selection, layer choice and parser debugging. Templates T_disc.
- **Confirmation split:** fresh generator seeds on T_disc templates; primary test, touched once after pre-registration.
- **Held-out templates:** templates never used in discovery (different chain shapes, different distractor patterns).
- **OOD:** longer chains (more steps than discovery), F-EXEC functions from a later LiveCodeBench date window, external anchors.

**Leakage prevention:** template IDs and generator seeds logged; no confirmation item shares a template-seed pair with discovery; the head set and alpha are frozen (by PI) before confirmation is generated.

**Contamination control:** regenerate fresh instances for the final run; F-EXEC input re-sampling; GSM-Symbolic templates derive from GSM8K test (INFERENCE [BG]), so it is an anchor, not evidence of mechanism.

**Item counts (ranges, to be fixed by pilot):**
- Localization contrast set: about 200 to 500 recovery and non-recovery events per task (enough to rank heads; pilot decides).
- Confirmation: about 300 to 1,000 items per task-channel cell; see §13 for the sensitivity table.
- Natural recovery events may be rare (Kang et al.: corrective reflections usually under 2%); injected-error items are the main source of correction opportunities.

## 7. Controls and baselines

| Control or baseline | Alternative explanation it rules out |
|---|---|
| Same-layer random heads, same count, same alpha (at least 5 draws, Proposed) | Any perturbation in those layers lengthens or changes reasoning (H6-alt-d) |
| Random heads in other layers (one draw set) | Layer-only effect (Hase et al., FULL [ET], localization need not predict edit site) |
| Non-verification heads from the same pipeline (bottom-ranked by causal score but matched in attention entropy) | Pipeline selects "important-looking" heads generally |
| alpha < 1 (0 and 0.5) | Localization failure; replicates Lee et al.'s necessity as a positive control |
| alpha = 1 with hooks on | Hook or numerical artefacts |
| "Check each intermediate value" prompt; restate-the-question prompt (B-common) | Equal-cost prompting does as well |
| Thinking on vs off (where available) | Generic reasoning mode |
| Self-consistency and best-of-N with programmatic verifier at matched tokens | Selection and added compute |
| Nguyen, Pham & Nguyen probe-guided prefix resampling (DR-13) | Probe-guided resampling does as well without touching heads |
| Budget-forcing control: append a fixed "Wait" continuation at the same token budget (s1-style, UNVERIFIED [IV]) | Extra verification text alone, without head change |
| Length-matched evaluation (pass@1 at fixed token budget) | Gains only from longer outputs (H6-alt-b) |
| Optional Phan-style critique vector with norm-matched random direction | Replication of a closest-work claim; conflicts with DR-14 (Open decision 3) |

## 8. Interventions and implementation

**Step A: localization (discovery split only).**
1. Build a contrast set from RQ3 recovery events and D-GEN injected-error runs: pairs of prefixes that differ only in whether a later check corrects the injected error (recovered vs propagated), and clean vs corrupted runs where the corrupted run has the wrong written value.
2. Candidate filter (cheap): heads whose attention from verification-trigger tokens or candidate-answer tokens to the token span of the erroneous step exceeds a threshold. Trigger tokens are a fixed lexicon chosen before discovery ("Wait", "check", "verify", "let me", "double-check", plus "=" positions on restated values); lexicon frozen by PI.
3. Causal ranking (independent of the intervention): activation patching of each candidate head's output from the recovered run into the propagated run (and the reverse), measuring change in logit difference for the correct vs injected value at the next revision point, using teacher-forced prefixes. Attribution patching (AtP) may pre-screen if the head count is large.
4. Select the top-K heads (K a small grid, for example 3, 6, 12; Proposed) by causal score on discovery.

**Step B: amplification.**
- Operation: scale the head's contribution before the output projection by alpha (multiply the head's slice of the attention output, i.e. the input to o_proj, by alpha). Alternative operator (secondary): scale the head's query-key logits (Yan-style key scaling), which changes routing rather than magnitude.
- alpha grid (Proposed): {0, 0.5, 1, 1.25, 1.5, 2, 3}. Values above 1 test sufficiency; below 1 replicate necessity.
- Positions: (i) all generated positions; (ii) only at trigger and candidate-answer positions (gated by the frozen lexicon and rule parser). Gating is label-free because it uses only the model's own text.
- alpha*, K and position mode are chosen on discovery by the pre-declared criterion (corrective-flip rate subject to break rate not exceeding rescue rate), then frozen by the PI.

**On-manifold checks:** Mahalanobis distance of post-intervention residual stream activations in PCA space vs the unintervened distribution (after Vogels et al., FULL summarised [MC]); perplexity of generated text under the unintervened model; repetition and loop rate. Report these across the alpha grid; flag any alpha whose activations leave the natural range.

**Mediation (L3 arm, confirmation split):** identify downstream readers of the amplified heads by path patching (heads and MLPs whose input from the amplified heads carries the effect). Under amplification, ablate those readers with two ablation types (mean and resample, Miller et al., FULL [MC]). Report total effect, direct effect and the share of the gain removed.

## 9. Measurements

All rule-based, no AI judge.

- **Candidate answers and revisions (rule parser):**
  - A candidate answer is any match of the pre-declared final-answer patterns (for example "answer is N", boxed values, "= N" on the queried variable) or any written value for a tracked variable v.
  - A revision is a later written value for the same variable or answer slot.
  - Each revision is classed by executor ground truth: **corrective** (wrong to right), **confirmatory** (same value restated), **harmful** (right to wrong), **wrong-to-wrong** (wrong to a different wrong value).
  - A reflection segment is the text between successive candidate answers (Kang et al.'s definition) or after a trigger token; its class is the class of the revision that ends it, or "no revision".
  - Parser validity: the PI or a human annotator checks a stratified sample (for example 200 segments, Proposed); report agreement. No LLM in this loop.
- **Pass@1 at fixed token budget:** accuracy of the final answer when generation is cut at budget B (several budgets, Proposed: B1 near the unintervened median length, B2 at its 90th percentile). Unfinished answers count as wrong.
- **First-answer accuracy:** accuracy of the first candidate answer (Kang et al. show training gains land here).
- **Corrective-flip rate:** corrective revisions per item with an error opportunity.
- **Rescue and break:** per item, wrong to right vs unintervened (rescue) and right to wrong (break), at the same decoding seed.
- **Tokens generated; extra forward passes; wall-clock.**
- **Internal signature (L3):** attention mass from trigger/candidate positions to the erroneous step's value tokens, per identified head, before vs after amplification; selectivity: the same quantity toward non-erroneous steps.
- **Mediation share:** (gain under amplification minus gain with readers ablated) divided by gain under amplification; total and direct effects reported.
- **Side effects:** KL to the unintervened model on neutral text; perplexity, repetition and loop rate; unparseable-answer rate; IFEval and MMLU-Pro or tinyBenchmarks subsets (UNVERIFIED details [BG]) on the winning cell only.
- **e/G\*:** not applicable unless a learned variant is added (it is not in this design).

## 10. Analysis plan

- **Primary outcome and contrast:** pass@1 at budget B1, identified heads at alpha* vs same-layer random heads at alpha* (mean over random draws), on confirmation items. Paired, item-clustered bootstrap (10,000 resamples), clustering by template.
- **Co-primary (PI to decide whether co-primary or secondary):** corrective-flip rate, same contrast.
- **Secondary:** identified vs token-matched SC; vs prompting; vs probe-guided prefix resampling; break vs rescue; first-answer accuracy; confirmatory count; alpha dose-response.
- **Statistical model:** mixed-effects logistic regression of correctness on arm x alpha with random intercepts for item and template (and decoding sample where sampled). Bootstrap CIs are the primary report; the model is a robustness check.
- **Multiple comparisons:** Holm over the alpha grid and K grid where reported on confirmation; selection on discovery is not corrected because it is not tested there.
- **Nulls:** TOST for "identified = random" and "identified = SC" with an equivalence margin the PI sets in advance (dossier example: ±3 points; not decided).
- **Robustness:** two ablation types for mediation; second operator (key scaling); gated vs ungated positions; thinking on vs off; budgets B1 and B2; parser variants (strict vs lenient patterns).
- **Figures:** (1) corrective, confirmatory and harmful revision counts vs alpha for identified and random heads; (2) pass@1 vs token budget curves per arm; (3) rescue vs break scatter per arm; (4) attention-to-error mass vs alpha; (5) mediation bar chart with direct and total effects.

## 11. What we have to build (PROPOSAL)

Suggested paths under the reasoning-computation repo; nothing created.

| Item | Path (PROPOSAL) | Notes |
|---|---|---|
| Recovery contrast-set builder | rc/rq4/e6/contrast_set.py | Pairs recovered vs propagated prefixes from D-GEN injections and RQ3 events |
| Trigger lexicon and rule parser | rc/rq4/e6/revision_parser.py, configs/e6/lexicon.yaml | Candidate answers, revisions, class by executor ground truth; unit tests on hand-built traces |
| Head localization | rc/rq4/e6/localize_heads.py | Attention filter plus per-head activation patching (nnsight); AtP pre-screen |
| Head-scaling hook | rc/common/hooks/head_scale.py | Plain PyTorch forward pre-hook on o_proj input; per-head alpha; gated mode |
| Key-scaling hook (secondary) | rc/common/hooks/key_scale.py | Scales selected heads' keys |
| Random head sampler | rc/rq4/e6/random_heads.py | Same-layer and other-layer draws, seeded |
| Mediation runner | rc/rq4/e6/mediation.py | Path patching for readers; mean and resample ablation |
| Generation harness with budget cut | reuse rc/common/gen/hooked_generate.py | Hooked HF generation; vLLM for unhooked SC baselines |
| Baselines | reuse rc/common/baselines/ (prompts, SC, BoN, probe-guided resampling) | Probe-guided resampling needs an error probe from RQ3/E1 |
| Analysis | rc/rq4/e6/analysis.ipynb, rc/common/stats/bootstrap.py, tost.py | Item-clustered bootstrap; TOST; Holm |
| Configs | configs/e6/*.yaml | alpha grid, K grid, budgets, seeds |

**Reused from shared infrastructure:** RQ4-E0 / PROG-E0 compatibility gate and baseline sweep; D-GEN and F-EXEC generators with injection hooks; common hooks, generation harness and statistics modules.

## 12. Tools and models

- **Plain PyTorch forward hooks on Hugging Face models:** ground-truth path for head scaling (DR-16, Proposed).
- **nnsight:** activation patching and path patching for localization and mediation.
- **vLLM:** hook-free SC and best-of-N baselines; check parity with HF outputs in the compatibility gate.
- **pyvene:** not needed (no DAS).
- **TransformerLens / SAELens / circuit-tracer:** not core.
- **Stats:** item-clustered bootstrap, mixed-effects models, TOST, Holm.

**Compatibility gate before any research compute:** parity of hooked vs unhooked logits, identity patch (alpha = 1) leaves outputs unchanged, replay fidelity above 99%, hooks fire during generation.

**Model notes:**
- **Qwen3-8B:** plain GQA transformer; thinking toggle; verification text is visible in thinking traces. Long traces raise SC cost. With GQA, scaling a query head's output is well defined; scaling keys affects all query heads sharing that KV head, so the key-scaling operator is coarser.
- **Qwen3.5-9B (hybrid Gated DeltaNet):** attention-only interventions reach only 8 of 32 layers. If verification is carried by recurrent layers, E6 cannot reach it. Not recommended as the E6 model.
- **Olmo 3 7B Think:** a reasoning model with stage checkpoints; would let E6 ask whether verification heads appear at SFT or RLVR (overlaps RQ4-E8, also deferred by DR-15).
- **Small Qwen (debug only):** pipeline validation; mechanisms may differ.
- **Tokenization:** digit tokenization differs between Qwen and Olmo; the rule parser must operate on decoded text, not token IDs.

## 13. Power, feasibility and compute

**Sensitivity (INFERENCE, back-of-envelope McNemar approximation from dossier §13.0; pilots replace these):**

| Discordant-pair rate | Detectable paired difference (80% power, alpha 0.05) | Approximate items needed |
|---|---|---|
| 20% | 10 points | about 160 |
| 20% | 5 points | about 630 |
| 10% | 5 points | about 310 |

- Corrective-flip events are rare (Kang et al.: usually under 2% of reflections, FULL [IV]), so the co-primary flip-rate contrast is likely underpowered on natural errors; injected-error items raise the opportunity rate. A pilot (about 100 to 200 items per task at three alpha values) is needed to measure discordance and flip base rates.
- MATH-Perturb P-Hard (279) is underpowered for small effects; anchor only.

**Compute (estimates, not measurements):**
- Dossier §14.1: E6 at 6 to 12 A100-40GB GPU-hours, about ₹500 to ₹1,010. Main drivers: alpha grid and longer outputs under amplification.
- Second family on the winning cell: add roughly 50 to 100% of inference cost.
- Debugging and idle overhead: plan 30 to 100% on top.
- Plausible all-in range (INFERENCE): about ₹800 to ₹2,500.
- **Budget context:** about ₹10,000 JarvisLabs credits; all 11 RQ4 experiments are estimated at ₹8,000 to ₹19,300 (dossier §14), so they do not all fit. E6 falls in the dossier's "bundle C" (E0 + E1 + E6 + E8, about ₹2,100 to ₹4,400).
- **Storage:** cached attention patterns for the contrast set are the largest item; store only head-level summaries for trigger positions (tens of GB at most, INFERENCE); generated traces are small.

## 14. Falsification criteria and decision gates

**Preconditions (must pass before confirmation):**
1. Compatibility gate passes on the chosen model.
2. Parser agreement with human check meets a PI-set level.
3. Localization positive control: alpha = 0 on identified heads reduces verification behaviour (revision rate) more than alpha = 0 on same-layer random heads on discovery. If it fails, no verification-head set exists in this model by this method; stop and report (supports H6-alt-e).
4. Unintervened model shows a non-trivial number of error opportunities per item (injected errors are present in its context).

**Outcomes on confirmation:**
- **Support (L2):** identified heads beat same-layer random heads on pass@1 at fixed tokens with a CI excluding zero, beat token-matched SC or are additive to it, and break rate stays below rescue rate.
- **Support (L3):** L2 plus the pre-registered attention-to-error signature rises and mediation removes a PI-set share of the gain (no literature threshold exists [MC]).
- **Contradict:** identified vs random within the TOST margin at matched tokens (H6 falsified, per dossier), or break rate exceeds rescue rate (H6-alt-c), or gains vanish at matched tokens while present at unmatched tokens (H6-alt-b).
- **Inconclusive:** CIs span both the margin and zero; report as underpowered with the pilot discordance rate; do not upgrade.

## 15. Reproducibility checklist

- [ ] Model identifiers and weight hashes; tokenizer version; chat template.
- [ ] Generator code, template IDs and seeds for every split; checksums of frozen splits.
- [ ] Trigger lexicon, parser version and human-check sample with agreement.
- [ ] Contrast-set construction script and seeds.
- [ ] Head rankings, selected head sets, random draws (seeds), alpha* and K, frozen before confirmation.
- [ ] Decoding settings (temperature, top-p, budgets) and decoding seeds shared across arms.
- [ ] Forward-pass and token counts per arm for compute accounting.
- [ ] Pre-registration of primary metric, contrast and TOST margin before confirmation.
- [ ] Release code, head masks and analysis notebooks; an independent re-run (fresh seed, second session) before any result is called confirmed.

## 16. Risks

| Risk | Likelihood (INFERENCE) | Mitigation |
|---|---|---|
| No identifiable verification-head set in a general reasoning model (Lee et al. used a mode-collapsed CountDown model) | Medium | Localization positive control; CountDown-style bridge task; stop rule |
| Corrective events too rare for power | High on natural errors | Injected-error items; pilot base rates; co-primary on pass@1 |
| Amplification increases length and loops | Medium | Fixed-token evaluation; loop-rate monitoring; gated positions |
| Phan et al. already report the amplification result | Unknown | Full read of 2603.16331 before novelty claims |
| Parser misclassifies revisions in free-form thinking text | Medium | Human-checked sample; strict and lenient variants; restrict to tracked variables |
| Mixed-sign ablation effects (Park et al.) | Medium | Report per-task and per-head effects, not only averages |
| Governance: DR-15 deferral | Certain | Keep as diagnostic; activate only on PI decision |

## 17. Open decisions for the PI

1. **Activate E6 despite DR-15?** Options: keep deferred (design only); activate as a cheap diagnostic after RQ3 recovery events exist; activate only if the DR-12 rule selects a recovery mechanism. Trade-off: low cost and a clean sufficiency test vs register discipline and focus.
2. **Primary metric:** pass@1 at fixed tokens alone; corrective-flip rate co-primary; rescue minus break. Trade-off: power vs closeness to the scientific question.
3. **Phan-style critique-vector arm:** drop; keep as a labelled replication arm. Trade-off: a direct comparison with the closest work vs conflict with DR-14 and extra compute.
4. **Operator:** head-output scaling only; add key scaling. Trade-off: cleaner interpretation vs coverage of routing effects.
5. **Thinking mode:** run E6 with thinking on only (verification visible) vs both. Trade-off: realism vs doubled cost.
6. **Model:** Qwen3-8B vs Olmo 3 7B Think (ties E6 to E8). Trade-off: tooling vs stage-checkpoint linkage.
7. **TOST margin and mediation threshold:** set a priori vs from pilot. No literature-validated threshold exists.
8. **Full reads first:** read Lee et al. 2504.14379 and Phan et al. 2603.16331 in full before freezing anything. Trade-off: time vs avoiding a duplicated or mis-specified design.

## 18. References used

All labels carried from the RQ4 dossier and notes; links as given there.

- Lee, Sun, Wendler, Viégas, Wattenberg 2025, self-verification in a CountDown model (title not given in notes), arXiv 2504.14379, [arXiv](https://arxiv.org/abs/2504.14379). ABSTRACT [CW].
- Phan, Nguyen, Le, Chen, Ji, Doan 2026, Decoding the Critique Mechanism in Large Reasoning Models, arXiv 2603.16331, [arXiv](https://arxiv.org/abs/2603.16331). ABSTRACT [IV].
- Bogdan, Macar, Nanda, Conmy 2025, Thought Anchors, arXiv 2506.19143, [arXiv](https://arxiv.org/abs/2506.19143). ABSTRACT [CW].
- Kang, Deng, Xiao, Mo, Lee, Bing 2025, First Try Matters, arXiv 2510.08308, [HTML](https://arxiv.org/html/2510.08308v1). FULL [IV].
- Huang, Chen, Mishra, Zheng, Yu, Song, Zhou 2023, Large Language Models Cannot Self-Correct Reasoning Yet, ICLR 2024, [arXiv](https://arxiv.org/abs/2310.01798). FULL (numbers) [IV].
- Park, Jeong, Kang 2025, Thinking Sparks!, arXiv 2509.25758, [HTML](https://arxiv.org/html/2509.25758v1). FULL (first ~40%) [ET].
- Yan et al. 2026, Spurious Rewards Paradox, arXiv 2601.11061, [HTML](https://arxiv.org/html/2601.11061). FULL [ET].
- Hase, Bansal, Kim, Ghandeharioun 2023, Does Localization Inform Editing?, [arXiv](https://arxiv.org/abs/2301.04213). FULL [ET].
- Miller, Chughtai, Saunders 2024, Transformer Circuit Faithfulness Metrics Are Not Robust, [HTML](https://arxiv.org/html/2407.08734v1). FULL [MC].
- Vogels et al. 2025, In-Distribution Steering, [HTML](https://arxiv.org/html/2510.13285v1). FULL summarised [MC].
- McGrath et al. 2023, The Hydra Effect, [arXiv](https://arxiv.org/abs/2307.15771v1); Rushing, Nanda 2024, Explorations of Self-Repair, [arXiv](https://arxiv.org/abs/2402.15390v2). ABSTRACT [MC].
- Muennighoff et al. 2025, s1: Simple test-time scaling, arXiv 2501.19393 (no link in notes). UNVERIFIED [IV].
- Wang et al. 2022, Self-Consistency, arXiv 2203.11171 (no link in notes). UNVERIFIED [IV].
- Zheng et al. 2024, ProcessBench, [arXiv](https://arxiv.org/abs/2412.06559). ABSTRACT [IV]; UNVERIFIED [BG].
- Huang et al. 2025, MATH-Perturb, [arXiv](https://arxiv.org/abs/2502.06453). ABSTRACT [BG].
- Mirzadeh et al. 2024, GSM-Symbolic, arXiv 2410.05229 (no link in notes). UNVERIFIED [BG].
- Stojanovski et al. 2025, Reasoning Gym, [arXiv](https://arxiv.org/abs/2505.24760). ABSTRACT [BG].
- Nguyen, Pham & Nguyen, EMNLP 2026, probe-guided prefix resampling: cited from the brief (DR-13); not in the RQ4 dossier; label UNVERIFIED here.
- Programme-internal: RQ4 dossier (27 Nov 2026); 29 Nov Programme Synthesis and Decision Register (DR-12 to DR-16, as summarised in the 1 Dec brief).
