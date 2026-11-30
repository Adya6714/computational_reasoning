# Adversarial Review: RC Paper 1 candidate design (J_design_draft.md, recommended Options B + C)

Reviewer stance: independent, skeptical area-chair-style review. Skill used: adversarial-reviewer. Date 2026-11-19.
Status of everything below: critique and suggested repairs only. Nothing here changes Q1/Q2/Q3, freezes a hypothesis, or approves an experiment. All decisions rest with the PI.

---

## 1. Material reviewed

- Read in full: `/home/claude/rc_landscape/J_design_draft.md` (the design under review), `H_vault_ideas.md`, `I_novelty_early.md`.
- Read the sections that matter for this review:
  - `A_representation.md`: Tang et al. 2605.30233 (sec 4.4), Oh & Demberg 2606.08644 (4.5), Pereira & Zuidema 2608.07077 (5.7), Chen et al. "Brewing" 2606.17648 (6.3), Wu/Geiger/Millière (6.2), decay assessment (around l.600-630), contested questions table (l.680-700), open problems OP1/OP2 (l.740-760).
  - `C_error_recovery.md`: Sinha 2509.09677 (4.2), off-policy notes (Thought Branches 3.10, Yee), reconciliation variables and gaps P1-P8 (l.680-800).
  - `D_improvement_training.md`: Guo et al. 2609.38866 (A11).
  - `F_models_tooling.md`: Tier 1 thinking constraints (1.1-1.2), Tier 3 table (3.1-3.3), tooling (4, 4.1), risks (6).
  - `G_methods_community.md`: statistics (1.11), trustworthy-methods table (3), minimum evidence bar (4), saturated directions (5), open problems (6).
  - `B_computation.md`: grep-level only for parallel shortcuts (B2-B8, Q-f row).
- Not available / not inspected: the authoritative project document `RC_Research_Programme_Handoff_for_Claude.md` (not reachable from this session; I cannot confirm how RQ1-RQ4 in the draft map to the programme's Q1-Q3), any code, any pilot results. No primary papers were opened by me; all paper facts come from the landscape maps, several of which are flagged there as partial reads (Pereira & Zuidema: abstract-level only, "full text must be read before RC relies on it"; Tang: first ~40% of text).
- There are no results. Everything evaluated is a plan.

---

## 2. Claim under review

- Central claim (draft, "Recommended framing"): for each wrong final answer on multi-step state-tracking tasks, one can causally assign the failure to one of four stages, formation, maintenance, readout, or inheritance (an earlier wrong value propagated), and the mix of stages is structured by update count, thinking mode and architecture.
- Hypotheses: H1 stage mix is not dominated by "never formed" and shifts with update count; H2 injected wrong values are consumed through the same readout pathway as correct ones, recovery only via re-derivation, which thinking mode does more; H3 thinking mode / hybrid architectures shift the mix; H4 stage-targeted repairs beat generic ones on fix-minus-break.
- Evidence planned: E0 generator; E1 frontier behaviour (Tier 1/2); E2 probe readout map; E3 causal stage attribution; E4 propagation; E5 repair head-to-head; E6 generalisation (2 more families, natural code, optional OLMo checkpoints).
- Intended contribution (draft's own words): "the decomposition + causal attribution per error, not any one phenomenon."

---

## 3. Overall assessment

- The instrument (E0) is strong and the competitor map is honest. The central construct is not yet well defined, and the design as written cannot identify it.
- The main reason: the four stage labels presuppose a serial write-keep-read pipeline. The best 2026 mechanistic evidence on exactly these tasks (Tang; Oh & Demberg) says pretrained models do not run that pipeline without CoT; they resolve state lazily at query time. In addition, in a causal transformer a residual vector at an earlier prompt position cannot "decay" after it is computed. So "maintenance" has no referent in the no-CoT regime, and "formation" of the *current* state is not expected to happen at write positions at all. The draft lists this as competing explanation (d) but offers no operational repair.
- Second reason: scope. Six experiments, three model tiers, five Tier 3 models, four task families, four hypotheses, and a repair study is two to three papers. Each component has a close 2026 competitor, so a diluted version of each will lose to the specialised paper on each axis.
- Verdict preview: Major revision. Promising question; the paper needs regime-specific operational definitions, a validation of the stage classifier on planted failures, and a cut of roughly half the scope.

---

## 4. Major concerns

### 4.1 [Fatal as written, repairable] "Maintenance" is ill-defined in the no-CoT regime; "formation" is mis-located

- **Issue:** In a decoder-only transformer, the residual stream at prompt position t is fixed once computed; later tokens cannot degrade it. "Formed then decayed" across prompt positions can therefore only mean one of three different things: (a) state is re-represented at later positions and those copies are worse; (b) the original representation is intact but retrieval at query time suffers interference that grows with the number of updates (attention dilution, Guo's "attention drift"); (c) across depth within one token, the value is available at layer l and overwritten by layer l' (Chen's "Overprocessed"). Only (a) is maintenance in the intended sense; (b) is retrieval/readout; (c) is a within-token readout failure.
- **Why it matters:** H1's headline ("formed then decayed" share) and E3(ii) "decay curves ... at later positions" will be measuring (b) or (c) and calling it maintenance. Tang et al. report the REMOVE tag "weakens roughly linearly with the number of operations" (A 4.4). That is a cross-item effect of more operations on what is written, not decay of a stored vector over time.
- **Evidence:** J_design_draft.md "Experiments E3 (ii)"; A_representation.md 4.4 and OP1 ("Reconstruction at query time, which makes 'maintained state' undefined").
- **Alternative explanation:** Apparent decay curves are interference at retrieval plus probe distribution shift with position (Kniazev & Fijalkow: an exact-match "drop" was a threshold artifact while AUC held; A 5.6).
- **Repair:** Define stages per regime (proposal in Section 4.1a below). Reserve "maintenance" for generated positions (CoT tokens, or per-turn re-statements in multi-turn tasks) where the state must be re-represented. In the no-CoT regime, replace formation/maintenance/readout with update-encoding / query-time retrieval / within-token readout.

### 4.1a Proposed operational definitions (suggestion)

Notation: item with K updates, queried variable x, gold value v_K, competitor values (stale v_{K-1}, ..., neighbour, prior). A "validated subspace" S_l at layer l and position p is one where, on *correctly answered* held-out items, an interchange intervention (DAS or a low-rank map, not an unconstrained probe) swapping S_l between minimal pairs moves the output to the counterfactual value with interchange accuracy above a preregistered bar (for example 0.8) and above a random-init and random-subspace control. Decodability alone never counts.

No-CoT regime (single forward pass after the prompt):
- **U-fail (update not encoded):** at the update token span of step k, the update's local content (operand and target) is not present in the validated local-binding subspace (Tang-style local probe target, not the global state). Test: interchange on the update span fails to transfer the counterfactual update on this item's minimal-pair family.
- **R-fail (query-time retrieval):** all updates are locally encoded, the answer-position validated subspace holds a competitor (usually stale), and self-patching the update-span activations is irrelevant, but a retrieval-side intervention with no oracle content (e.g. attention re-weighting chosen by a held-out rule, or patching the query-position attention outputs from a K-1 minimal pair where the model is correct) rescues. This is Guo's stale binding.
- **D-fail (within-token readout, "overprocessed"):** at the answer position, the gold value is in the validated subspace at some layer l, the output is wrong, and re-injecting the model's *own* layer-l activation into later layers (Chen-style self-reinjection) rescues more than a norm-matched shuffled-item control.
- **Unclassified:** everything else. Report its share; do not force labels.

CoT / thinking regime (state is written into text):
- Treat the trace as a chain of short no-CoT computations glued by text. Locate the **first divergent written step** j (exact solver gives gold per step; this is observable and cheap).
- Label the error at step j with the no-CoT taxonomy above, applied to the forward passes that produce step j.
- **M-fail (maintenance, only defined here):** at step j the correct prior state was written in text (or was decodable in a validated subspace at generated positions) but the step-j computation read an older or wrong value. This is the Pereira-style "build then lose" failure, defined at generated positions where it is meaningful.
- **I (inherited):** all steps after j that are correct given their (wrong) written inputs. Inheritance is a property of downstream steps, not a competing cause of the root error. The draft treats inheritance as a fourth parallel category; it is not mutually exclusive with the other three, since every inherited error had a root of some other type.

Why these may still fail:
- If, in correct items, no validated subspace for intermediate values exists at any position (pure parallel aggregation at query, or a direct shortcut path as in B2/B4), the taxonomy collapses to "R-fail vs unclassified". That outcome is itself publishable (a regime map, A OP2), but it must be detected by a gate, not discovered after the stage shares are estimated. See 4.3.
- Per-item labels from population-validated subspaces inherit the subspace's item-level error rate. See 4.6.

### 4.2 [Major] The stage classifier is never validated against ground truth

- **Issue:** The design labels each natural error with a stage only "if causal tests agree with probes" (E3). There is no demonstration that the classifier recovers a stage when the stage is known.
- **Why it matters:** Without this, any stage-share estimate is uninterpretable; a reviewer will ask "how do you know your 'readout' label means readout?" This is the single most likely reject reason.
- **Repair (essential):** A planted-failure validation. On correctly answered items, induce failures with known locus: (i) ablate or mean-patch the update-span binding heads identified on Qwen3-8B (or reuse Oh & Demberg's circuit on Llama-3.1-8B) to plant U-fails; (ii) add attention bias toward stale-value tokens in retrieval heads to plant R-fails; (iii) perturb late MLPs at the answer position to plant D-fails. Report a confusion matrix of planted vs assigned stage. Only if diagonal accuracy is high should natural-error stage shares be reported. This is cheap at 8B and is the methodological contribution that separates the paper from Guo, Chen and Pereira.

### 4.3 [Major] Parallel aggregation and shortcuts make H1 falsification degenerate

- **Issue:** H1 is falsified if ">=90% of errors are 'never formed'". Under Tang/Oh & Demberg lazy aggregation, intermediate states are never formed in correct items either. Then "never formed" is the default label for every error and H1's falsification condition is met for reasons unrelated to the hypothesis.
- **Why it matters:** H1 cannot distinguish "errors come from formation failure" from "the model never forms intermediate state, ever."
- **Repair:** Add Gate 0 before any error analysis: in correctly answered items, test whether intermediate values v_k (k < K) are present in validated subspaces (positive control). If absent, drop the formation/maintenance arm for that regime and switch to the retrieval-interference question. Restate H1 as a contrast, e.g. "at fixed prompt length, the R-fail share rises with the number of relevant updates, while the U-fail share rises with operation complexity (computed vs read mode)." That makes a prediction lazy aggregation does not trivially satisfy.

### 4.4 [Major] Off-policy injection and the location of state (text vs hidden)

- **Issue 1 (off-policy):** E4 injects wrong values at text level and residual level. Text-level injected errors are salient and leave in-context evidence for the right value (Yee; C l.691); hand-edited CoT gives small, unstable effects relative to resampling (Thought Branches, C 3.10; G sec 4 item 3). Residual-level injection of an added vector is off-manifold.
- **Repair:** Primary condition should be **on-policy transplanted errors**: resample the model's own traces, find natural first-divergence errors, and transplant the erroneous prefix into a sibling item with matched structure; or swap the value subspace content with another item's (an on-manifold DAS swap) rather than adding a vector. Keep text injection as a secondary condition, and stratify by the in-context evidence available for the correct value.
- **Issue 2 (where state lives):** In thinking mode the running state is written into the CoT. Probing hidden states at CoT tokens mostly decodes the written token. "Thinking mode re-derives rather than reads" (H2/H3) is then confounded with "thinking mode stores state in text, non-thinking in residual."
- **Repair:** A dependence test that is cheap and behavioural-plus-causal: for the step after an injected/transplanted error, corrupt (a) the source facts (the dictionary / original updates) and (b) the written intermediate value, separately, using on-policy resampling of continuations. Re-derivation predicts sensitivity to (a) and not (b); reading predicts the reverse. This tests H2's core claim directly, and is more decisive than path patching to show "same pathway."

### 4.5 [Major] H2 "same pathway" is close to tautological; the interesting claim is the absence of correctness gating

- **Issue:** A wrong value in context will almost certainly be read by the same attention heads that read correct values; showing this by path patching is unsurprising. Failing to find a "distinct pathway" is an absence-of-evidence claim.
- **Repair:** Reformulate H2 as a gating test: does any component's activation at the consumption step depend on the *correctness* of the consumed value, holding its identity fixed? Design: minimal pairs where the same numeral is correct in one item and wrong in the other (same token, different source facts). If consumption is correctness-blind, interchange of everything except source facts produces identical downstream processing; if gated, some component (candidate: Kumaran-style detection signal, C/G refs) differs and its ablation changes recovery. That is a positive, falsifiable claim, and it connects to the knowing-acting question (Option A) without making it the headline.

### 4.6 [Major] Per-item stage labels from population-level tools; misclassification inflates stage shares

- **Issue:** Probes and interchange interventions are validated on populations. At AUROC ~0.9, a sizable fraction of individual items get the wrong "present/absent" call. Stage shares estimated from noisy labels are biased toward whichever stage absorbs misclassifications (usually "never formed" for false negatives).
- **Repair:** Use correctly answered items as a calibration set where the state is known to be used: estimate the classifier's false-negative and false-positive rates there and correct stage shares (Rogan-Gladen style matrix correction), with bootstrap CIs over items. Report shares as curves over the decision threshold, not one threshold. Combine with the planted-failure confusion matrix from 4.2.

### 4.7 [Major] Length, update count, tokenization and thinking-trace confounds

- Prompt length vs update count: more updates means longer prompts, larger RoPE distances and probe distribution shift. The knobs list includes distractor density but no factorial. **Repair:** fixed-length design: pad with no-op or irrelevant-variable updates so total length is constant while relevant K varies, and a second slice that varies irrelevant updates at fixed relevant K. The K effect must survive length matching.
- Tokenization: Qwen3 and Gemma split digits individually, Llama-3 groups up to three digits (verify per tokenizer in E0 QA). Multi-token values make the probe target ambiguous and make many errors digit/carry errors rather than state errors. **Repair:** keep values in a single-token range (e.g. 0-9 or mod-10 arithmetic, or categorical entity states as in boxes) for the mechanistic arm; reserve multi-digit running sums for the behavioural propagation arm, and code errors as digit-level vs value-level.
- Thinking-mode selection effects: thinking traces are far longer and fail on different items. Comparing stage mixes across modes compares different item sets. Qwen3-8B no-think mode also "still leaks reasoning" (I: 2510.12680), so "non-thinking" is not clean. **Repair:** choose K per mode to equate accuracy near 50% and compare at matched accuracy; also report item-matched analyses on items failing in both modes; detect and filter leaked reasoning in no-think outputs.
- Multi-turn chat template (to verify): the Qwen3 chat template is commonly configured to strip prior-turn `<think>` content from history. If Sinha's thinking-mode immunity was observed in a multi-turn setup, part of it may stem from history handling rather than mechanism. Check the template used before building H2/H3 on that phenomenon.
- Read vs computed mode: in read mode the current value appears in the text, so any probe can find "most recent number bound to x." Guo already covers read-mode stale binding thoroughly (D A11). **Repair:** mechanistic claims about formation only in computed mode.

### 4.8 [Moderate] Rescue effects as causal evidence

- Re-injection "rescue" (E3 iii) can succeed through generic perturbation or logit bias. The draft lists shuffled and norm-matched controls; add (a) logit-bias equivalence (does a direct output bias toward the gold token, of matched strength, rescue the same items?), (b) break rate on correct items, and (c) an "own-activation" restriction: only re-inject activations from the same forward pass (no oracle content), else rescue is an oracle and says nothing about the model having formed the state.

### 4.9 [Moderate] Statistical design is underspecified for the actual unit of inference

- See Section 8 item 6 for numbers. Main points: the unit for stage shares is the error event (item x sample), clustered in items; the needed quantity is number of *errors* per cell, not items; layer x position sweeps need split-sample layer selection rather than Holm across hundreds of tests; the "RR 44 paired items ~21% power" anchor is for a different design and should not drive sizing.

### 4.10 [Moderate] Novelty exposure on each component

- Formation vs readout: Chen "Brewing" (available vs usable; overprocessed rescue 47.8%). Maintenance in CoT: Pereira & Zuidema (decay, reinjection helps). Readout/stale binding with routing fix and reminder baseline: Guo. Update mechanism: Tang; Oh & Demberg. Frontier behaviour: StateBench, Guo (GPT-5.6 Sol 9/40). Thinking vs no-thinking via SAEs: 2608.08168. The decomposition is the only novel element, so its validity (4.2) is the whole paper. If the classifier is not validated, a reviewer will say the paper relabels Guo, Chen and Pereira.

---

## 5. Strongest counterargument

"The authors propose a four-stage taxonomy for an object that the best mechanistic work says does not exist. In pretrained LLMs without CoT, entity and variable state is not built and kept; it is assembled at the query from token-local tags (Tang; Oh & Demberg). Their 'formation' and 'maintenance' stages therefore have no referent, and 'decay' across prompt positions is impossible by construction in a causal transformer. What they measure as decay is retrieval interference (already characterised, with a working fix, by Guo) or within-token overprocessing (Chen). With CoT, the state lives in the text, so their hidden-state probes read tokens, and the real analysis is first-divergence on the written trace, which needs no interpretability. Stage labels come from thresholded probes at AUROC well below 1 and are never validated against planted failures, so stage shares reflect the classifier's error profile. The propagation result is either trivial (wrong values are read by the same heads) or rests on off-policy injected errors. The frontier sweep shows what StateBench already showed. One model family is used for the thinking-mode claims."

What answers it: (i) Gate 0 showing intermediate state does or does not exist per regime, reported either way; (ii) regime-specific stage definitions as in 4.1a; (iii) the planted-failure confusion matrix; (iv) the source-vs-trace dependence test and the correctness-gating test for propagation, on on-policy errors; (v) replication of the no-CoT decomposition in a second family where a published circuit exists (Llama-3.1-8B with Oh & Demberg's circuit) and of the thinking-mode claim in a second reasoning model.

---

## 6. Claim-to-evidence assessment (planned evidence; nothing observed)

| Claim | Evidence planned | What it would support | What it would not support | Confidence the design can deliver |
|---|---|---|---|---|
| H1 stage mix not "never formed"; shifts with K | E2 probes + E3 patching | Population-level decodability and causal-use curves vs K | Per-item stage shares (no classifier validation, no misclassification correction); any "maintenance" claim in no-CoT | Low as written; medium with 4.1a-4.3 repairs |
| H2 injected values consumed like correct ones; recovery via re-derivation | E4 path patching, text vs residual injection | That wrong values are read by ordinary heads | Mechanism of natural propagation (off-policy); re-derivation (not tested directly) | Low as written; high with the dependence and gating tests |
| H3 thinking mode / architecture shifts mix | Mode contrast in Qwen3-8B; hybrid model exploratory | A mode difference in behaviour | Mechanistic cause (location-of-state and selection confounds); architecture claim (tooling risk, one model) | Low |
| H4 stage-targeted repair beats generic | E5 head-to-head | Mechanistic sufficiency of specific rescues | A deployable method (oracle labels; Guo's caveat applies) | Medium, but belongs in Paper 2 |
| Frontier relevance | E1 Tier 1/2 | Breaking-point curves | Anything about stages (thinking hidden; summaries only; reasoning-extraction refusals per F 1.1) | High for curves, near-zero added novelty |

---

## 7. Positive aspects

- Computed mode where the gold value never appears in the text (H, E0). This is the right control against surface retrieval and is what Guo's read-mode setup lacks.
- Competitor labelling of wrong answers (stale / neighbour / prior) turns "wrong" into "which wrong" and gives dose-response structure.
- Two independent exact solvers, null/echo clients, per-tokenizer span round-trips, identical instruction text across conditions: lessons from the RvC v1 audit are encoded as rules.
- Falsification conditions are written down (even if H1's needs repair), and the draft names its own competing explanations (a)-(e).
- Fix-minus-break at matched cost, norm-matched and random-direction controls, and a prompting baseline match the 2026 evidence bar (G sec 4).
- The budget is realistic for 8B internals.
- The draft is honest that "each piece has a close competitor."

---

## 8. Recommended repairs (ranked)

Essential:
1. **Regime-specific operational definitions** (4.1a). Drop "maintenance" for no-CoT prompts; define it only at generated positions. Treat inheritance as a downstream property of a root error, not a fourth parallel stage. Require "formed" to mean present in a subspace validated by interchange on correct items.
2. **Gate 0** (4.3): test for intermediate state in correct items per regime and family before estimating any error stage shares; restate H1 as a contrast lazy aggregation does not trivially satisfy.
3. **Planted-failure validation** of the stage classifier with a reported confusion matrix (4.2).
4. **On-policy errors as the primary propagation condition**, plus the **source-vs-trace dependence test** and the **correctness-gating test** for H2 (4.4, 4.5).
5. **Confound controls in E0**: fixed-length factorial over relevant K; single-token value ranges for the mechanistic arm; accuracy-matched K per thinking mode; leakage filtering in no-think; check the chat-template history handling for multi-turn tasks (4.7).
6. **Statistics** (suggested; finalise after pilot):
   - Unit: error event, clustered in item; one sample per item for the mechanistic arm where possible (removes intra-item correlation); mixed-effects logistic for multi-sample behavioural arms.
   - Sizing by errors per cell, not items. To estimate a stage share near 0.2 with a 95% CI half-width of 0.05 needs about 0.2 x 0.8 x (1.96/0.05)^2 ≈ 246 errors. To detect a share difference of 0.20 vs 0.35 between two cells (e.g. two K levels or two modes) at 80% power, alpha 0.05 two-sided: about 7.85 x (0.16 + 0.2275) / 0.15^2 ≈ 135 errors per cell before misclassification attenuation; with label accuracy around 0.85 the observable difference shrinks by roughly (1 - 2 x 0.15) in a binary approximation, so plan about 250-300 errors per cell. At ~50% failure that is ~500-600 items per cell. With 2 families x 2 modes x 3 K levels = 12 cells that is ~6-7k items, cheap for no-CoT forward passes, the dominant cost for thinking-mode caching. These are planning numbers, not power claims; replace with simulation from pilot label noise.
   - Layers and positions: select layer/position on a held-out split (or use a preregistered summary such as max-over-layers with permutation max-statistic correction); apply Holm only to the 3-4 preregistered primary outcomes.
   - Probes: multiple seeds; random-init model and control-task baselines; threshold-free metrics plus threshold curves.
7. **Cut scope for Paper 1** (Section 9 below): drop Tier 1 to a ≤100-item motivation figure or drop entirely; drop OLMo checkpoints, hybrid architecture (H3b), and the full E5 repair head-to-head; keep one or two rescue interventions only as causal evidence for stage labels; keep code tracing only as a held-out generalisation set if time permits.
8. **Second family for every headline claim**: no-CoT decomposition on Llama-3.1-8B-Instruct (Oh & Demberg circuit exists there, Llama Scope SAEs and transcoders, free NDIF); thinking-mode claims on one other reasoning model with internals (gpt-oss-20B with CLT, or R1-Distill-Qwen-14B). Gemma-3-12B has no thinking mode, so it cannot replicate H2/H3.

Optional:
9. Read Pereira & Zuidema and Sinha in full (Paper Investigator) before freezing anything that depends on "decay in CoT" or "thinking immunity"; both are abstract-level in the maps.
10. Use TL 4.3 DAS / subspace interchange or nnsight rather than pyvene (stale since 2025-05); pin circuit-tracer in a separate env (transformers <=4.57.3).

---

## 9. Model choice, Tier 1, and tooling

- **Qwen3-8B as main model: reasonable, with caveats.** Pros (F 3.1, 4.1): same weights with thinking on/off, Apache 2.0, SAELens and Qwen-Scope SAEs, circuit-tracer transcoders, Neuronpedia, fits on one A100-40, Dai 2026 used it for binding. Cons: no published entity-tracking or update circuit on Qwen3 (Tang used Gemma-2-2B / CodeLlama-13B; Oh & Demberg used Gemma and Llama), so Qwen3 gives no circuit prior and no direct comparability; no-think mode leaks reasoning; TL 4.x Bridge support for Qwen3 is "P" (use nnsight); thinking traces are long, so caching cost is dominated by thinking mode (cache selected positions only, as F 3.2 notes).
- Suggested pairing: Qwen3-8B (main; mode contrast) + Llama-3.1-8B-Instruct (no-CoT replication against a known circuit). That pairing directly answers "does the known rebinding circuit break as K grows, and is that where errors originate?", which A_representation flags as an open gap (4.5 "My interpretation").
- **Tier 1 behavioural arm: not worth its cost for Paper 1.** Opus 5.5 and Fable 5.2 cannot disable thinking, return only summaries, and may refuse reasoning extraction; GPT-6.2 Astra rejects effort `none` (F 1.1-1.2, risk 1). So Tier 1 yields outcome curves only, which StateBench and Guo already provide for frontier models. It also adds model-churn risk (no dated snapshot for gpt-6.2-astra). If the PI wants a frontier motivation figure, ≤100 items x 1 sample on two models via batch is enough. Tier 2 open models with a thinking toggle (Gemma 4, DeepSeek effort control) are the more useful behavioural complement because they allow mode contrasts.
- Tooling risks: circuit-tracer transformers pin conflicts with Qwen3.5 / Olmo Hybrid (another reason to cut H3 architecture); no SAEs for OLMo; pyvene stale; TL 4.0 removed legacy HookedTransformer loading. Lockfiles per environment.

---

## 10. Venue readiness

What a top-venue reviewer will demand that is missing:
- Validated operational definitions (planted-failure confusion matrix).
- Explicit engagement with lazy aggregation: either show intermediate state exists in the studied regime or reframe.
- On-policy error handling.
- ≥2 families for each headline claim, including a second reasoning model for thinking-mode claims.
- Length-matched K effects; threshold-free and threshold-swept metrics.
- Head-to-head positioning against Guo (stale binding + routing), Chen (available vs usable + reinjection), Pereira (CoT decay + reinjection), Tang / Oh & Demberg (lazy resolution), Sinha (self-conditioning).

Likely reject reasons (in order):
1. "Stages are not identifiable; labels are probe-threshold artifacts."
2. "Relabels Guo / Chen / Pereira without a new mechanism."
3. "Maintenance is undefined given Tang; decay is interference."
4. "Off-policy injection."
5. "Single model for the main claims; Tier 1 adds nothing."

What would make it a strong accept:
- A validated per-error classifier (high diagonal on planted failures) showing that the dominant failure type shifts in a predicted way with a manipulated variable (for example, R-fail grows with relevant K at fixed length; U-fail grows in computed vs read mode), replicated in two families, with Gate 0 establishing the regime.
- Plus a clean propagation result: on on-policy errors, non-thinking consumption is correctness-blind (gating test null with tight equivalence bounds, and a positive control showing the test can detect gating), while thinking-mode recovery is explained by source re-derivation (dependence test), in two reasoning models.
- A surprising alternative also counts: e.g. showing that even in CoT mode the model rederives from source almost always, so written state is decorative for these tasks.

---

## 11. Comparison with Options A and C

- **Option A (knowing-acting gap in recovery):** well-defined contrasts and a live contradiction, but the most crowded seam (4+ "inert" papers, Kumaran 2604.22271, Phan, LPSR; G sec 5 lists standalone error-signal decoding as saturated). The outcomes hinge on small accuracy deltas (Phan's natural recovery 0-1.9%, effects ±0-3 pts; C l.680-700), so power is the binding constraint. A reconciliation factorial reads as incremental unless it yields a clean single moderating variable. Lowest expected value of the three in 2026.
- **Option C (propagation mechanism):** the only component the maps classify as a genuine gap with no circuit-level account (C P3). It has a clean manipulation, a striking phenomenon to explain (Sinha: injected histories hurt large models, not Qwen3 thinking models), and naturally absorbs the strongest parts of B (on-policy first-divergence analysis, competitor labels) and of A (the correctness-gating test is a knowing-acting test at the consumption step). Risks: narrow, the Sinha immunity may partly be a template or history artifact (verify), and it must generalise beyond running sums (use variable-update programs and boxes).
- **B + C as recommended:** highest ceiling on paper, lowest probability of a clean result in one paper. Its novelty rests entirely on a stage taxonomy that is not yet identifiable, across components where each has a specialised 2026 competitor.
- **My recommendation (for PI judgment; I disagree with the draft's recommendation):** a **C-led Paper 1 with a lean B core**. Working shape: "Where wrong values come from and where they go." (1) Gate 0 regime map on two families (does intermediate state exist, per mode); (2) root-cause classification of first-divergence errors with only the well-defined categories (U/R/D-fail, plus unclassified), validated on planted failures; (3) propagation: correctness-gating test and source-vs-trace dependence on on-policy errors, thinking vs non-thinking at matched accuracy, two reasoning models. Everything else (full four-stage shares across K, repair head-to-head, architecture, checkpoints, frontier sweep) moves to Paper 2. This keeps the decomposition the draft wants, but only the part that can be identified, and puts the headline on the genuine gap.
- If the PI prefers B as the headline, the minimal decisive B paper is: computed-mode variable updates + boxes, no-CoT only, fixed-length K sweep, Gate 0, validated classifier, two families with the Oh & Demberg circuit as a prior. That directly fills A_representation OP1 and is defensible, but it is more exposed to Tang and Guo than the C-led version.

---

## 12. Questions for the PI

1. Is the per-item stage taxonomy the contribution you want, or is a population-level "which mechanism breaks as K grows" claim enough? The former needs the planted-failure validation; the latter needs much less.
2. Is thinking-mode contrast central to Paper 1? If yes, a second reasoning model with internals is required (gpt-oss-20B or an R1 distill), and Tier 1 adds little.
3. Which regime should carry the headline: no-CoT (cleaner mechanistic tools, Tang/Guo competition) or CoT (closer to RQ3 and deployment, harder to analyse)?
4. Do you accept dropping Tier 1, OLMo checkpoints, hybrid architecture and the full E5 repair study from Paper 1?
5. Should a Paper Investigator pass on Pereira & Zuidema, Sinha (including chat-template details) and Tang's second half happen before any hypothesis is frozen?
6. How does this design map onto the programme document's Q1-Q3? I could not read that document from here, so I cannot check alignment.

---

## 13. Verdict

**Major revision.** The question is good, the instrument is above the 2026 norm, and the budget is realistic. The central construct, as written, is not identifiable: "maintenance" has no referent in the no-CoT regime, "formation" is mis-located under lazy aggregation, the classifier is never validated, the propagation test is close to tautological and relies on off-policy errors, and the scope is two to three papers. All of these are repairable with the changes in Section 8, most cheaply.

This verdict does not imply the research direction is weak, that any hypothesis is false, or that the draft's competitor analysis is wrong. It says the design as written would not let a skeptical reviewer accept the headline claim. Nothing here is a result; no experiment has been run.
