# RC Programme, RQ4-E9: Interference relief and transfer, with a Xiong et al. replication (Design document)

- **Date:** 1 December 2026
- **PI:** Adya Srivastava
- **Status:** Design for PI review. In the RQ4 registry by PI instruction (1 Dec 2026). Not approved to run; nothing frozen; no compute spent; no repository touched.
- **Skills:** Experimental Designer skill protocol followed (loaded by the coordinating session)
- **Source basis:** RQ4 dossier (27 Nov 2026) sections 3, 8, 9, 11 (D9, D12), 12, 13.0, 13 (E9), 14, 15; RQ4 notes [CW], [BG], [IV], [MC]; shared brief of 1 Dec 2026. The Projects tool was not available in this session, so the 29 Nov decision register is cited only as summarised in the brief.

---

## 0. At a glance

- **Claim (if it succeeds):** a fixed, label-free suppression of stale-value (overwritten) or distractor content at read positions improves retrieval of current values on PI-LLM beyond matched random-subspace projection, with gains that grow with interference load, transfer to distractor word problems, and come at a measured cost on questions about earlier values (target L2, stretch L3).
- **Question:** is interference from no-longer-live content a lever for reliability, and does relieving it transfer from key-value streams to natural multi-step reasoning?
- **RQ4 link:** both halves. Intervenes on the read-time selection of live vs stale content; the transfer step is a direct test of generalization.
- **Benchmarks:** Step 0 Xiong et al. task family (replication gate); PI-LLM (2506.08184); D-GEN reassignment chains and GSM-NoOp-style distractor word problems; entity tracking boxes as entanglement check.
- **Model class:** one 7B to 9B dense model (Qwen3-8B, Llama-3.1-8B-Instruct or Olmo 3 7B; DR-05), second family on the winning cell.
- **Training:** no. Projection subspaces are fitted (closed form or probes) on a discovery split; no weight updates.
- **Estimated cost:** 6 to 12 A100-40GB GPU-hours, about ₹500 to ₹1,010 (dossier §14, INFERENCE), before second family and overhead.
- **Biggest risk:** Xiong et al. and Tang et al. already report suppression-type improvements on synthetic tasks, so the only open space is transfer and side effects; suppression may also delete history the model needs (harm) or damage entangled state (Dai & Fan).

## 1. The claim

Evidence levels follow the dossier's proposed 4-level standard (§7.2, HYPOTHESIS, not frozen).

**If H9 is supported, by level reached:**
- **L1 (behaviour change):** stale-content suppression raises current-value accuracy on PI-LLM at matched decoding, with rescue and break counts per item and a harm score on earlier-value questions.
- **L2 (mechanism-specific behaviour change):** the gain exceeds matched-rank random-subspace projection at the same layers and positions, exceeds the same projection at non-read positions, and exceeds an "ignore earlier values" prompt and token-matched SC.
- **L3 (mechanistic improvement):** additionally, the subspace was identified by a method different from the intervention (probe or difference-of-means fitted on discovery activations, validated by patching), decodability of the live value rises and of the stale value falls at the read position after the edit (pre-registered signature), and ablating the identified read heads removes a PI-set share of the gain (mediation).
- **L4 (generalized mechanistic improvement):** E9's transfer step aims at the generalization half: the same fixed edit (not re-fitted) improves distractor word problems and more variables than seen in fitting, with the internal signature also moving there, in a second family. Reaching L4 in full also needs an independent re-run (R-common).

**If it fails:**
- Replication gate fails: "Xiong-style suppression does not replicate on the programme model with matched controls"; stop the line and report (D12 value as a gate).
- PI-LLM gain but no transfer (TOST equivalence to zero on word problems): "interference relief is specific to key-value streams" (H9-alt-a).
- Gain with harm or entanglement damage: "relief trades history and co-tracked state for current-value accuracy"; reported as a trade-off, not an improvement.

**What E9 can never claim:**
- The stale-binding mechanism (Guo et al.) as a contribution (DR-14 rejects it).
- That the model "has more working memory capacity": E9 does not run the capacity grid (deferred by DR-15).
- A general reasoning improvement beyond the tested distractor and reassignment families.

## 2. Scientific question and hypotheses

**Question:** can suppressing content of dead or overwritten variables (or of distractors) improve tracking of live variables, and does it transfer from synthetic working-memory tasks to natural multi-step reasoning?

**Primary hypothesis (HYPOTHESIS, not approved):**
- **H9:** suppressing stale-value or distractor content at read positions improves PI-LLM accuracy, with gain increasing in interference load, and transfers to distractor word problems.

**Competing hypotheses and distinguishing predictions:**

| Hypothesis | PI-LLM gain vs random subspace | Gain vs interference load | Transfer to word problems | Earlier-value questions | Entity-tracking accuracy | Live vs stale decodability after edit |
|---|---|---|---|---|---|---|
| H9 (interference relief) | Positive | Increasing | Positive | Down (expected cost) | Flat | Live up, stale down |
| H9-alt-a (no transfer) | Positive | Increasing | Equivalent to zero (TOST) | Down | Flat | Live up on PI-LLM only |
| H9-alt-b (entanglement) | Positive or zero | Any | Any | Down | Down | Stale down, other tracked variables also down |
| H9-alt-c (generic perturbation) | Similar to random | Flat | Similar to random | Any | Any | No selective change |
| H9-alt-d (selection, not content) | Projection small; attention down-weighting large | Increasing | Depends on operator | Down | Flat | Little change in residual content; routing changes |
| H9-alt-e (capacity limit, not interference) | Small | Flat in updates, steep in number of keys | Small | Flat | Flat | Live value weakly decodable regardless |

H9-alt-d separates the two operators in §8 and links to RQ4-E3 (where H3-alt-b predicts that redirection works by suppression). H9-alt-e is the account E9 cannot fully test without the deferred capacity grid; E9 includes only a minimal key-count contrast to flag it.

## 3. How it associates to RQ4

- **RQ4:** "Can interventions on the underlying computational mechanisms improve reasoning reliability, and do these improvements generalize?"
- **Which half:** both. Steps 0 to 1 test whether an intervention improves reliability; Step 2 tests whether the fixed edit generalizes to a different task format.
- **Mechanism intervened on:** the subspace (or the attention routes) carrying stale or distractor values at the query or read position.

**Dependencies:**
- **RQ1** ("What computational information and state do language models internally represent, and how are these representations organized?"): staleness after reassignment and capacity (width x depth x distance) results; value format (content vs pointer). If RQ1 finds pointer-like codes, the attention operator should be primary.
- **RQ2** ("How do language models transform, update, maintain, and use computational information during multi-step reasoning?"): read heads at query positions, used for mediation and for the attention operator.
- **RQ3** ("How do computational errors arise, persist, and propagate, and under what conditions are they detected, corrected, bypassed, or recovered from?"): not directly (dossier §15.1); stale-value errors are a subtype in its taxonomy.
- **Other RQ4 experiments:** RQ4-E0 (D-GEN reassignment and distractor dials; compatibility gate); RQ4-E3 (redirection to current value vs suppression of stale value; shared read-head localization; must not duplicate E3's Guo replication); RQ4-E7 (E9 fix as a candidate arm); RQ4-E10 (only if E9 reaches L2).

**Conflicts with the 29 Nov decision register (flagged, not resolved):**
- **DR-15 defers the capacity grid.** E9 does not run a width x depth x distance grid. It uses a single interference-load axis (updates per key) at fixed key count, plus one larger-key-count OOD point. Positioning: interference relief and transfer, not capacity.
- **DR-14 rejects the stale-binding mechanism (Guo et al.) as a contribution.** E9 does not claim the mechanism of stale binding. Guo-style redirection is RQ4-E3's replication; E9 uses it at most as a comparison operator. The contribution E9 targets is transfer plus side-effect accounting of a label-free suppression edit.
- **DR-13:** pass@1 at fixed tokens vs compute-matched SC/best-of-N and Nguyen-style probe-guided prefix resampling, mediation, OOD and rescue/break accounting. Built into §7 and §9.
- **DR-12:** E9 is eligible as a Paper B arm only if the PROG-E2 rule selects interference or selection failures as the dominant natural error type.

## 4. Evidence base

**What the literature shows (labels carried from the dossier):**
- PI-LLM streams semantically related key-value updates and queries the final value of each key; retrieval accuracy declines log-linearly toward zero as interference grows, even with final values just before the query; errors are previously overwritten values; prompt mitigations (for example "ignore earlier input") had limited success (Wang & Sun 2025, 2506.08184, ABSTRACT [CW, BG]).
- Pretrained LLMs show load, recency and stimulus-statistics effects although a 2-layer transformer can learn the task perfectly; items are encoded in entangled representations; models rely on interference control; a targeted suppression of stimulus content information "improves performance". No numbers, model list or side effects in the abstract (Xiong et al. 2026, 2604.09670, ABSTRACT [CW]).
- Entity tracking across state changes: no incremental update; parallel aggregation at the last token; REMOVE implemented by a fragile global suppression tag; nullifying it "partially" fixes REMOVE errors (Tang et al. 2026, 2605.30233, ABSTRACT [CW]).
- A counting activation edit also carries object-tracking state (entanglement) (Dai & Fan 2026, 2605.02028, ABSTRACT [CW]).
- Stale binding: probes recover the updated value when the model outputs the old one; training-free attention redirection fixes most old-value errors for direct requests, preserves nearly all correct answers, needs per-input adjustment (Guo et al. 2026, 2609.38866, ABSTRACT [CW]).
- Longer reasoning can make some models more distracted (Gema et al. 2025, 2507.14417, ABSTRACT [IV]).
- Entanglement and off-target effects are the main side-effect risk for state edits, and almost no reasoning-intervention paper reports an off-target matrix (dossier §8, INFERENCE).

**Closest competing work:** Xiong et al. 2026; Tang et al. 2026; Guo et al. 2026; PI-LLM.

**Residual gap (INFERENCE):** no work measures transfer of interference suppression to GSM-style reasoning, or entanglement side effects of such suppression ([CW] gap; dossier §12).

**Novelty risk:** High-Medium (dossier §12). Xiong and Tang already report mechanistic improvements on synthetic tasks. Xiong's full text is a highest-priority read ([CW]); task details, models and effect sizes are unknown.

## 5. Design overview

- **Estimand (primary candidate, PI to decide):** difference in current-value accuracy on PI-LLM confirmation items between the identified stale-subspace projection and matched-rank random-subspace projection, at the pre-declared layers and read positions.
- **Key secondary estimand (transfer):** the same contrast on distractor word problems with the edit fitted only on PI-LLM.
- **Unit of randomization:** item (generator seed); within-item design, every item under every arm.
- **Unit of analysis:** item, clustered by template and (for PI-LLM) by stream; load level as a fixed effect.
- **Factors:** operator (projection; attention down-weighting; live-boost; none); subspace (identified; random matched rank; non-read positions); interference load (updates per key, several levels); task (Xiong family, PI-LLM, D-GEN reassignment, distractor word problems); question type (current value; earlier value).

| Comparison | Arms | Rules out |
|---|---|---|
| Step 0 gate | Xiong-style suppression vs no edit vs random suppression on Xiong's task family | Non-replication of the closest prior |
| Primary | Identified projection vs matched-rank random projection on PI-LLM | Generic perturbation (H9-alt-c) |
| Position | Read positions vs non-read positions | Edit acts anywhere |
| Direction | Suppress stale vs boost live | Gain is from amplifying the answer, not removing interference |
| Operator | Projection vs attention down-weighting | Content vs selection (H9-alt-d) |
| Load | Gain regressed on updates per key | Interference account vs constant effect |
| Transfer | Same fixed edit on word problems vs random | H9-alt-a |
| Harm | Earlier-value questions, with vs without edit | Loss of needed history |
| Entanglement | Entity tracking and co-tracked D-GEN variables | H9-alt-b |
| Compute and prompting | Token-matched SC/BoN; "ignore earlier values" prompt; probe-guided prefix resampling | Selection, compute or prompting |

## 6. Benchmarks and ground truth

**Suites (all Proposed; details UNVERIFIED where marked):**
- **Step 0: Xiong et al. task family.** Task specification, models and code release are not known from the abstract (ABSTRACT [CW]). A full read is required to define Step 0. If the task cannot be reconstructed, Step 0 becomes "replicate the abstract's qualitative effect on PI-LLM with Xiong's described operator" and is labelled as an approximate replication.
- **PI-LLM (2506.08184):** key-value update streams with final-value queries; programmatic ground truth; current value per key at every point known (INFERENCE [BG]). Use the released generator if available (UNVERIFIED) or a re-implementation matched to the paper's description; interference load = updates per key; key count fixed at a pre-declared level.
- **D-GEN reassignment chains:** v = d, v = d ± v with reassignment of the same variable, distractor variables, write-to-read distance dial; executor ground truth with a second implementation.
- **Distractor word problems:** (i) D-GEN natural-language wrappers with irrelevant clauses and reassigned quantities; (ii) GSM-NoOp-style items (GSM-Symbolic family, UNVERIFIED details [BG]; templates derive from GSM8K test, INFERENCE).
- **Entity tracking boxes (Kim & Schuster; Tang et al. code):** UNVERIFIED details [BG]; used as the targeted entanglement check.
- **Side-effect panel:** IFEval, MMLU-Pro or tinyBenchmarks subsets (UNVERIFIED details [BG]).

**Harm test items:** for PI-LLM and D-GEN streams, questions about earlier values ("value of key k before its last update", "first value assigned to v"), generated from the same streams so ground truth is exact.

**Ground truth:** programmatic only; no LLM labels or judges.

**Splits:**
- **Discovery split:** PI-LLM streams for fitting the subspace, choosing layers, rank and strength; never used for testing.
- **Confirmation split:** fresh PI-LLM streams at the same load levels; primary test, once.
- **OOD load and width:** more updates per key than any discovery level; one larger key count ("more variables than seen in fitting").
- **Transfer split:** D-GEN reassignment and distractor word problems, never touched during fitting or selection.
- **Second family:** winning cell only.

**Leakage prevention:** key vocabularies and value ranges differ between discovery and confirmation streams (PI decision); seeds logged; subspace and hyperparameters frozen before confirmation.

**Contamination control:** fresh generation for all programmatic suites; GSM-NoOp-style items regenerated from templates; report GSM-derived results separately.

**Item counts (ranges, to be fixed by pilot):** discovery 300 to 1,000 streams across load levels; confirmation 300 to 1,000 per load level for the primary load; transfer 300 to 1,000 per family; entity tracking 200 to 500.

## 7. Controls and baselines

| Control or baseline | Alternative explanation it rules out |
|---|---|
| Random subspace of matched rank at the same layers and positions (several draws) | Any projection of that size perturbs into better answers |
| Identified projection at non-read positions | Edit works through generic context damage |
| Boost live-value subspace instead of suppressing stale | Gain is from strengthening the answer, not relieving interference |
| Attention down-weighting of overwritten positions (label-free rule) | Selection rather than content is the lever |
| "Ignore earlier values" prompt; restate-the-question prompt (B-common) | Prompting does as well (PI-LLM reports limited success) |
| Token-matched SC and best-of-N with programmatic verifier | Selection or added compute |
| Nguyen-style probe-guided prefix resampling (DR-13) | Probe-guided resampling does as well |
| Zero-strength edit with hooks on | Hook artefacts |
| Earlier-value questions (harm test) | Edit improves current values only by deleting history |
| Entity tracking and co-tracked D-GEN variables | Entanglement damage elsewhere |
| For any probe-fitted subspace: random-init model control and, if a gradient-trained subspace is used, whole-state reference e/G* | Learned-map artefacts (Sutter; Tanyel & Ayvaz) |
| Per-input oracle redirection (Guo-style), labelled as oracle | Upper reference only; not a pass-mark arm |

## 8. Interventions and implementation

**Step 0: replication gate (Xiong et al.).**
- Re-implement the described stimulus-content suppression on Xiong's task family (after a full read), on the programme model, with a random-suppression control of matched size.
- Gate (PI to set): suppression beats random with CI excluding zero. If the gate fails, stop E9 and report the replication failure.

**Step 1: stale-subspace suppression on PI-LLM (discovery split for all choices).**
- Read positions: the query token(s) and the answer-generation positions (rule-defined from the prompt template; no labels).
- Subspace identification (independent of the intervention): at each candidate layer, collect residual-stream activations at read positions; fit (a) difference-of-means directions between activations whose queried key had a given stale value vs not, aggregated across values into a rank-r basis, or (b) linear probes decoding stale values (value identity of overwritten assignments) and take the top-r probe directions. Selectivity control: same probes on a control task with random labels.
- Validation by patching: swapping the stale-subspace component between streams with different stale histories should change error type (stale-value errors), not current-value correctness.
- Projection operator: h' = h − α P h with P the orthogonal projector onto the rank-r stale subspace, α in {0.5, 1.0} (full projection at α = 1), at a small set of layers.
- Attention operator (comparison): multiply attention weights from read positions to tokens of overwritten assignments (identified by a rule: earlier assignment to the same key in the prompt text) by β < 1 and renormalise, in RQ2-identified read heads. Label-free: it uses only the prompt's own structure, not the answer.
- Choices frozen on discovery: layers, rank r, α or β, operator primary (PI decision).

**Step 2: transfer.**
- Apply the same frozen projection (same basis, layers, α) to D-GEN reassignment chains and distractor word problems, at the read positions defined by the same rule (question token and answer positions). No re-fitting.
- Secondary (labelled as re-fitted): re-fit the subspace on a discovery portion of the word-problem family to obtain the in-task reference for a transfer ratio (feeds RQ4-E10).

**On-manifold checks:** Mahalanobis distance of edited activations in PCA space; perplexity of outputs under the unedited model; KL to the unedited model on neutral text; unparseable-answer rate; all across the α grid.

**Mediation (L3):** after the edit, ablate RQ2-identified read heads (mean and resample ablation) and measure the share of the gain removed; report direct and total effects.

## 9. Measurements

- **Current-value accuracy** per item, by load level (primary on PI-LLM). For generated answers, pass@1 at a fixed token budget.
- **Error type:** stale-value error (output equals an overwritten value), other wrong value, unparseable. Determined programmatically.
- **Rescue and break** per item vs unedited.
- **Gain vs load slope:** regression of per-item gain on updates per key.
- **Transfer gain:** accuracy difference on word problems under the fixed edit vs unedited and vs random projection.
- **Harm score:** accuracy change on earlier-value questions.
- **Entanglement score:** accuracy change on entity tracking and on non-queried co-tracked D-GEN variables; a small off-target matrix (task x edit).
- **Internal signatures:** decodability of the live value and of the stale values at read positions before and after the edit (held-out probes with selectivity and copy controls); attention mass from read positions to overwritten positions per read head.
- **Mediation share:** (gain − gain with read heads ablated) / gain.
- **Side effects:** KL to unedited model on neutral text; perplexity, repetition, unparseable rate; IFEval and MMLU-Pro or tinyBenchmarks on the winning cell.
- **Tokens and forward passes** per arm.

## 10. Analysis plan

- **Primary outcome and contrast:** current-value accuracy on PI-LLM confirmation items at the pre-declared primary load level, identified projection vs matched random projection (mean over draws); paired, item-clustered bootstrap (10,000 resamples).
- **Key secondary (transfer):** the same contrast on distractor word problems; TOST against zero at a PI-set margin for H9-alt-a.
- **Other secondary:** gain vs load slope (bootstrap CI on the slope, per dossier); harm score; entanglement score; operator comparison; live-boost comparison; vs SC, prompting and probe-guided resampling.
- **Statistical model:** mixed-effects logistic regression of correctness on arm x load with random intercepts for item, stream template and key vocabulary set.
- **Multiple comparisons:** Holm across load levels, operators and transfer families reported on confirmation.
- **Robustness:** rank r variants; α = 0.5; DoM vs probe basis; alternative read-position rule; second ablation type for mediation; second family on the winning cell.
- **Figures:** (1) accuracy vs updates per key for each arm; (2) gain vs load with bootstrap band; (3) harm and entanglement panel; (4) live vs stale decodability before and after edit; (5) transfer bars with random-projection reference.

## 11. What we have to build (PROPOSAL)

| Item | Path (PROPOSAL) | Notes |
|---|---|---|
| Xiong task reconstruction | rc/rq4/e9/xiong_task/ | After full read; may be approximate |
| PI-LLM generator or adapter | rc/bench/pillm/ | Load and key-count dials; earlier-value question generator |
| D-GEN reassignment and distractor wrappers | reuse rc/bench/dgen/ with new templates | Harm-test questions from same streams |
| Distractor word-problem builder | rc/bench/distractor_wp/ | GSM-NoOp-style templates; programmatic answers |
| Read-position rule | rc/rq4/e9/read_positions.py | Template-based, label-free |
| Subspace fitting | rc/rq4/e9/stale_subspace.py | DoM and probe bases; selectivity control |
| Projection hook | rc/common/hooks/project_out.py | Plain PyTorch forward hook; per-layer basis and α |
| Attention down-weighting hook | rc/common/hooks/attn_reweight.py | Shared with RQ4-E3; nnsight or eager attention |
| Random-subspace sampler | rc/common/hooks/random_subspace.py | Matched rank, seeded |
| Entanglement checks | rc/rq4/e9/entanglement.py | Entity tracking and co-tracked variable accuracy |
| Mediation | reuse rc/rq4/common/mediation.py | Read-head ablations |
| Analysis | rc/rq4/e9/analysis.ipynb; reuse rc/common/stats/ | Slope bootstrap, TOST, Holm |

**Reused from shared infrastructure:** RQ4-E0 / PROG-E0 compatibility gate and baselines; D-GEN; RQ2 read-head localization; RQ4-E3 attention hook; common stats.

## 12. Tools and models

- **Plain PyTorch forward hooks on Hugging Face models:** projection edits (ground-truth path, DR-16 Proposed).
- **nnsight:** attention down-weighting and read-head patching or ablation. Attention reweighting needs access to attention probabilities; FlashAttention kernels may hide them, so eager attention may be required for that arm (slower).
- **vLLM:** hook-free SC and BoN baselines.
- **pyvene:** only if a DAS-trained subspace variant is added (not in this design).
- **Stats:** item-clustered bootstrap, mixed models, TOST, Holm.

**Model notes:**
- **Qwen3-8B:** plain GQA; long contexts for high-load PI-LLM streams are feasible; thinking mode should be off for PI-LLM retrieval (PI decision) to keep token cost bounded.
- **Qwen3.5-9B (hybrid Gated DeltaNet):** attention-only interventions reach only 8 of 32 layers; residual-stream projection still applies everywhere, but stale content may sit in recurrent state that the attention operator cannot reach. Scientifically interesting (interference in recurrent state) but not recommended as the E9 primary; hybrid recurrent carriage is deferred by DR-15.
- **Olmo 3 7B / Llama-3.1-8B-Instruct:** candidates for the second family; subspaces must be re-fitted per model (bases do not transfer across families).
- **Tokenization:** values that are multi-token in one tokenizer and single-token in another change where "value tokens" sit; the read-position rule and value-token spans must be computed per tokenizer.

## 13. Power, feasibility and compute

**Sensitivity (INFERENCE, back-of-envelope McNemar approximation from dossier §13.0; pilots replace these):**

| Discordant-pair rate | Detectable paired difference (80% power, alpha 0.05) | Approximate items |
|---|---|---|
| 20% | 10 points | about 160 |
| 20% | 5 points | about 630 |
| 10% | 5 points | about 310 |

- The gain-vs-load slope needs several load levels; with 4 to 6 levels, a few hundred items per level is the likely range (pilot decides).
- Transfer effects are expected to be smaller than in-task effects; the transfer contrast likely needs the larger end of the range.
- Pilot: about 100 streams per load level at 3 levels, to measure baseline accuracy decay and discordance.

**Compute (estimates, not measurements):**
- Dossier §14.1: E9 at 6 to 12 A100-40GB GPU-hours, about ₹500 to ₹1,010; main driver is long PI-LLM contexts.
- Second family on the winning cell: add 50 to 100% of inference cost; overhead 30 to 100%.
- Plausible all-in range (INFERENCE): about ₹800 to ₹2,500.
- **Budget context:** about ₹10,000 credits; all 11 RQ4 experiments together estimated at ₹8,000 to ₹19,300, so they do not all fit. E9 is in the dossier's inference-first bundle A (about ₹3,600 to ₹7,800 with E0, E1, E2, E3, E7 inference arms).
- **Storage:** activation caches at read positions for discovery streams (a few GB at selected layers, INFERENCE); bases and probes are small.

## 14. Falsification criteria and decision gates

**Preconditions:**
1. Compatibility gate passes.
2. Full read of Xiong et al. 2604.09670 done; Step 0 defined.
3. Step 0 replication gate passes; otherwise stop and report.
4. PI-LLM baseline shows load-dependent decline on the chosen model (otherwise there is no interference to relieve at the chosen loads).
5. Stale-subspace probes are selective on held-out discovery data.

**Outcomes:**
- **Support (L2):** identified projection beats matched random projection on PI-LLM with CI excluding zero; gain slope on load positive; beats prompting and token-matched SC.
- **Support (transfer, toward L4):** the fixed edit beats random projection on distractor word problems with CI excluding zero, without re-fitting, and the live/stale decodability signature moves there too; replicated in a second family.
- **Support (L3):** L2 plus signature and mediation share above a PI-set level.
- **Contradict:** identified projection does not beat random on PI-LLM (H9 falsified, per dossier); transfer gain equivalent to zero by TOST (H9-alt-a); entanglement or harm costs exceed gains by a PI-set rule (H9-alt-b).
- **Inconclusive:** wide CIs; report pilot discordance; do not upgrade.

## 15. Reproducibility checklist

- [ ] Model identifiers and hashes; tokenizer; chat template; thinking mode setting.
- [ ] Xiong task reconstruction notes and deviations from the paper.
- [ ] PI-LLM generator version, load levels, key vocabularies, seeds; checksums of splits.
- [ ] Read-position rule and unit tests.
- [ ] Subspace bases, ranks, layers, α or β, frozen before confirmation; random-subspace seeds.
- [ ] Decoding settings and seeds shared across arms; token and forward-pass counts.
- [ ] Harm and entanglement item generators and seeds.
- [ ] Pre-registration of primary contrast, transfer TOST margin and harm rule.
- [ ] Release code and bases; independent re-run before any result is called confirmed.

## 16. Risks

| Risk | Likelihood (INFERENCE) | Mitigation |
|---|---|---|
| Xiong et al. already report transfer or side effects in the full text | Unknown | Full read first; reposition |
| Step 0 cannot be reconstructed from the paper | Medium | Approximate replication, labelled; or contact-free re-implementation from PI-LLM |
| Stale content is not linearly separable at read positions | Medium | Attention operator as alternative; report negative |
| Suppression deletes needed history | High (expected) | Harm test as a pre-declared cost; report trade-off |
| Entanglement damage (Dai & Fan) | Medium | Entity tracking and co-tracked variable checks |
| Overlap with RQ4-E3 | High | Shared hooks; E9 owns suppression and transfer, E3 owns redirection and Guo replication |
| Long contexts slow hooked generation | Medium | Thinking off; short answers for PI-LLM; batch prefill |
| Governance: DR-14 and DR-15 constraints | Certain | Scope as transfer and side effects; no capacity grid; no stale-binding claim |

## 17. Open decisions for the PI

1. **Scope under DR-14 and DR-15:** run E9 as scoped here (single load axis, transfer focus); fold it into RQ4-E3 as E3's suppression arm; defer. Trade-off: a clean transfer test vs duplication with E3 and register constraints.
2. **Primary operator:** residual projection vs attention down-weighting. Trade-off: content vs selection interpretation; RQ1's value-format result should decide.
3. **Replication gate strictness:** require full Xiong replication vs accept approximate replication on PI-LLM. Trade-off: rigour vs feasibility given unknown task details.
4. **Harm rule:** how much loss on earlier-value questions is acceptable for a "relief" claim (for example harm not exceeding a PI-set fraction of gain). No literature threshold.
5. **Transfer families:** D-GEN wrappers only vs D-GEN plus GSM-NoOp-style. Trade-off: contamination-free vs closer to natural problems.
6. **Thinking mode:** off for all E9 tasks vs on for word problems. Trade-off: cost and comparability vs realism.
7. **TOST margin for transfer** and mediation threshold: set a priori or from pilot.

## 18. References used

All labels carried from the RQ4 dossier and notes; links as given there.

- Wang, Sun 2025, Unable to Forget: Proactive Interference Reveals Working Memory Limits in LLMs Beyond Context Length (PI-LLM), arXiv 2506.08184, [arXiv](https://arxiv.org/abs/2506.08184). ABSTRACT [CW, BG].
- Xiong, Ji-An, Huang, Wilson, Lee, Wei et al. 2026, Human-like Working Memory Interference in Large Language Models, arXiv 2604.09670, [arXiv](https://arxiv.org/abs/2604.09670). ABSTRACT [CW].
- Tang, Zhao, Franco, Wijaya, Mueller, Schuster, Kim 2026, Do Language Models Track Entities Across State Changes?, arXiv 2605.30233, [arXiv](https://arxiv.org/abs/2605.30233). ABSTRACT [CW].
- Dai, Fan 2026, A minimal probe of task modeling in language models, arXiv 2605.02028, [arXiv](https://arxiv.org/abs/2605.02028). ABSTRACT [CW].
- Guo, Fang, Gu, Spanos, Demmel, Lavaei 2026, When Context Changes: Understanding Update Failures in LLMs, arXiv 2609.38866, [arXiv](https://arxiv.org/abs/2609.38866). ABSTRACT [CW].
- Oh, Demberg 2026, A retrieval conditioned rebinding circuit for dynamic entity tracking, arXiv 2606.08644, [arXiv](https://arxiv.org/abs/2606.08644). ABSTRACT [CW].
- Kim, Schuster 2023, Entity Tracking in Language Models, ACL 2023, arXiv 2305.02363 (no link in notes). UNVERIFIED [BG].
- Mirzadeh et al. 2024, GSM-Symbolic (GSM-NoOp), arXiv 2410.05229 (no link in notes). UNVERIFIED [BG].
- Gema et al. 2025, Inverse Scaling in Test-Time Compute, [arXiv](https://arxiv.org/abs/2507.14417v2). ABSTRACT [IV].
- Sutter, Minder, Hofmann, Pimentel 2025, The Non-Linear Representation Dilemma, [arXiv](https://arxiv.org/abs/2507.08802v2). ABSTRACT [MC].
- Tanyel, Ayvaz 2026, Whose Effect Is It?, [PDF](https://arxiv.org/pdf/2611.05033). FULL partial [MC].
- Vogels et al. 2025, In-Distribution Steering, [HTML](https://arxiv.org/html/2510.13285v1). FULL summarised [MC].
- Miller, Chughtai, Saunders 2024, Transformer Circuit Faithfulness Metrics Are Not Robust, [HTML](https://arxiv.org/html/2407.08734v1). FULL [MC].
- SteeringSafety (formerly SteeringControl) 2025, arXiv 2509.13450, [arXiv](https://arxiv.org/abs/2509.13450). ABSTRACT [BG].
- Polo et al. 2024, tinyBenchmarks; Zhou et al. 2023, IFEval; Wang et al. 2024, MMLU-Pro (no links in notes). UNVERIFIED [BG].
- Nguyen, Pham & Nguyen, EMNLP 2026, probe-guided prefix resampling: cited from the brief (DR-13); not in the RQ4 dossier; label UNVERIFIED here.
- Programme-internal: RQ4 dossier (27 Nov 2026); 29 Nov Programme Synthesis and Decision Register (DR-12 to DR-16, as summarised in the 1 Dec brief).
