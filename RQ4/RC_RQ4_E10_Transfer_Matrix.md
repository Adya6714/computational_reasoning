# RC Programme, RQ4-E10: Transfer matrix across tasks and families (Design document)

- **Date:** 1 December 2026
- **PI:** Adya Srivastava
- **Status:** Design for PI review. In the RQ4 registry by PI instruction (1 Dec 2026). Not approved to run; nothing frozen; no compute spent; no repository touched.
- **Skills:** Experimental Designer skill protocol followed (loaded by the coordinating session)
- **Source basis:** RQ4 dossier (27 Nov 2026) sections 3, 7, 8, 9, 11 (D10), 12, 13.0, 13 (E10), 14, 15; RQ4 notes [ST], [ET], [IV], [MC], [BG], [CW]; shared brief of 1 Dec 2026. The Projects tool was not available in this session, so the 29 Nov decision register and the RQ1 design are cited only as summarised in the brief.

---

## 0. At a glance

- **Claim (if it succeeds):** a mechanism-level fix fitted on one task transfers unchanged to another task when RQ1 classifies the two tasks as sharing the intermediate-value format, and not otherwise; the transfer is not explained by surface similarity or by a generic change in output length (target L4 for the fix that transfers).
- **Question:** do RQ4 improvements generalize across tasks and model families, and what predicts where they generalize?
- **RQ4 link:** the second half of RQ4 ("do these improvements generalize"). It is the programme's generalization test for fixes that passed L2 elsewhere.
- **Entry rule:** only fixes that reached L2 in RQ4-E1 to RQ4-E9 enter. If none do, E10 does not run.
- **Benchmarks:** 3 to 4 source and target tasks spanning RQ1 format classes (candidates: D-GEN, F-EXEC, PI-LLM, entity tracking, carry arithmetic; Reasoning Gym held-out tasks, BBEH per-skill subsets and CLRS-Text families as additional targets).
- **Model class:** primary model plus a second family (recipe re-derivation; direct vector transfer only where dimensions allow).
- **Training:** no new training; reuses fits (vectors, head sets, masks, adapters) from the source experiments. If an E4 adapter enters, re-fitting per source task is training (cost noted).
- **Estimated cost:** 8 to 20 A100-40GB GPU-hours, about ₹670 to ₹1,680 (dossier §14, INFERENCE); scales with tasks squared.
- **Biggest risk:** too few tasks (3 to 4) and too few passing fixes to separate format match from surface similarity with any power; and the risk that nothing reaches L2 so E10 never runs.

## 1. The claim

Evidence levels follow the dossier's proposed 4-level standard (§7.2, HYPOTHESIS, not frozen).

**If H10 is supported, by level reached:**
- **L1 (behaviour change):** a fix fitted on task A changes accuracy on task B without re-fitting.
- **L2 (mechanism-specific behaviour change):** the transferred fix beats the same-procedure random control transferred in the same way (random direction, random components) on task B, at matched output length.
- **L3 (mechanistic improvement on B):** patching on task B shows the transferred fix acts through components that task B also uses (component overlap above random), and the internal signature from the source experiment (for example, read-site decodability or attention routing) moves on B.
- **L4 (generalized mechanistic improvement):** the fix holds beyond the fitting distribution on pre-declared axes (other task with matched format, held-out templates, OOD length), the signature holds there, and the recipe re-derived in a second family shows the same pattern; plus an independent re-run. E10 is the only RQ4 experiment designed to reach L4 by construction, but only for fixes that already reached L3 in their source experiment.

**Scientific claim about generalization (if H10 holds):** transfer is predicted by RQ1's value-format classification, which supports a mechanism-level account of what the fix changes (INFERENCE target).

**If it fails:**
- Transfer ratio does not differ between format-matched and mismatched pairs: "RQ1 format does not predict transfer" (H10 falsified, per dossier).
- Transfer tracks surface overlap: H10-alt-a.
- Transfer disappears at matched output length: H10-alt-b (what transfers is a style effect).
- No transfer at all: fixes are task-specific; RQ4's generalization half is answered negatively for these fixes.

**What E10 can never claim:**
- Generalization for fixes that did not enter (the entry rule limits scope).
- That a fixed vector transfers across model families in general (bases are not aligned; cross-family results are about recipes, INFERENCE from [ST]).
- Anything about tasks outside the matrix.

## 2. Scientific question and hypotheses

**Question:** does a fix localized and fitted on task A (vector, head set, subspace or LoRA mask) work on task B, and in a second model family, without re-derivation?

**Primary hypothesis (HYPOTHESIS, not approved):**
- **H10:** a fix fitted on task A transfers unchanged to task B when RQ1 says A and B share the value format, and not otherwise.

**Competing hypotheses and distinguishing predictions:**

| Hypothesis | Transfer ratio, format-matched pairs | Transfer ratio, mismatched pairs | Relation to surface similarity | At matched output length | Component overlap A vs B |
|---|---|---|---|---|---|
| H10 (format) | High | Low | Weak after controlling format | Preserved | High for matched pairs |
| H10-alt-a (surface) | Tracks surface overlap | Tracks surface overlap | Strong, explains format effect | Preserved | Tracks surface |
| H10-alt-b (style) | Similar across pairs | Similar across pairs | Weak | Vanishes | Unrelated |
| H10-alt-c (universal mechanism) | High | High | Weak | Preserved | High everywhere |
| H10-alt-d (no transfer) | Near zero | Near zero | n/a | n/a | Low |
| H10-alt-e (harm in mismatched) | Positive | Negative (fix hurts) | Weak | Preserved | Low for mismatched |

H10-alt-e matters for deployment: a fix that hurts where its mechanism is absent is a side effect, not only a null.

## 3. How it associates to RQ4

- **RQ4:** "Can interventions on the underlying computational mechanisms improve reasoning reliability, and do these improvements generalize?"
- **Which half:** the second half ("do these improvements generalize"). E10 is the dossier's dedicated generalization test (D10).
- **Mechanism intervened on:** whatever the entering fix targets (read-site value representations from RQ4-E1 or E2; read routing from E3; components from E4; use-targeted objective from E5; verification heads from E6; grafted components from E8; interference subspaces from E9). E10 asks whether these components or subspaces are shared across tasks with different surface forms.

**Dependencies:**
- **RQ1** ("What computational information and state do language models internally represent, and how are these representations organized?"): the format classification of each task (content vs pointer vs reconstruction vs mixture, per the dossier §15.1 framing), produced and frozen before E10 sees any transfer result. This is the load-bearing input.
- **RQ2** ("How do language models transform, update, maintain, and use computational information during multi-step reasoning?"): shared components across tasks (localization per task, used for the component-overlap analysis).
- **RQ3** ("How do computational errors arise, persist, and propagate, and under what conditions are they detected, corrected, bypassed, or recovered from?"): not directly; error-type stratification optional.
- **Other RQ4 experiments:** at least one fix passing L2 in RQ4-E1 to E9 (E7 is a comparison frame; its winning arm enters only if it is itself one of these fixes). RQ4-E0 supplies tasks and the compatibility gate.

**Conflicts with the 29 Nov decision register (flagged, not resolved):**
- E10 has no direct conflict, but it inherits the status of each entering fix: fixes from RQ4-E6 and E8 (deferred by DR-15), E9 (capacity grid deferred, DR-15), the E1 error-awareness arm (rejected as contribution, DR-14) and the E3 staleness replication (DR-14) can only enter if the PI has activated them.
- **DR-13:** for the most-transferring fix, pass@1 at fixed tokens vs compute-matched SC/best-of-N and Nguyen-style probe-guided prefix resampling on target tasks; mediation on target; rescue/break per cell.
- **DR-12:** if E10 runs for Paper B, the entering fix is the Paper B arm chosen by the PROG-E2 rule.

## 4. Evidence base

**What the literature shows (labels carried from the dossier):**
- A MATH-derived SEAL vector transfers to GSM8K, LiveCodeBench and NaturalPlan; in-domain vectors helped less (Chen et al. 2025, 2504.07986, FULL [ST]).
- Cross-model "generalisation" in steering means the recipe re-derived per model; base-to-reasoning vector transfer (cosine about 0.74) works in one direction only (INFERENCE in [ST] from Ward et al. 2025, FULL).
- Steerability ID vs OOD Spearman 0.891 (Llama) and 0.694 (Qwen); up to about half of inputs anti-steerable on many datasets (Tan et al. 2024, 2407.12404, FULL partial [MC]).
- Arithmetic error detectors transfer to GSM8K addition steps at about 85% (detection, not correction) (Sun et al. 2025, 2507.12379, FULL [IV]).
- 6 of the top-10 GSM8K heads overlap with heads found on synthetic arithmetic; synthetic-arithmetic head tuning improves word-problem benchmarks (Zhang et al. ICML 2024, 2409.01659, FULL approximate [ET]).
- Venhoff et al.'s hybrid recipe is re-derived per base/thinking pair; some pairs recover about 0% (2510.07364, FULL [ST]).
- Generalization claims are mostly within-family, and no reasoning-steering paper tests prompt-format robustness (dossier §8, INFERENCE).

**Closest competing work:** SEAL 2025; Zhang et al. 2024; Sun et al. 2025.

**Residual gap (INFERENCE):** no direct test of read-site fix transfer from one task to another ([CW] gap), and no test of whether a representational classification (format) predicts transfer.

**Novelty risk:** Medium-Low (dossier §12). The contribution depends on having fixes worth transferring.

## 5. Design overview

- **Entry set F:** fixes that reached L2 in RQ4-E1 to E9 (each with its own random control). Expected size 0 to 3 (INFERENCE).
- **Task set T:** 3 to 4 tasks, chosen to include at least one format-matched and one mismatched pair per RQ1 classification. All ordered pairs (A, B), A ≠ B, plus the diagonal (A, A) as the in-task reference.
- **Estimand (primary candidate, PI to decide):** difference in mean transfer ratio between format-matched and format-mismatched ordered pairs, for each entering fix.
- **Unit of randomization:** item within target task (generator seed); every target item evaluated under every source-fitted version.
- **Unit of analysis:** cell (fix x source x target) for the ratio; item within cell for the gain.
- **Factors:** fix (in F); source task; target task; control type (fix, transferred random control); model family (primary; second by re-derivation).

| Comparison | Content | Rules out |
|---|---|---|
| Primary | Transfer ratio, matched vs mismatched pairs | Format does not predict transfer |
| Specificity per cell | Transferred fix vs transferred random control on B | Generic perturbation |
| Surface | Ratio regressed on format match and surface-overlap score jointly | H10-alt-a |
| Style | Gains at length-matched decoding vs unmatched | H10-alt-b |
| Upper reference | Target-fitted fix (diagonal) | Defines ratio denominator |
| Cross-family | Recipe re-derived in family 2; matrix pattern compared | Family-specific transfer |
| Component overlap | Localization on A vs on B, overlap vs random | Mechanistic basis of transfer |

## 6. Benchmarks and ground truth

**Candidate tasks (all Proposed; choice depends on RQ1 classification):**
- **D-GEN** assignment chains (numeric content values; reassignment; distractors).
- **F-EXEC** traced Python execution (variable states of mixed types).
- **PI-LLM** key-value retrieval under interference (possibly pointer-like retrieval; ABSTRACT [BG]).
- **Entity tracking boxes** (entity-to-container bindings; UNVERIFIED details [BG]).
- **Carry arithmetic** (digit-level intermediate values).
- **Additional targets only (not sources):** Reasoning Gym held-out task families (ABSTRACT [BG]; verifiers check final answers), BBEH per-skill subsets (ABSTRACT [BG]), CLRS-Text algorithm families (SECONDARY [BG]).

**Format labels:** each task gets an RQ1 format label (content, pointer, reconstruction, mixture) from the RQ1 experiments, recorded with its evidence and frozen before E10 confirmation. Tasks whose RQ1 label is "unclear" are excluded from the primary contrast and reported separately.

**Ground truth:** programmatic for all source tasks; verifier-based for Reasoning Gym; exact-match for BBEH where applicable. No LLM labels or judges.

**Splits (per task):**
- **Fitting split:** used only to fit the fix on that task (source role), with the source experiment's procedure.
- **Selection split:** hyperparameter choice (layer, strength, rank) on the source task only.
- **Target evaluation split:** fresh seeds; used when the task is a target; never used for fitting or selection of any fix.
- **Held-out templates and OOD length:** for the L4 axes on the most-transferring fix.

**Leakage prevention:** strength and site are chosen on the source task only, never tuned on the target (otherwise the cell measures re-fitting, not transfer). Seeds and template IDs logged per role.

**Contamination control:** fresh generation for programmatic tasks; F-EXEC input re-sampling; BBEH and Reasoning Gym reported separately with their contamination caveats.

**Item counts (ranges, to be fixed by pilot):** 300 to 1,000 target items per cell for the gain; cells with smaller in-task gains need more (ratio stability).

## 7. Controls and baselines

| Control or baseline | Alternative explanation it rules out |
|---|---|
| Random-direction or random-component version of each fix, fitted on A by the same procedure and transferred to B | Any edit of that size helps B |
| Length-matched decoding (cap or pad generation to the unedited length distribution on B) | Transfer of a style effect (H10-alt-b) |
| Target-fitted fix (diagonal) | Defines the achievable in-task gain |
| B-common prompting on target ("check each intermediate value", restate) | Equal-cost prompting does as well on B |
| Token-matched SC/BoN and probe-guided prefix resampling on B, for the most-transferring fix (DR-13) | Selection or compute |
| Surface-overlap score as covariate (n-gram Jaccard of prompts, shared answer format) | Surface similarity (H10-alt-a) |
| Shuffled format labels (permutation of format labels across tasks) | Chance association with format |
| Second family recipe re-derivation | Family-specific artefact |

## 8. Interventions and implementation

**Step 1: assemble entering fixes.** For each fix in F, take its frozen recipe from the source experiment (site selection rule, fitting procedure, strength rule, controls). The recipe, not the fitted object, is what gets applied to each source task.

**Step 2: fit on each source task.** Run the recipe on each task's fitting split to produce fix_A (vector, subspace, head set, mask or adapter), with the selection split used for strength and site. Produce the matched random control the same way.

**Step 3: apply unchanged to each target.** Apply fix_A to target B at positions defined by B's own rule (for example, the read position rule of the source experiment, re-expressed on B's template). Positions are the only element mapped per task; the mapping rule is fixed in advance and does not use B's labels. Where a fix cannot be expressed on B (no analogous position), the cell is marked "not applicable" rather than forced.

**Step 4: second family.** Re-derive each recipe in family 2 on each source task and repeat. Direct transfer of fitted vectors across families is attempted only if hidden sizes and layer counts match, and even then is labelled exploratory because residual bases are not aligned (INFERENCE). The primary cross-family question is whether the same matrix pattern (matched > mismatched) appears.

**Step 5: mechanistic check on target.** For each cell, run the RQ2 localization pipeline on B and compute the overlap between components used by A's fix and components that matter on B, vs random size-matched sets (permutation).

**On-manifold checks:** off-manifold distance of edited activations on B (Mahalanobis in PCA space of B's natural activations); perplexity under the unedited model; unparseable rate. A fix fitted on A may be off-manifold on B even if on-manifold on A.

## 9. Measurements

- **Gain on target:** G(A→B) = acc_B(fix_A) − acc_B(unedited), pass@1 at fixed token budget.
- **Transfer ratio:** TR(A→B) = G(A→B) / G(B→B). Computed only when G(B→B) has a CI excluding zero (otherwise the denominator is unstable; such cells report G only). Bootstrap CI over target items, resampling numerator and denominator jointly.
- **Specific transfer:** G(A→B) minus the gain of the transferred random control.
- **Rescue and break** per item on B; harm in mismatched cells (H10-alt-e).
- **Length-matched gain:** G under length-matched decoding.
- **Surface-overlap score** per pair (pre-computed, no model involved).
- **Component overlap** between A and B localizations; correlation with TR across cells.
- **Internal signature on B:** the source experiment's pre-registered signature measured on B (for example, read-site decodability, attention to the correct position).
- **Side effects (SE-common) for the most-transferring fix:** KL to unedited model on neutral text; IFEval, MMLU-Pro or tinyBenchmarks; fluency without AI judge.

## 10. Analysis plan

- **Primary outcome and contrast:** for each entering fix, mean TR over format-matched ordered pairs minus mean TR over mismatched ordered pairs. Inference by a permutation test over format labels (exact, given few tasks) and by a cell-clustered bootstrap.
- **Secondary:** per-cell specific transfer with paired item-level bootstrap; regression of TR on format match and surface overlap jointly; length-matched vs unmatched; component overlap vs TR; harm in mismatched cells; cross-family pattern agreement.
- **Statistical model:** mixed-effects model of item correctness on (edited vs unedited) x format-match, with random effects for source task, target task and item; fix as a fixed effect when several fixes enter.
- **Multiple comparisons:** Holm over the matrix cells for per-cell claims; the primary contrast is a single test per fix.
- **Nulls:** TOST for "matched = mismatched" at a PI-set margin; TOST for per-cell transfer equivalent to zero.
- **Power caveat:** with 3 to 4 tasks there are only 6 to 12 ordered pairs; the primary contrast has few degrees of freedom whatever the item count. Report effect sizes with CIs and the permutation distribution, and avoid strong claims from a single fix.
- **Figures:** (1) transfer-ratio heatmap per fix (source x target), cells marked by format match; (2) TR vs surface overlap scatter coloured by format match; (3) length-matched vs unmatched gains; (4) component overlap vs TR; (5) cross-family matrix side by side.

## 11. What we have to build (PROPOSAL)

| Item | Path (PROPOSAL) | Notes |
|---|---|---|
| Fix recipe registry | rc/rq4/e10/recipes.yaml, rc/rq4/e10/recipe_loader.py | Frozen recipes from E1 to E9; each with its control recipe |
| Task registry with format labels | rc/rq4/e10/tasks.yaml | RQ1 format label, evidence pointer, freeze date |
| Position mapping rules | rc/rq4/e10/positions.py | Per-task rule for where each fix type applies; unit tests |
| Matrix runner | rc/rq4/e10/run_matrix.py | Fits per source; applies to all targets; logs cells |
| Length-matched decoding | rc/common/gen/length_match.py | Caps or forces lengths to the unedited distribution |
| Surface-overlap scorer | rc/rq4/e10/surface_overlap.py | n-gram Jaccard and answer-format features; no model |
| Component overlap | rc/rq4/e10/component_overlap.py | Uses RQ2 localization outputs; permutation |
| Second-family adapter | rc/rq4/e10/family2.py | Re-derivation per recipe |
| Analysis | rc/rq4/e10/analysis.ipynb; reuse rc/common/stats/ | Ratio bootstrap, label permutation, TOST, Holm |

**Reused from shared infrastructure:** all source-experiment code (hooks, fitting scripts, random-control samplers); RQ4-E0 / PROG-E0 compatibility gate; D-GEN, F-EXEC, PI-LLM adapters; common stats.

## 12. Tools and models

- **Plain PyTorch forward hooks:** applying vectors, projections and head scaling (DR-16 Proposed).
- **nnsight:** attention edits and target-task localization.
- **PEFT LoRA:** only if an RQ4-E4 or E5 adapter enters; re-fitting per source task is training and must be budgeted.
- **vLLM:** hook-free baselines and evaluation of weight-space fixes (masks, grafts, merged adapters).
- **Reasoning Gym generators and verifiers:** additional targets (repository details UNVERIFIED [BG]).
- **Stats:** bootstrap, permutation over format labels, mixed models, TOST, Holm.

**Model notes:**
- **Primary model (Qwen3-8B, Qwen3.5-9B, Llama-3.1-8B-Instruct or Olmo 3 7B; DR-05):** E10 uses whatever the source experiments used.
- **Qwen3.5-9B:** attention-only fixes reach only 8 of 32 layers, so some fixes may be "not applicable" on some tasks; record this rather than substituting.
- **Second family:** fitted objects do not transfer across families in general; the cross-family test is about recipe and pattern.
- **Tokenization:** digit tokenization differs between Qwen and Olmo; position mapping rules must be tokenizer-aware.

## 13. Power, feasibility and compute

**Sensitivity per cell (INFERENCE, back-of-envelope McNemar approximation from dossier §13.0; pilots replace these):**

| Discordant-pair rate | Detectable paired difference (80% power, alpha 0.05) | Approximate items per cell |
|---|---|---|
| 20% | 10 points | about 160 |
| 20% | 5 points | about 630 |
| 10% | 5 points | about 310 |

- **Matrix size:** with k tasks and f fixes, cells = f x k x k (including diagonal), times 2 for random controls, times 2 for the second family. For f = 2, k = 4: 64 cells before the second family (INFERENCE arithmetic).
- **The primary contrast is limited by the number of task pairs, not items.** With 4 tasks, at most 12 ordered pairs; a strong format effect is detectable only if it is large and consistent (INFERENCE).
- **Pilot:** run the diagonal and two off-diagonal cells for one fix to measure in-task gain and ratio stability.

**Compute (estimates, not measurements):**
- Dossier §14.1: E10 at 8 to 20 A100-40GB GPU-hours, about ₹670 to ₹1,680; cost driver is tasks squared.
- Second family: add 50 to 100% of inference cost; overhead 30 to 100%. If an adapter fix enters, re-fitting per source adds training cost (A100-80GB, see E4 estimates in dossier §14.1).
- Plausible all-in range for inference-only fixes (INFERENCE): about ₹1,100 to ₹4,700.
- **Budget context:** about ₹10,000 credits; all 11 RQ4 experiments together estimated at ₹8,000 to ₹19,300, so they do not all fit. E10 is not in any of the dossier's bundles A to C; it would need budget reserved after a fix passes L2.
- **Storage:** fitted objects per source task (vectors and masks are small; adapters tens to hundreds of MB each, INFERENCE); evaluation logs.

## 14. Falsification criteria and decision gates

**Preconditions:**
1. At least one fix has reached L2 in RQ4-E1 to E9, with its random control and frozen recipe.
2. RQ1 format labels exist and are frozen for at least one matched and one mismatched pair.
3. Each source task shows an in-task gain with CI excluding zero for the entering fix (needed for TR).
4. Position mapping rules are written and tested before any target evaluation.

**Outcomes:**
- **Support H10:** matched-pair TR exceeds mismatched-pair TR with CI excluding zero (and permutation p below the pre-set level), the effect survives adding surface overlap as a covariate, and persists at matched length.
- **Toward L4:** for the most-transferring fix, transfer holds on held-out templates and OOD length, the internal signature moves on target, and the pattern replicates in the second family and in an independent re-run.
- **Contradict:** TR does not differ between matched and mismatched pairs (TOST equivalence; H10 falsified, per dossier); or surface overlap explains the effect (H10-alt-a); or gains vanish at matched length (H10-alt-b).
- **Inconclusive:** too few pairs or unstable ratios; report cell-level gains and do not claim a format effect.
- **Gate not met:** no fix reaches L2; E10 does not run, and RQ4's generalization half is reported as untested rather than negative.

## 15. Reproducibility checklist

- [ ] Recipe registry with source-experiment commit references and frozen dates.
- [ ] Task registry with RQ1 format labels, evidence and freeze date (before E10 results).
- [ ] Position mapping rules and unit tests.
- [ ] Seeds for fitting, selection and evaluation splits per task; checksums.
- [ ] Random-control seeds per cell.
- [ ] Decoding settings, budgets and length-matching rules.
- [ ] Surface-overlap feature definitions.
- [ ] Second-family model identifiers and re-derivation logs.
- [ ] Pre-registration of primary contrast and TOST margin; independent re-run before any result is called confirmed.

## 16. Risks

| Risk | Likelihood (INFERENCE) | Mitigation |
|---|---|---|
| No fix reaches L2 | Medium-High given the literature's negative pattern (dossier §9) | E10 does not run; report as untested |
| Too few tasks for the format contrast | High | Add targets (Reasoning Gym, CLRS-Text) as target-only; report cell-level effects |
| RQ1 format labels unclear for some tasks | Medium | Exclude from primary; report separately |
| Position mapping changes the fix, not only its location | Medium | Pre-declared rules; "not applicable" cells rather than ad hoc mapping |
| Ratio instability from small in-task gains | Medium | Denominator CI requirement; report G alongside TR |
| Style effects masquerading as transfer | Medium | Length-matched decoding |
| Cost grows with tasks squared and with adapters | Medium | Limit k to 4; inference-only fixes first |
| Governance: entering fixes may be deferred or rejected by DR-14/DR-15 | Depends on fix | Entry only for PI-activated fixes |

## 17. Open decisions for the PI

1. **Entry rule:** strict L2 in the source experiment vs L2 plus an L3 signature (needed for any L4 claim). Trade-off: more fixes enter vs only fixes that can support a mechanistic transfer claim.
2. **Task set:** which 3 to 4 tasks, and whether to add target-only tasks (Reasoning Gym, BBEH, CLRS-Text). Trade-off: coverage vs cost (tasks squared) and label clarity.
3. **Primary metric:** transfer ratio vs absolute specific transfer gain. Trade-off: normalisation across tasks vs stability.
4. **Second family:** reserve budget now vs decide after the primary matrix. Trade-off: L4 eligibility vs budget risk (dossier §16 item 2).
5. **Length matching method:** hard cap vs matched-length sampling. Trade-off: simplicity vs distortion of answers near the cap.
6. **Adapter fixes:** allow E4/E5 adapters to enter (re-fitting per source is training) vs inference-only fixes. Trade-off: breadth vs cost.
7. **TOST margin** for "matched = mismatched" and for per-cell null transfer.

## 18. References used

All labels carried from the RQ4 dossier and notes; links as given there.

- Chen, Zhang, Hong, Kundu, Wang 2025, SEAL: Steerable Reasoning Calibration of Large Language Models for Free, arXiv 2504.07986, [HTML](https://arxiv.org/html/2504.07986v3). FULL [ST].
- Ward, Lin, Venhoff, Nanda 2025, Reasoning-Finetuning Repurposes Latent Representations in Base Models, [HTML](https://arxiv.org/html/2507.12638). FULL [ET, ST].
- Venhoff, Arcuschin, Torr, Conmy, Nanda 2025, Base Models Know How to Reason, Thinking Models Learn When, [HTML](https://arxiv.org/html/2510.07364v3). FULL [ST].
- Tan, Chanin, Lynch, Paige, Kanoulas, Garriga-Alonso, Kirk 2024, Analysing the Generalisation and Reliability of Steering Vectors, [arXiv](https://arxiv.org/abs/2407.12404). FULL partial [MC]; ABSTRACT [ST].
- Sun, Stolfo, Sachan 2025, Probing for Arithmetic Errors in Language Models, EMNLP 2025, [arXiv](https://arxiv.org/abs/2507.12379). FULL [IV].
- Zhang, Wan, Zhang, Cheung, Tian, Shen, Ye 2024, Interpreting and Improving Large Language Models in Arithmetic Calculation, ICML 2024, [arXiv](https://arxiv.org/abs/2409.01659). FULL [ET] (table approximate).
- Wang, Sun 2025, PI-LLM, [arXiv](https://arxiv.org/abs/2506.08184). ABSTRACT [CW, BG].
- Kim, Schuster 2023, Entity Tracking in Language Models, arXiv 2305.02363 (no link in notes). UNVERIFIED [BG].
- Stojanovski et al. 2025, Reasoning Gym, [arXiv](https://arxiv.org/abs/2505.24760). ABSTRACT [BG].
- Kazemi et al. 2025, BIG-Bench Extra Hard (BBEH), [arXiv](https://arxiv.org/abs/2502.19187). ABSTRACT [BG].
- Markeeva et al. 2024, CLRS-Text, [arXiv](https://arxiv.org/abs/2406.04229). SECONDARY [BG].
- Panda, Kadasi, Upperwal, Singh 2026, When LLMs Stop Following Steps, [arXiv](https://arxiv.org/abs/2605.00817). ABSTRACT [BG].
- Kudo et al. 2024, LLMs Faithfully and Iteratively Compute Answers During CoT, [arXiv](https://arxiv.org/abs/2412.01113). ABSTRACT [CW].
- Vogels et al. 2025, In-Distribution Steering, [HTML](https://arxiv.org/html/2510.13285v1). FULL summarised [MC].
- Nguyen, Pham & Nguyen, EMNLP 2026, probe-guided prefix resampling: cited from the brief (DR-13); not in the RQ4 dossier; label UNVERIFIED here.
- Programme-internal: RQ4 dossier (27 Nov 2026); 29 Nov Programme Synthesis and Decision Register (DR-05, DR-12 to DR-16, as summarised in the 1 Dec brief); RQ1 Experimental Design (29 Nov 2026) for format classification (not read in this session).
