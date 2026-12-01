# RC Programme, RQ4-E8: Stage-checkpoint circuit diff and restricted grafting (Design document)

- **Date:** 1 December 2026
- **PI:** Adya Srivastava
- **Status:** Design for PI review. In the RQ4 registry by PI instruction (1 Dec 2026). Not approved to run; nothing frozen; no compute spent; no repository touched.
- **Skills:** Experimental Designer skill protocol followed (loaded by the coordinating session)
- **Source basis:** RQ4 dossier (27 Nov 2026) sections 3, 8, 9, 11 (D8), 12, 13.0, 13 (E8), 14, 15; RQ4 notes [ET], [CW], [MC], [BG]; shared brief of 1 Dec 2026. The Projects tool was not available in this session, so the 29 Nov decision register is cited only as summarised in the brief.

---

## 0. At a glance

- **Claim (if it succeeds):** the weight change that RLVR makes to an Olmo 3 7B checkpoint is concentrated on independently identified intermediate-value circuits, and grafting only that part of the delta into the earlier-stage checkpoint recovers more of the RLVR gain than a size- and layer-matched random graft (target L2, stretch L3).
- **Question:** do post-training stages (SFT, DPO, RLVR) change the circuits that write and read intermediate values, and is that change what carries the accuracy gain?
- **RQ4 link:** both halves, through a weight-space intervention (restricted grafting) whose target is chosen mechanistically; mechanism = RQ2-identified write and read components for intermediate values.
- **Benchmarks:** carry arithmetic (to connect with Dalton 2611.13552), D-GEN, F-EXEC; Yan-style contamination check; side-effect panel.
- **Model class:** Olmo 3 7B stage checkpoints only (Think or Instruct line; PI decision). Requires DR-05 to adopt Olmo.
- **Training:** no. Grafting is weight arithmetic; no gradient steps.
- **Estimated cost:** 8 to 16 A100-40GB GPU-hours, about ₹670 to ₹1,340 (dossier §14, INFERENCE), before overhead.
- **Biggest risk:** the RLVR delta is diffuse or low-rank everywhere (RELEX), so identified and random grafts tie; and novelty risk is Medium-High because Dalton already studies the same checkpoints and task. Governance: DR-15 defers stage checkpoints (Paper C).

## 1. The claim

Evidence levels follow the dossier's proposed 4-level standard (§7.2, HYPOTHESIS, not frozen).

**If H8 and H8b are supported, by level reached:**
- **L1 (behaviour change):** grafting a restricted part of the RLVR delta into the SFT (or DPO) checkpoint raises pass@1 on fresh carry, D-GEN and F-EXEC items relative to the receiving checkpoint.
- **L2 (mechanism-specific behaviour change):** the identified-component graft recovers a larger share of the donor-receiver gap than size- and layer-matched random grafts (several draws), and the per-component delta mass on identified components lies above the random-draw distribution in the overlap permutation test.
- **L3 (mechanistic improvement):** additionally, (a) components were localized in the receiving checkpoint by a method different from the graft (path patching or EAP-IG on D-GEN, not weight-delta magnitude), (b) the pre-registered internal signature moves in the grafted model as in the donor (for example use-test or CMAP effect at identified sites), and (c) removing the identified-component part from the full delta (complement graft) loses a PI-set share of the gain (mediation-style test).
- **L4 (generalized):** not reachable here: one model family is the only one with these stage checkpoints in programme context. A second open-checkpoint family was not checked in the notes.

**If it fails:**
- Overlap within the random distribution: "RLVR's weight change on Olmo 3 7B is not concentrated on intermediate-value circuits" (consistent with RELEX's low-rank account, ABSTRACT, and with Mukherjee et al.'s sparsity being unrelated to identified circuits, untested).
- Overlap above random but identified graft ties random graft: "RLVR touches the circuits, but the gain does not need those changes specifically" (parallel to CT-SFT's random-head competitiveness, FULL).
- Contamination check positive: part of the gain is a memorization route (Yan et al. pattern, FULL), and grafting results on contaminated items are excluded from mechanistic claims.

**What E8 can never claim:**
- That RLVR "creates new reasoning computation"; at most that its weight change on identified components carries a measured share of the gain.
- Anything beyond Olmo 3 7B and the tested tasks.
- That a graft is a deployable method; it presupposes access to the RLVR checkpoint.

## 2. Scientific question and hypotheses

**Question:** do post-training stages change the identified intermediate-value circuits, or the components that read them, and is the change concentrated on those circuits?

**Hypotheses (HYPOTHESIS, not approved):**
- **H8 (overlap):** per-stage weight deltas (SFT to DPO to RLVR) put more delta mass on the RQ2-identified intermediate-value components than size-matched random components ([ET] HYPOTHESIS).
- **H8b (graft):** grafting the RLVR delta only on identified components into the receiving checkpoint recovers more of the RLVR gain than a size-matched random graft.

**Competing hypotheses and distinguishing predictions:**

| Hypothesis | Overlap test | Identified graft vs random graft | Full graft | Contamination check | Probe decodability by stage |
|---|---|---|---|---|---|
| H8 + H8b | Above random 95th percentile | Identified > random, CI excludes zero | Recovers most of gap | Clean | Flat (per Dalton) |
| H8-alt-a (diffuse or low-rank everywhere; RELEX) | Within random distribution | Tie | Recovers gap; rank-1 projection also recovers | Clean | Flat |
| H8-alt-b (non-reasoning routes: format, memorization; Shao, Yan) | Any | Tie on fresh items; any gain concentrated on possibly contaminated items | Recovers gap mainly on contaminated items or via format | Positive (perplexity paradox) | Flat |
| H8-alt-c (readers, not writers) | Above random only for read components | Graft of read components > write components | Recovers gap | Clean | Flat while use test rises |
| H8-alt-d (overlap without necessity; CT-SFT pattern) | Above random | Tie | Recovers gap | Clean | Flat |
| H8-alt-e (stage interaction) | Above random | Graft fails unless DPO delta is included | Full SFT-to-RLVR graft needed | Clean | Flat |

H8-alt-c reflects the dossier's note that Dalton finds carry decodability similar across SFT and RLVR while accuracy differs (ABSTRACT): the change may be in who reads the value, not in how it is written.

## 3. How it associates to RQ4

- **RQ4:** "Can interventions on the underlying computational mechanisms improve reasoning reliability, and do these improvements generalize?"
- **Which half:** primarily the first half, through a mechanism-targeted weight intervention (restricted graft) that is compared with matched random grafts. It touches the second half only through a second task and the contamination-controlled fresh items.
- **Mechanism intervened on:** write and read components for intermediate values (heads and MLP blocks) identified by RQ2 in the Olmo family; the intervention is the RLVR-minus-receiver weight delta restricted to those components.

**Dependencies:**
- **RQ1** ("What computational information and state do language models internally represent, and how are these representations organized?"): decodability of intermediate values per stage; use tests per stage (expected flat decodability per Dalton).
- **RQ2** ("How do language models transform, update, maintain, and use computational information during multi-step reasoning?"): circuits in the Olmo family that pass MIB-style validation. E8 cannot start until these exist (dossier §15.1).
- **RQ3** ("How do computational errors arise, persist, and propagate, and under what conditions are they detected, corrected, bypassed, or recovered from?"): propagation by stage (optional stratification of where RLVR's gain comes from).
- **Other RQ4 experiments:** RQ4-E0 (D-GEN, F-EXEC, compatibility gate); RQ4-E4 (shares the random-component machinery and the identified-vs-random logic; E8 is the no-training analogue); RQ4-E6 (if run on Olmo 3 7B Think, verification heads could be checked across stages); RQ4-E10 (a graft that reaches L2 could enter the transfer matrix).

**Conflicts with the 29 Nov decision register (flagged, not resolved):**
- **DR-15 defers stage checkpoints (Paper C).** E8 directly conflicts. Proposed positioning: keep the design; Part A (overlap analysis, no generation needed beyond localization) is cheap and could run as a diagnostic if the PI lifts the deferral; Part B (grafting) is only meaningful if Olmo is adopted (DR-05) and Paper C is reopened.
- **DR-05 (model choice, PI decides):** E8 requires Olmo 3 stage checkpoints. If Olmo is not adopted as primary or second family, E8 cannot run.
- **Dalton 2611.13552 overlap:** Dalton uses Olmo-3-7B-Instruct SFT/DPO/RLVR checkpoints on multi-digit addition with carry (ABSTRACT [CW]). E8's distinct contribution must be the circuit-overlap permutation test and restricted grafting, neither of which is in Dalton's abstract. A full read of Dalton is a precondition for any novelty claim.
- **DR-13:** pass@1 at fixed tokens vs compute-matched SC/best-of-N on the receiving checkpoint, Nguyen-style probe-guided prefix resampling, mediation, OOD and rescue/break accounting. Included in §7 and §9.
- **DR-12:** E8 is not a natural Paper B arm; it belongs to the deferred Paper C line.

## 4. Evidence base

**What the literature shows (labels carried from the dossier):**
- Olmo-3-7B-Instruct SFT/DPO/RLVR: carry decodable at similar accuracy in SFT and RLVR; manipulating carry does not reliably control outputs; RLVR CoTs yield higher accuracy across receiving checkpoints; carry statements gain importance after RLVR; DPO matches sensitivity without accuracy gains; no numbers in abstract (Dalton 2026, 2611.13552, ABSTRACT [CW]).
- 68.5% to 96.0% of parameters unchanged after RL across 7 algorithms and 10 models; subnetwork-only fine-tuning matches or beats full; seed overlap about 60% vs 36.7% random; updates nearly full-rank (99.2% to 99.8%); SFT dense (6% to 15% sparsity) except in-distribution rejection-sampling SFT (Mukherjee et al. 2025, 2505.11711, FULL [ET]; code released).
- RLVR weight trajectories are "extremely low-rank"; a rank-1 delta captures most gains and extrapolation matches full RLVR (RELEX, Wei et al. 2026, 2605.21468, ABSTRACT [ET]; code released). Tension with Mukherjee's near-full matrix rank is flagged, not resolved (INFERENCE [ET]).
- Fine-tuning reuses the same entity-tracking circuit; CMAP localizes the improvement (Prakash et al. 2024, 2402.14811, ABSTRACT [ET]).
- Reasoning fine-tuning repurposes a base-model backtracking direction (Ward et al. 2025, FULL [ET, ST]); emergent heads appear during post-training with mixed-sign ablation effects (Park et al. 2025, FULL first ~40% [ET]).
- RL preserves more of the base circuit than SFT (Rojas Nunez et al. 2026, 2605.28860, ABSTRACT [CW]).
- Random rewards give +21.4 vs +29.1 on MATH-500 for Qwen2.5-Math-7B; often fails on Llama3 and OLMo2 (Shao et al. 2025, ABSTRACT [ET]). Part of the spurious-RLVR gain on contaminated items runs through a mid-layer memorization anchor; "perplexity paradox" (answer perplexity falls, prompt perplexity rises) seen in Qwen2.5-Math-7B but not in LLaMA or OLMo controls (Yan et al. 2026, 2601.11061, FULL [ET]).
- With rollout budget matched, SFT generalizes like RL (Hou et al. 2026, FULL partial [MC]); SFT needed to stabilise format (Chu et al. 2025, ABSTRACT [ET]).
- Base models reach higher pass@k than RLVR models at large k (Yue et al. 2025, ABSTRACT [ET]).

**Closest competing work:** Dalton 2026 (same family, stages, task); Park et al. 2025; Mukherjee et al. 2025.

**Residual gap (INFERENCE):** overlap of RL deltas with independently identified intermediate-value circuits against matched random components, and circuit-restricted grafting with random-graft controls (dossier §12).

**Novelty risk:** Medium-High (dossier §12). Dalton is very close; "Zulaika et al." (RL adds a high-rank gate) could not be verified and must not be cited.

## 5. Design overview

**Part A (overlap analysis, no generation beyond localization):**
- **Estimand:** share of per-stage delta mass on identified components, compared with the distribution of the same statistic over size- and layer-matched random component sets.
- **Unit:** component (attention head slice or MLP block or neuron group, per the RQ2 granularity); the permutation unit is the random component set.

**Part B (grafting):**
- **Estimand:** recovered share of the donor-receiver accuracy gap, identified graft minus random graft, on fresh confirmation items.
- **Unit of randomization:** item (generator seed); every item is run on every grafted model.
- **Unit of analysis:** item, clustered by template; random-graft draws are a second clustering level.
- **Factors:** graft mask (none, identified, random same-size several draws, layer-matched random several draws, complement of identified, full); stage pair (DPO to RLVR into DPO; SFT to RLVR into SFT; PI decides primary); task (carry, D-GEN, F-EXEC); graft scale (1.0 primary; 0.5 secondary).

| Comparison | Arms | Rules out |
|---|---|---|
| A: overlap | Identified delta mass vs random-set distribution (permutation) | Chance concentration (H8-alt-a) |
| B primary | Identified graft vs size-matched random graft | Any equally sized delta does as well (H8-alt-d) |
| B layer | Identified vs layer-matched random graft | Layer, not component, matters |
| B complement | Full delta vs full minus identified part | Identified part not needed |
| B ceiling | Full graft vs RLVR checkpoint | Graft arithmetic itself breaks behaviour |
| B low-rank | Rank-1 projection of delta (RELEX-style) restricted vs unrestricted | Low-rank-everywhere account |
| Compute | Receiving checkpoint with token-matched SC/BoN vs identified graft | Gain reproducible by sampling |
| Contamination | Fresh vs possibly-seen items; perplexity paradox check | Memorization route (H8-alt-b) |

## 6. Benchmarks and ground truth

**Suites (all Proposed):**
- **Carry arithmetic:** multi-digit addition with carry as known intermediate (to connect with Dalton); generated fresh, digit counts varied; executor ground truth per carry position.
- **D-GEN:** procedural assignment chains with executor ground truth and a second implementation checking a sample; write-to-read distance and depth dials.
- **F-EXEC:** traced Python execution (CRUXEval, LiveCodeBench execution split date-split, REval); ground truth by sys.settrace plus a second tracer; input re-sampling.
- **External anchors:** GSM-Symbolic and MATH-Perturb P-Hard (UNVERIFIED / ABSTRACT details [BG]); used only for behavioural context.
- **Side-effect panel:** IFEval, MMLU-Pro or tinyBenchmarks subsets (UNVERIFIED details [BG]).

**Ground truth:** programmatic only; no LLM labels or judges.

**Splits:**
- **Localization split:** used by RQ2 to identify components in the receiving checkpoint. Never used for graft evaluation.
- **Discovery split:** pilot graft runs, choice of granularity and graft scale.
- **Confirmation split:** fresh generator seeds; primary test, once.
- **Held-out templates and OOD:** longer chains and more digits than discovery; F-EXEC later date window.

**Leakage prevention:** localization, discovery and confirmation seeds disjoint and logged; masks frozen before confirmation is generated.

**Contamination control (after Yan et al.):**
- All primary items are freshly generated, so they cannot be in training data.
- For any external benchmark (GSM-Symbolic, MATH-Perturb), compute the perplexity paradox check across stages: answer perplexity vs prompt perplexity, receiver vs donor vs grafted models; a falling answer perplexity with rising prompt perplexity flags possible memorization.
- Olmo's open post-training data allows an n-gram overlap check of external items against the released SFT/DPO/RLVR data (dataset identities to be confirmed; UNVERIFIED).

**Item counts (ranges, to be fixed by pilot):** 300 to 1,000 confirmation items per task per grafted model; the donor-receiver gap size determines the n needed (§13).

## 7. Controls and baselines

| Control or baseline | Alternative explanation it rules out |
|---|---|
| Size-matched random grafts (several draws, for example 5 to 10, Proposed) | Any delta subset of that size recovers the gain |
| Layer-matched random grafts (several draws) | Layer location alone carries the gain |
| Complement graft (full minus identified) | The identified part is not needed given the rest |
| Full graft (receiver + full delta) | Weight arithmetic or stage mismatch breaks the model |
| Receiver and donor checkpoints themselves | Reference points for recovered share |
| Rank-1 delta projection (RELEX-style), restricted and unrestricted | Low-rank-everywhere account (H8-alt-a) |
| Localization in the receiver vs in the donor (circularity control) | Donor-localized circuits overlap the donor's delta by construction |
| Token-matched SC and best-of-N on the receiver; Nguyen-style probe-guided prefix resampling (DR-13) | Gain reproducible by selection or compute |
| Equal-cost prompting on the receiver (B-common) | Gain is format or instruction-following |
| Perplexity paradox and n-gram overlap checks | Memorization route |
| Format compliance (unparseable rate) per model | Graft breaks format and depresses accuracy for non-reasoning reasons |

## 8. Interventions and implementation

**Step 0: checkpoints.** Identify and hash the Olmo 3 7B stage checkpoints (base, SFT, DPO, RLVR) for the chosen line (Think or Instruct). Availability and exact identifiers of the Think-line intermediate stages are UNVERIFIED in the notes. Confirm identical architecture, tokenizer and parameter naming across stages.

**Step 1: localization (independent of the delta).**
- Run the RQ2 localization pipeline (path patching or EAP-IG on clean vs counterfactual D-GEN and carry prompts) in the receiving checkpoint.
- Primary: circuits localized in the receiver (avoids circularity). Secondary: circuits localized in the donor, reported separately.
- Granularity (PI decision): attention heads (Q, K, V, O slices) and MLP blocks; optional neuron groups.
- Freeze the identified set before any delta statistic is computed.

**Step 2: delta and overlap statistic (Part A).**
- Delta: Δ = θ_donor − θ_receiver, per parameter tensor, in float32.
- Per-component delta mass: Frobenius norm of Δ on the component's slice, normalised by the receiver's slice norm (relative change); report unnormalised too.
- Overlap statistic S: share of total delta mass on the identified set; secondary: fraction of exactly unchanged parameters per component (Mukherjee-style, bf16 equality), and Jaccard overlap between the identified set and the top-q% components by delta mass.
- Permutation test: draw random component sets matched in size and component type (and, in a second test, per-layer counts), compute S each time (for example 10,000 draws, Proposed). p-value = share of draws with S at least as large as observed. Pre-declared criterion from the dossier: identified S above the random 95th percentile.
- Stage profile: repeat for base to SFT, SFT to DPO, DPO to RLVR.

**Step 3: grafting (Part B).**
- θ_graft = θ_receiver + λ (M ⊙ Δ), where M is a binary mask over parameters of selected components and λ in {1.0, 0.5}.
- Masks: identified; complement; random same-size; layer-matched random; full; none.
- LayerNorm and embedding parameters: excluded from component masks by default; included only in the full graft (PI decision, affects interpretation).
- Grafted weights are constructed on the fly at load time; not stored.

**Step 4: cross-model activation patching (CMAP, after Prakash et al.).** Run donor and receiver on the same inputs; patch donor activations into the receiver at identified sites during the forward pass; measure the change in answer logit difference and accuracy. Same for random sites of matched size.

**On-manifold checks:** KL of grafted model vs receiver and vs donor on neutral text; perplexity of outputs under the receiver; unparseable-answer rate. A graft that sits far outside both models' output distributions is flagged.

## 9. Measurements

- **Pass@1 at fixed token budget** (primary behaviour metric; budgets set from the receiver's median and 90th percentile output length). Thinking-line models produce long traces; budget choice matters.
- **Recovered share:** R = (acc_graft − acc_receiver) / (acc_donor − acc_receiver). Computed only when the donor-receiver gap on discovery exceeds a PI-set minimum (otherwise unstable). Bootstrap CI over items.
- **Rescue and break** per item relative to the receiver.
- **Overlap statistic S** and permutation p-value; per-stage profiles; unchanged-parameter fractions.
- **CMAP effect** at identified vs random sites.
- **Internal signatures (M-common):** intermediate-value probe accuracy per stage and per grafted model, with selectivity and copy controls (expected flat per Dalton); use test per stage (does patching the value representation change the answer?).
- **Pass@k at large k** for receiver, donor and identified graft (re-weighting check, after Yue et al.).
- **Contamination metrics:** answer and prompt perplexity per model on external items; n-gram overlap rates.
- **Side effects:** KL to receiver on neutral text; IFEval, MMLU-Pro or tinyBenchmarks on grafted models; format compliance.

## 10. Analysis plan

- **Primary outcome and contrast (PI to confirm):**
  - Part A: overlap statistic S for the DPO-to-RLVR delta (or SFT-to-RLVR) on receiver-localized circuits vs the size-matched random distribution (one-sided permutation test).
  - Part B: recovered share R, identified graft vs size-matched random graft (averaged over draws), on carry plus D-GEN confirmation items; paired, item-clustered bootstrap (10,000 resamples).
- **Secondary:** layer-matched random; complement graft; full graft; CMAP; rank-1 variants; stage profile; F-EXEC as second task; donor-localized circuits.
- **Statistical model:** mixed-effects logistic regression of correctness on graft arm with random intercepts for item, template and random-draw ID.
- **Multiple comparisons:** Holm across graft arms and tasks; stage-profile tests reported descriptively unless pre-registered.
- **Nulls:** TOST for identified vs random graft at a PI-set margin (dossier falsification: "within the equivalence margin of the random graft").
- **Robustness:** normalised vs unnormalised delta mass; head vs neuron granularity; λ = 0.5; excluding LayerNorm; second localization method.
- **Figures:** (1) permutation histogram with observed S; (2) per-layer delta mass with identified components marked; (3) recovered share per graft arm with CIs; (4) CMAP effect by site; (5) perplexity paradox plot per stage.

## 11. What we have to build (PROPOSAL)

| Item | Path (PROPOSAL) | Notes |
|---|---|---|
| Checkpoint registry and hasher | rc/rq4/e8/checkpoints.yaml, rc/rq4/e8/verify_checkpoints.py | IDs, revisions, SHA256, architecture and tokenizer equality checks |
| Delta computation | rc/rq4/e8/delta.py | Streams tensors pairwise to keep memory low; per-component norms |
| Component index | rc/common/components/index.py | Maps heads, MLP blocks, neurons to parameter slices (shared with RQ4-E4) |
| Overlap and permutation test | rc/rq4/e8/overlap_perm.py | Size- and layer-matched sampling; unchanged-fraction; Jaccard |
| Graft builder | rc/rq4/e8/graft.py | Masked delta application at load time; λ; mask from component index |
| Random mask sampler | reuse rc/common/components/random_sets.py | Seeded draws (shared with E4, E6) |
| CMAP runner | rc/rq4/e8/cmap.py | nnsight two-model patching at identified sites |
| Carry generator | rc/bench/carry/ (or D-GEN module) | Per-position carry ground truth; digit-count dial |
| Contamination checks | rc/rq4/e8/contamination.py | Perplexity paradox; n-gram overlap against released Olmo data |
| Rank-1 projection | rc/rq4/e8/lowrank.py | SVD per tensor; restricted and unrestricted |
| Analysis | rc/rq4/e8/analysis.ipynb; reuse rc/common/stats/ | Bootstrap, TOST, Holm, mixed models |

**Reused from shared infrastructure:** RQ4-E0 / PROG-E0 compatibility gate; D-GEN and F-EXEC; RQ2 localization pipeline; common generation harness and stats.

## 12. Tools and models

- **Plain PyTorch on Hugging Face checkpoints:** delta computation, grafting (pure tensor arithmetic), ground-truth hooks.
- **nnsight:** localization (path patching) and CMAP.
- **vLLM:** hook-free evaluation of grafted models (grafts are ordinary weights, so fast serving should work if the grafted state dict loads); verify parity with HF.
- **Mukherjee et al. and RELEX code** (released per notes) as references for sparsity and rank analyses; not dependencies.
- **Stats:** permutation test, item-clustered bootstrap, mixed-effects models, TOST, Holm.

**Model notes:**
- **Olmo 3 7B (Think or Instruct line):** the only programme candidate with SFT/DPO/RLVR checkpoints. Dalton used the Instruct line; using Instruct maximises comparability with Dalton but also overlap; using Think aligns with the programme's second-family choice. Checkpoint availability for each stage must be confirmed.
- **Chat templates and system prompts** may differ by stage; use the same template for receiver, donor and grafts (the receiver's), and test sensitivity.
- **Digit tokenization differs between Qwen and Olmo:** carry positions must be mapped on Olmo's tokenizer; results do not transfer token-for-token to Qwen.
- **Qwen3-8B / Qwen3.5-9B:** no stage checkpoints in programme context; E8 does not apply.

## 13. Power, feasibility and compute

**Sensitivity (INFERENCE, back-of-envelope McNemar approximation from dossier §13.0; pilots replace these):**

| Discordant-pair rate | Detectable paired difference (80% power, alpha 0.05) | Approximate items |
|---|---|---|
| 20% | 10 points | about 160 |
| 20% | 5 points | about 630 |
| 10% | 5 points | about 310 |

- Recovered share is a ratio; its CI widens sharply when the donor-receiver gap is small. A pilot must measure that gap on carry and D-GEN before committing; if the gap is under about 5 points (PI to set), Part B is underpowered and only Part A should run.
- Part A needs no behavioural power; its precision is set by the number of permutation draws.

**Compute (estimates, not measurements):**
- Dossier §14.1: E8 at 8 to 16 A100-40GB GPU-hours, about ₹670 to ₹1,340. Drivers: several checkpoints, localization per stage, grafted-model evaluation.
- Overhead 30 to 100%; no second family is available for E8.
- Plausible all-in range (INFERENCE): about ₹900 to ₹2,700.
- **Budget context:** about ₹10,000 credits; all 11 RQ4 experiments together estimated at ₹8,000 to ₹19,300, so they do not all fit. E8 is in the dossier's bundle C (E0 + E1 + E6 + E8, about ₹2,100 to ₹4,400).
- **Storage (INFERENCE):** a 7B model in bf16 is roughly 14 to 15 GB; four stage checkpoints about 60 GB; deltas computed in streaming fashion; grafts built at load time. Instance disk must hold at least the checkpoints plus caches.

## 14. Falsification criteria and decision gates

**Preconditions:**
1. PI adopts Olmo 3 stage checkpoints (DR-05) and lifts or scopes the DR-15 deferral.
2. Checkpoints load with identical architecture; compatibility gate passes on each.
3. RQ2 circuits in the receiver pass MIB-style validation.
4. Full read of Dalton 2611.13552 confirms that overlap and grafting are not already reported.
5. Donor-receiver gap on fresh items exceeds the PI-set minimum (for Part B).

**Outcomes:**
- **Support H8:** observed S above the 95th percentile of size-matched random draws (and of layer-matched draws for the stronger claim).
- **Support H8b (L2):** identified graft recovered share exceeds size-matched random graft with CI excluding zero; full graft reproduces most of the donor gain (sanity).
- **Support L3:** L2 plus complement graft loses a PI-set share of the gain and CMAP at identified sites exceeds random sites.
- **Contradict:** S within the random distribution (H8 falsified); identified graft within the TOST margin of random graft (H8b falsified); gains on external items flagged by contamination checks (H8-alt-b supported for those items).
- **Inconclusive:** small donor-receiver gap, wide CIs, or full graft failing to reproduce the donor (arithmetic or stage-interaction problem, H8-alt-e); report without upgrading.

## 15. Reproducibility checklist

- [ ] Checkpoint IDs, revisions and SHA256 hashes for every stage.
- [ ] Component index definition and granularity.
- [ ] Localization outputs and frozen identified set, with the date frozen.
- [ ] Random-mask seeds for every draw.
- [ ] Delta computation precision and normalisation choices.
- [ ] Graft scripts, λ values, LayerNorm handling.
- [ ] Generator seeds and checksums for all splits.
- [ ] Chat template and decoding settings, identical across models.
- [ ] Contamination check scripts and data references.
- [ ] Pre-registration of primary statistics and margin; an independent re-run before any result is called confirmed.

## 16. Risks

| Risk | Likelihood (INFERENCE) | Mitigation |
|---|---|---|
| Dalton already reports overlap or grafting in the full text | Unknown | Full read first; reposition as replication or drop |
| RLVR delta is diffuse or low-rank everywhere | Medium | That is a publishable negative for H8; rank-1 arm characterises it |
| Small donor-receiver gap on chosen tasks | Medium | Pilot first; run Part A only if gap small |
| Circularity if circuits are localized in the donor | High if done | Primary localization in the receiver |
| Grafts break format | Medium | Format compliance metric; receiver's chat template; λ = 0.5 |
| Think-line stage checkpoints unavailable | Unknown | Fall back to Instruct line (Dalton's) with stated overlap |
| Memorization route on external items | Low on fresh items | Fresh generation; perplexity paradox; n-gram checks |
| Governance: DR-15 deferral | Certain | Keep as design; Part A as optional diagnostic |

## 17. Open decisions for the PI

1. **Activate E8 despite DR-15 (Paper C deferred)?** Options: keep design only; run Part A as a cheap diagnostic; run Parts A and B. Trade-off: low cost and a direct test of "what RLVR changed" vs focus and Dalton overlap.
2. **Olmo line:** Think vs Instruct. Trade-off: programme alignment vs direct comparability with Dalton (and higher overlap).
3. **Stage pair for grafting:** DPO to RLVR into DPO (single stage, cleaner) vs SFT to RLVR into SFT (larger gap, mixes two stages). Trade-off: interpretability vs effect size.
4. **Component granularity:** heads and MLP blocks vs neuron level. Trade-off: alignment with RQ2 and simpler masks vs finer localization (Arora et al. argue circuits are sparse in the neuron basis, ABSTRACT).
5. **Number of random draws and matching:** size-only vs size-and-layer matched as primary. Trade-off: stricter control vs fewer layers to draw from.
6. **Minimum donor-receiver gap** for running Part B, and the TOST margin. No literature thresholds.
7. **Include LayerNorm and embeddings in grafts?** Trade-off: completeness vs clean component interpretation.

## 18. References used

All labels carried from the RQ4 dossier and notes; links as given there.

- Dalton 2026, How Post-Training Influences Verbalized Algorithmic Computation in Language Models, arXiv 2611.13552, [arXiv](https://arxiv.org/abs/2611.13552). ABSTRACT [CW].
- Mukherjee, Yuan, Hakkani-Tür, Peng 2025, Reinforcement Learning Finetunes Small Subnetworks in Large Language Models, arXiv 2505.11711, [HTML](https://arxiv.org/html/2505.11711); code github.com/SagnikMukherjee/sparsity_in_rl. FULL [ET].
- Wei, Zhu, Chen, Huang, Huang, Meng 2026, RELEX, arXiv 2605.21468, [arXiv](https://arxiv.org/abs/2605.21468). ABSTRACT [ET].
- Prakash, Rott Shaham, Haklay, Belinkov, Bau 2024, Fine-Tuning Enhances Existing Mechanisms, [arXiv](https://arxiv.org/abs/2402.14811). ABSTRACT [ET]; SECONDARY [CW].
- Ward, Lin, Venhoff, Nanda 2025, Reasoning-Finetuning Repurposes Latent Representations in Base Models, [HTML](https://arxiv.org/html/2507.12638). FULL [ET, ST].
- Park, Jeong, Kang 2025, Thinking Sparks!, [HTML](https://arxiv.org/html/2509.25758v1). FULL (first ~40%) [ET].
- Rojas Nunez et al. 2026, RL vs SFT circuit preservation, arXiv 2605.28860, [alphaXiv](https://www.alphaxiv.org/abs/2605.28860). ABSTRACT [CW].
- Shao et al. 2025, Spurious Rewards, [arXiv](https://arxiv.org/abs/2506.10947). ABSTRACT [ET].
- Yan, Li, Chen, Li, Geng, Li, Wang, Lyu 2026, Spurious Rewards Paradox, [HTML](https://arxiv.org/html/2601.11061). FULL [ET].
- Yue et al. 2025, Does RL Really Incentivize Reasoning Capacity?, [arXiv](https://arxiv.org/abs/2504.13837). ABSTRACT [ET].
- Chu et al. 2025, SFT Memorizes, RL Generalizes, [arXiv](https://arxiv.org/abs/2501.17161). ABSTRACT [ET].
- Hou et al. 2026, Rethinking "RL Generalizes, SFT Memorizes", [PDF](https://arxiv.org/pdf/2611.14912). FULL partial [MC].
- Nur'aini, Purwarianti, Aji, Wijaya 2026, CT-SFT, [HTML](https://arxiv.org/html/2601.08146). FULL [ET].
- Hase, Bansal, Kim, Ghandeharioun 2023, Does Localization Inform Editing?, [arXiv](https://arxiv.org/abs/2301.04213). FULL [ET].
- Arora, Wu, Steinhardt, Schwettmann 2026, Language Model Circuits Are Sparse in the Neuron Basis, [arXiv](https://arxiv.org/abs/2601.22594). ABSTRACT [CW].
- Mueller, Geiger, Wiegreffe et al. 2025, MIB, [arXiv](https://arxiv.org/abs/2504.13151). ABSTRACT [MC, BG].
- "Zulaika et al." (RL adds a high-rank gate): UNVERIFIED, not found; do not cite.
- Nguyen, Pham & Nguyen, EMNLP 2026, probe-guided prefix resampling: cited from the brief (DR-13); not in the RQ4 dossier; label UNVERIFIED here.
- Programme-internal: RQ4 dossier (27 Nov 2026); 29 Nov Programme Synthesis and Decision Register (DR-05, DR-12, DR-13, DR-15, as summarised in the 1 Dec brief).
