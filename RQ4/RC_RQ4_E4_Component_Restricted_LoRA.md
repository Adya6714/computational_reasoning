# RC Programme, RQ4-E4: Component-restricted LoRA with mechanistic re-localization (Design document)

- **Date:** 1 December 2026
- **PI:** Adya Srivastava
- **Status:** Design for PI review. In the RQ4 registry by PI instruction (1 Dec 2026). Not approved to run; nothing frozen; no compute spent; no repository touched.
- **Skills:** Experimental Designer skill protocol followed (loaded by the coordinating session)
- **Sources:** RQ4 dossier (27 Nov 2026) sections 3.1, 3.5, 4.6, 4.10, 7.2, 9.2, 11 (D4), 12, 13.0, 13 (E4), 14, 15, 16; research notes `editing_and_training_interventions.md` and `methodology_causal_validity.md`; coordinator brief of 1 Dec 2026. The 29 Nov decision register was not readable in this session (no Projects tool); its content is carried only as summarised in the brief.
- **Naming:** RQ4-E4 is the dossier's E4 (direction D4). PROG-E* refers to the 29 Nov synthesis; RQ1-E* to the RQ1 design.

---

## 0. At a glance

- **Claim (if it succeeds):** training only the components that RQ2 identified as writing or reading intermediate values improves reasoning reliability out of distribution more than training size- and layer-matched random components, and the gain is mediated by those components after training (target L3 to L4).
- **Question:** is a component-restricted training gain caused by the localization, or by "small, low-capacity updates forget less" (and by layer choice)?
- **RQ4 link:** both halves. "Can interventions improve reliability" (restricted training) and "do improvements generalize" (held-out templates, OOD depth, GSM-Symbolic P1/P2, MATH-P-Hard, second family on the winning arm).
- **Benchmark:** D-GEN (primary, with dev, confirmation, held-out-template and OOD-depth splits); F-EXEC as second task; GSM-Symbolic P1/P2, MATH-Perturb P-Hard, a Reasoning Gym held-out task; side-effect panel IFEval, MMLU-Pro or tinyBenchmarks, KL to base. Many details UNVERIFIED.
- **Model class:** one 7B to 9B instruct model (DR-05 open: Qwen3-8B, Qwen3.5-9B or Llama-3.1-8B-Instruct); small Qwen (1.7B/4B) for pipeline pilots only; second family on the winning arm.
- **Training:** yes. Seven trained arms (identified, 3 layer-matched random draws, early-layer random, full LoRA, full FT or high-rank LoRA substitute) plus no-training, 3 seeds each.
- **Estimated cost (dossier §14, INFERENCE):** 8 to 14 A100-40GB hours plus 10 to 30 A100-80GB hours, about ₹2,070 to ₹5,380 before 30 to 100% overhead; the per-arm dev hyperparameter grid required here likely pushes it toward or past the top of that range.
- **Biggest risk:** it cannot start until RQ2 delivers circuits that pass an MIB-style validation; and Hase et al. predict that the best training site may not be the localized one, which is a result, not a failure, but must be anticipated.

---

## 1. The claim

### 1.1 If it succeeds, at each level of the 4-level standard (dossier §7.2, itself a HYPOTHESIS for PI discussion)

| Level | What RQ4-E4 would license | What it needs from this design |
|---|---|---|
| L1 behaviour change | LoRA on the identified components raises pass@1 at fixed tokens on D-GEN confirmation items vs no training | ≥3 seeds, paired item bootstrap, dev-only selection, side-effect panel |
| L2 mechanism-specific behaviour change | The gain depends on *these* components, not on any same-size, same-layer set | Identified beats all 3 layer-matched random draws (and early-layer random) on OOD accuracy, CI excluding zero, beyond a PI-set margin |
| L3 mechanistic improvement | The identified components got better at their computational role and mediate the gain | Re-localization on the trained model shows a sharpened causal effect of the identified set; ablating them in the trained model removes at least a PI-set fraction of the gain (direct and total effects, ≥2 ablation types); pre-registered internal signature (intermediate-value decodability with selectivity and copy controls) improves on held-out items |
| L4 generalized mechanistic improvement | L3 holds beyond the fitting distribution | L2 and L3 also hold on held-out templates, OOD depth, a second task and a second model family; pass@k at large k exceeds base (not only re-weighting) |

### 1.2 If it fails

- Identified ≈ layer-matched random (TOST equivalence on OOD accuracy): the programme can claim, at L1 to L2 strength, that for this reasoning circuit the training gain is a **layer or capacity effect**, extending the CT-SFT non-reasoning result (FULL) to a reasoning-state circuit. This is publishable as a control result because no reasoning paper ran this control (Zhang 2024, CCA 2025: FULL).
- Identified beats random but mediation is weak: localization helps choose *where to put capacity*, but the gain does not run through the identified mechanism (Hase-type dissociation).
- Identified wins only on side effects (KL, IFEval, MMLU-Pro): supports H4-alt-c; a forgetting claim, not a mechanism claim.

### 1.3 What it can never claim

- That the model learned a *new* computation (no capability claim without pass@k at large k above base and L3 evidence; see dossier §12 "new capability").
- That the RQ2 circuit is *the* mechanism in an absolute sense; only that it is the mechanism under the stated ablation types and localization method.
- Anything about RL, DPO or post-training stages (no RL arm; DR-15 defers stage-checkpoint work).
- Anything about frontier or reasoning-trained models beyond the families tested.

---

## 2. Scientific question and hypotheses

**Question.** Does training only mechanistically identified components improve reasoning because of the identified mechanism, or because small, layer-appropriate updates forget less? (D4, dossier §11)

**Primary hypothesis (H4, HYPOTHESIS, not frozen).** LoRA on RQ2-identified components gives a larger OOD gain than size- and layer-matched random components, and the identified components' causal effect sharpens after training.

| Hypothesis | Prediction: identified vs layer-matched random (OOD acc) | Prediction: identified vs early-layer random | Mediation of gain by identified set | Re-localization | KL / side effects |
|---|---|---|---|---|---|
| H4 mechanism | Identified > random, beyond margin | Identified > early | Large share removed when identified set is ablated in trained model | Identified set's indirect effect rises; top weight changes in full LoRA/FT overlap identified set above chance | Similar or lower than random |
| H4-alt-a capacity | Equivalent (TOST) | Identified ≈ early or > early | Small; ablating random-arm components removes a similar share in that arm | No specific sharpening | Similar |
| H4-alt-b layer | Equivalent | Identified > early (layer matters, components do not) | Gain mediated by the *layers*, not the specific components | Layer-band sweep peak coincides with identified layers but random same-layer sets match | Similar |
| H4-alt-c forgetting only | Equivalent on target accuracy | n/a | n/a | n/a | Identified lower KL and higher IFEval/MMLU-Pro than random and full LoRA |
| H4-alt-d re-weighting | Any arm's gain vanishes at large k | n/a | n/a | n/a | n/a; pass@k at large k ≤ base (after Yue et al., ABSTRACT) |
| H4-alt-e hyperparameter artefact | Identified wins only when its HP were tuned more | n/a | n/a | n/a | Disappears under equal per-arm tuning budget (the CCA issue, FULL) |

---

## 3. How it associates to RQ4

- **RQ4 wording:** "Can interventions on the underlying computational mechanisms improve reasoning reliability, and do these improvements generalize?"
- **Which half:** both. The restricted-training contrast addresses "can interventions improve"; the held-out-template, OOD-depth, cross-task and second-family evaluation addresses "do they generalize". Highest reachable level: L4 (dossier §13.1).
- **Mechanism intervened on:** the weights of heads and MLP units that RQ2 identifies as writing intermediate values into, or reading them out of, the residual stream during multi-step computation (D-GEN assignment chains; F-EXEC variable state).

### 3.1 Dependencies

| Depends on | What is needed | Status |
|---|---|---|
| RQ2 | Validated circuit for the D-GEN computation: component list (heads, MLP neurons or MLP layers), with faithfulness under ≥2 ablation types, attribution scores checked against real patching on a subsample, per-example distributions (MIB-style validation; dossier §13 E4 "[BG] Option C") | Not done. Hard precondition. |
| RQ1 | Probe targets and use tests for intermediate values, used as the internal signature (decodability with selectivity and copy controls) | Design exists (RQ1 design, 29 Nov); results not available here |
| RQ3 | Error types to target (which errors the restricted update should fix), for stratified rescue/break reporting | Not available |
| RQ4-E0 / PROG-E0 | D-GEN and F-EXEC generators, compatibility gate (parity, identity patch, replay fidelity >99%, hooks fire during generation), baseline sweep | Not built |
| RQ4-E7 | Reuses the RQ4-E4 LoRA arm as "fix 7" in the head-to-head vs compute-matched sampling | Downstream |
| RQ4-E10 | Transfer matrix reuses RQ4-E4 adapters | Downstream |
| RQ4-E8 | Related (overlap of post-training deltas with circuits) but deferred by DR-15 | Independent |

### 3.2 Conflicts with the 29 Nov decision register (flagged, not resolved)

- **DR-12:** the Paper B (RQ4) arm should be chosen by a pre-declared rule on the PROG-E2 outcome. RQ4-E4 is a candidate training arm; if PROG-E2 points to an inference-time or read-routing arm, RQ4-E4 would not be Paper B's arm. This design does not presume it is. PI decides whether RQ4-E4 waits for PROG-E2.
- **DR-13:** any RQ4 claim needs pass@1 at fixed tokens vs compute-matched self-consistency and best-of-N, plus Nguyen-style probe-guided prefix resampling (Nguyen, Pham & Nguyen, EMNLP 2026; label not available in this session), mediation, OOD and rescue/break accounting. All are included below (sections 7, 9).
- **DR-15:** defers stage checkpoints. If Olmo 3 is chosen as the second family, only its final instruct/think checkpoint is used here; no stage comparison.
- **DR-05:** primary model unresolved; design is model-agnostic with notes in section 12.
- **DR-16:** tooling followed (HF forward hooks as ground truth, nnsight for patching, PEFT LoRA, vLLM for hook-free generation).

---

## 4. Evidence base

| Source (label) | What it shows | Gap left for RQ4-E4 |
|---|---|---|
| Zhang et al. 2024, ICML, 2409.01659 (FULL; table approximate) | Precise SFT of top-32 path-patched arithmetic heads (about 3% of heads), LLaMA2-7B: GSM8K 14.6 / 24.6 / 27.4 (base / full SFT / precise SFT); MMLU 46.0 / 40.5 / 46.4. Top-8 to top-64 heads give GSM8K 25.4 to 27.4 | No random-head control; no post-tuning re-analysis; cannot separate "right components" from "low-capacity update" |
| CCA, Prakash, Ren, Moritz, Assogba 2512.16914 (FULL) | 50 steps on masked components (0.13% to 1.59%) gives +4.4 to +12.1 on GSM-Symbolic held-out instances | Unmasked often ≥ masked; LoRA beats CCA on 2 of 4 models; LoRA LR reportedly tuned on test, single run vs 3 seeds; no random mask; same templates only; no mechanism check |
| CT-SFT, Nur'aini et al. 2601.08146 (FULL; non-reasoning) | Best-controlled design: random non-circuit heads match or exceed the circuit on some target metrics; circuit update forgets far less (topic retention 69.29 vs 12.17 full FT) | Not a reasoning task |
| MCircKE, Zhao et al. 2604.05876 (FULL) | Circuit-restricted LoRA r=32: circuit 67.73 vs full-graph 39.30 vs MLP-only 26.00 vs random edges 15.13 (GPT-2 Large); bridge-entity logit-lens rank median 1072 to 34 | Knowledge insertion, not computation repair; no post-edit mediation; random-edge control does not address gradient-informed placement (dossier §9.2, INFERENCE) |
| Hase et al. 2301.04213 (FULL) | Layer explains R² 0.947 of ROME error-injection success; tracing 0.016; tracing adds at most 0.032 R² across variants | Requires an edit-site sweep in RQ4-E4 |
| Wang et al. 2502.11812 (ABSTRACT) | Fine-tuning keeps circuit nodes but changes edges; circuit-aware LoRA +2.46% over LoRA | Controls not read |
| Mukherjee et al. 2505.11711 (FULL) | RL leaves 68.5% to 96.0% of parameters unchanged; SFT dense (6% to 15% sparsity) | Weight-change overlap with known circuits untested (editing notes gap) |
| Yue et al. 2504.13837 (ABSTRACT) | Base models reach higher pass@k than RLVR models at large k | Motivates the pass@k re-weighting check |
| RL's Razor 2509.04259 (ABSTRACT); SST 2610.22293 (SECONDARY) | Forgetting tracks KL to base; subspace-restricted updates forget less | Explains side-effect benefit without localization |
| Shilov et al. 2611.23112 (ABSTRACT) | Only 3.3% of held-out prompts are neuron-sparse across 12 or more layers | Suggests narrow coverage of any restricted update |
| Miller et al. 2407.08734 (FULL); McGrath et al. 2307.15771, Rushing & Nanda 2402.15390 (ABSTRACT) | Faithfulness depends on ablation type; self-repair is widespread and prompt-variable | Mediation must report direct and total effects under ≥2 ablation types |

- **Residual gap (INFERENCE, dossier §12):** no study combines a reasoning-state circuit, a layer-matched random-component control under the same hyperparameter protocol, post-training re-localization and mediation, and OOD beyond the template family.
- **Novelty risk:** Medium (dossier §12). A reviewer will ask "how is this different from precise SFT?". The answer must be the control set plus re-localization plus OOD. The dossier notes that no dedicated "circuit-targeted LoRA for reasoning" literature search was run (§16 item 17); that pass should precede any novelty claim.

---

## 5. Design overview

- **Estimand (primary, PROPOSAL):** Δ_OOD = mean over seeds and items of [pass@1 at fixed tokens, identified arm] minus [pass@1, pooled layer-matched random arms], on the D-GEN OOD-depth plus held-out-template confirmation split.
- **Unit of randomization:** training seed (data order, LoRA init, dropout) within arm; random-component draw within the random arms.
- **Unit of analysis:** item (paired across arms because every arm sees the same evaluation items), nested in template; seeds as a second level.
- **Factors:** arm (8 levels including no training); seed (3); evaluation split (ID confirmation, held-out templates, OOD depth, second task, external suites); for mechanistic measures, ablation type (≥2).

| Arm | Trainable set | Trainable-parameter count | Purpose |
|---|---|---|---|
| A0 No training | none | 0 | Reference for rescue/break, pass@k, KL |
| A1 Identified | LoRA on RQ2 circuit components only | P (defines the budget) | Target |
| A2a, A2b, A2c Layer-matched random | Same per-layer count of heads/MLP units as A1, drawn uniformly at random excluding A1 components; 3 independent draws | P (exact match) | Rules out capacity and layer effects |
| A3 Early-layer random | Same count, drawn from the first third of layers (or the layers furthest from A1's histogram) | P | Separates layer from component (H4-alt-b) |
| A4 Full LoRA | LoRA on all attention and MLP projections at a standard rank | ≫ P | Unrestricted PEFT reference (CCA comparison done correctly) |
| A5 Full FT (or high-rank LoRA substitute) | All weights, or LoRA at high rank on all modules if full FT does not fit | ≫ P | Upper reference for gain and forgetting |
| Optional A6 Layer-band sweep | Same budget P placed in sliding bands of layers | P per band | Hase-style edit-site sweep (section 8.4) |
| Optional A7 Global-sparse random | P parameters spread across all layers at random | P | Separates "few parameters anywhere" from "few parameters in these layers" |

| Comparison | Arms | Answers |
|---|---|---|
| C1 (primary) | A1 vs pooled A2 | Localization beyond capacity and layer |
| C2 | A1 vs A3; A2 vs A3 | Layer vs component |
| C3 | A1 vs A4, A5 | Restricted vs unrestricted gain and forgetting |
| C4 | Each trained arm vs A0 at large-k pass@k | Re-weighting vs expanded capability |
| C5 | Best trained arm vs compute-matched SC/BoN and probe-guided prefix resampling on A0 | DR-13 requirement |
| C6 (mechanistic) | Re-localization and mediation in A1 vs A2 | L3 evidence |

---

## 6. Benchmarks and ground truth

- **Primary: D-GEN** (Proposed; derived from Kudo et al. 2412.01113, ABSTRACT, and Panda et al. 2605.00817, ABSTRACT). Assignment chains (v = d, v = d ± v, single-digit values, distractors) with dials for write-to-read distance, fan-out, redundancy, width and depth. Ground truth from the executor, with a second independent implementation checking a sample. No LLM produces labels.
- **Second task: F-EXEC** (Proposed; from CRUXEval, LiveCodeBench execution split, REval). Ground truth by `sys.settrace` plus a second tracer; input re-sampling for contamination; renaming controls. Used for cross-task transfer, not for training in the primary run.
- **External generalization (G-common):** GSM-Symbolic P1/P2 (UNVERIFIED in detail), MATH-Perturb P-Hard (279 items, ABSTRACT; underpowered for small effects), one Reasoning Gym held-out task (ABSTRACT).
- **Side-effect panel (SE-common):** IFEval, MMLU-Pro or tinyBenchmarks subsets (UNVERIFIED; tinyBenchmarks IRT anchors may be biased under intervention, HYPOTHESIS), KL to base on neutral text, perplexity of outputs under the base model, repetition and unparseable-answer rates.

### 6.1 Splits (all by template, generated fresh from seeds)

| Split | Purpose | Contents | Item count (range, pilot fixes) |
|---|---|---|---|
| Localization (RQ2 discovery) | Circuit discovery, owned by RQ2 | Templates T_loc | per RQ2 |
| Train | SFT data for all arms | Templates T_train (may overlap T_loc; PI decision 17.4), depth ≤ d_train | 2k to 20k examples |
| Dev | Hyperparameter and checkpoint selection for every arm | Templates T_train, fresh instances, depth ≤ d_train | 300 to 600 |
| Confirmation ID | Primary ID test, touched once | T_train fresh instances | 600 to 1,200 |
| Held-out templates | Generalization, touched once | T_heldout (disjoint grammar productions) | 600 to 1,200 |
| OOD depth | Generalization, touched once | Depth d_train + 2 to d_train + 6, other dials fixed | 600 to 1,200 |
| Re-localization set | Mechanistic measures on trained models | Fresh instances from T_train and T_heldout, never used for training or selection | 200 to 500 per split |

- **Leakage prevention:** template IDs, generator seeds and split hashes logged; a check script fails the run if any evaluation string (normalized) appears in training data; the evaluation splits are regenerated with new seeds for the final run (R-common).
- **Contamination control:** D-GEN and F-EXEC are generated, so contamination concerns external suites only; report GSM-Symbolic and MATH-P-Hard results as secondary for that reason.

---

## 7. Controls and baselines

| Control | Alternative explanation it rules out |
|---|---|
| A2 layer-matched random, 3 draws | Capacity (any P parameters in these layers work); one lucky random draw |
| A3 early-layer random | Layer vs component (H4-alt-b) |
| A4 full LoRA and A5 full FT, same data, same steps, same HP protocol | "Restricted training is better" being an artefact of under-tuned baselines (the CCA LoRA-on-test issue, FULL) |
| A0 no training | Base-rate drift, evaluation artefacts |
| Equal per-arm tuning budget on dev | H4-alt-e hyperparameter artefact |
| Pass@k at large k vs A0 | Re-weighting of existing solutions (Yue et al., ABSTRACT) |
| Compute-matched SC and best-of-N with programmatic verifier on A0; probe-guided prefix resampling (DR-13) | The gain is purchasable with sampling compute; training cost amortised over a stated number of queries |
| Equal-cost prompting (B-common: restate, "check each intermediate value", written-state scaffold) | Gain obtainable without weights |
| Mediation under ≥2 ablation types (mean, resample; zero as third) with direct and total effects | Self-repair and ablation-type artefacts (Miller, FULL; McGrath, Rushing & Nanda, ABSTRACT) |
| Mediation applied to the random arms' own components | Any trained component set "mediating" its own gain trivially |
| Probe selectivity control and copy control on the internal signature | Signature reading copied inputs (Shalev Merin, ABSTRACT) |
| Format and answer-extraction audit (unparseable rate, answer-position balance) | Gains from formatting (Zhang et al. GSM8K concern, dossier §9.2) |
| Layer-band sweep (optional A6) | Hase-type dissociation: best site elsewhere |
| Second family on winning arm | Model-specific artefact |

---

## 8. Interventions and implementation

### 8.1 Component definition and matching (PROPOSAL)

- **Heads (GQA models):** a query head h in layer l is trained through a head-sliced LoRA on the q_proj output rows belonging to h and on the o_proj input columns belonging to h. K and V projections are shared by a KV group; a group's k_proj and v_proj rows are trainable if any of its query heads is selected, and the random draws are constrained to the same number of KV groups per layer so parameter counts match exactly.
- **MLP units:** if RQ2 identifies neurons, train LoRA restricted to those neurons' rows of gate_proj and up_proj and columns of down_proj (implemented as a mask on the LoRA B or A factor). If RQ2 identifies whole MLP layers, the random arms draw whole MLP layers matched in count and layer band.
- **Matching rule:** for every restricted arm, the per-layer count of heads, KV groups and MLP units equals A1's; rank r is identical; therefore trainable-parameter count is identical (verified by a unit test that counts `requires_grad` parameters after masking).
- **Random draws:** seeded, logged, released; drawn excluding A1 components and excluding components with RQ2 attribution in the top decile (so random sets are not accidentally near-circuit). PI may prefer pure uniform draws (open decision 17.3).

### 8.2 Training recipe (all values PROPOSAL; to be selected on dev)

- **Data:** executor-generated D-GEN targets. Format: question, then the answer, either answer-only or with a short program-generated written trace (PI decision 17.4). Loss on target tokens only. No LLM-generated targets.
- **Mode:** non-thinking mode for training and primary evaluation (keeps tokens short and comparable); thinking mode as a secondary evaluation condition if DR-level decision requires it.
- **Optimiser:** AdamW, cosine schedule with warmup (3% to 5% of steps), weight decay 0 for LoRA, bf16 compute, gradient checkpointing.
- **Steps:** fixed number of optimiser steps and examples identical across arms (same data order per seed). Candidate budgets: 500 to 3,000 steps at effective batch 32 to 64; fixed after the small-model pilot.
- **LoRA rank:** restricted arms r ∈ {8, 16, 32} chosen once on dev for A1 and then held fixed for A2/A3 (to keep P identical); A4 full LoRA r = 16 on all linear projections (standard reference, PI may raise).
- **Learning-rate grid per arm:** 4 values on a log grid (for LoRA arms roughly 5e-5 to 5e-4; for full FT roughly 5e-6 to 5e-5). Restricted arms may need higher LR (Zhang et al. rescale gradients by H/h, FULL); the grid must include that range for every restricted arm equally.
- **Selection protocol (identical for every arm):** one pilot seed per grid point; select LR (and checkpoint among 3 evenly spaced saves) by dev pass@1 at fixed tokens; then train 3 fresh seeds at the selected config. Same number of grid points for every arm. Dev is never used for reporting; test splits are touched once.
- **Full FT feasibility on one 80GB GPU (INFERENCE, standard memory arithmetic; measure in pilot):** an 8B model in bf16 needs about 16 GB for weights; full FT with AdamW in mixed precision (bf16 weights and grads plus fp32 master weights and two fp32 moments) needs roughly 16 bytes per parameter, about 128 GB before activations, so it does not fit. Options in order of fidelity: (a) 8-bit or paged AdamW plus gradient checkpointing (may approach the limit; must be measured); (b) Adafactor or a factored optimiser; (c) substitute high-rank LoRA (for example r = 256 on all projections) and state the substitution, which weakens C3 (dossier §14.1); (d) run A5 at small scale only (Qwen3-1.7B full FT fits comfortably by the same arithmetic). Recommendation: (c) at 8B plus (d) as a sanity check that high-rank LoRA tracks full FT at small scale.
- **LoRA at 8B:** fits on A100-80GB with gradient checkpointing (weights about 16 GB, adapters small); restricted arms may also fit on A100-40GB, to be confirmed in pilot.

### 8.3 Re-localization and mediation after training

- **Re-localization:** run RQ2's exact localization method (same metric, corruption distribution, positions, ablation type) on each trained model, on the re-localization set. Report for the A1 component set and for each A2 set: indirect effect before vs after training (ΔIE), rank of A1 components among all components after training, and Jaccard overlap between pre- and post-training top-K circuits.
- **Mediation:** in each trained model M_arm and in A0, ablate the arm's own trained components (and separately the A1 set) with mean and resample ablation; compute the share of the gain removed (section 9). Report direct effect (downstream frozen to clean values, final LayerNorm scale frozen as a diagnostic) and total effect.
- **Weight-change overlap:** for A4 and A5 (unrestricted), compute per-component update norms (head-sliced Frobenius norm of ΔW for q/o slices; per-neuron row norms for MLP), rank components, and test whether A1 components are over-represented in the top-K by a hypergeometric test against a layer-stratified null.
- **On-manifold check:** not a steering intervention, but report residual-norm distributions and Mahalanobis distance (PCA space) of trained-model activations at A1 sites vs base on neutral text, to catch degenerate solutions.

### 8.4 Edit-site sweep (after Hase et al., FULL)

- Optional arm A6: place the same budget P (same component types) in each of 4 to 6 contiguous layer bands, 1 seed each at the A1-selected HP, then 3 seeds for the best band. If the best band beats A1, the localization did not identify the best training site; report this as a Hase-type finding.
- All site choices are made on dev only.

---

## 9. Measurements

- **Pass@1 at fixed tokens:** greedy decoding (temperature 0) with a fixed max-new-token budget B per split; accuracy by exact match after deterministic parsing; unparseable counts as wrong and is reported separately.
- **Rescue / break (vs A0, per seed):** rescue = #items wrong in A0 and right in arm; break = #items right in A0 and wrong in arm; report both and net = rescue minus break, and the per-item distribution across seeds.
- **Pass@k at large k:** n samples per item (for example n = 64 to 256 at temperature 0.7 to 1.0, fixed per pilot), unbiased estimator pass@k = 1 minus C(n minus c, k) / C(n, k), where c is the number of correct samples; report curves for k = 1 to n for A0 and each arm.
- **Compute-matched baselines:** SC (majority vote) and best-of-N with the D-GEN executor as verifier on A0 at a token budget equal to the arm's tokens per query plus amortised training cost expressed in token-equivalents (amortisation horizon set by PI, open decision 17.6).
- **ΔIE (re-localization):** IE_c = metric(clean) minus metric(patched at component c with corrupted activation), averaged over items; ΔIE = IE_c(trained) minus IE_c(base), summed over a component set.
- **Mediation share:** MS = 1 minus [acc(M_arm with set S ablated) minus acc(A0 with S ablated)] / [acc(M_arm) minus acc(A0)], per ablation type, with bootstrap CI. MS near 1 means the gain runs through S. Threshold set by PI (no literature threshold exists, dossier §13 E4).
- **Internal signature:** probe accuracy for intermediate values at RQ1-designated sites on held-out items, with control-task selectivity and copy control; Shalev Merin-style use test (interchange on the value site) before vs after training.
- **Weight-overlap statistic:** fraction of A1 components in top-K update norms, and hypergeometric p vs layer-stratified null.
- **KL to base:** mean token-level KL(P_arm || P_base) on a fixed neutral-text corpus (for example 500 to 1,000 passages, fixed seed).
- **Side effects:** IFEval, MMLU-Pro (or tinyBenchmarks subsets) accuracy deltas vs A0; output perplexity under A0; repetition rate.

---

## 10. Analysis plan

- **Primary outcome:** pass@1 at fixed tokens on the pooled OOD-depth plus held-out-template split.
- **Primary contrast (C1):** A1 minus pooled A2 (three draws, three seeds each).
- **Model:** mixed-effects logistic regression: correct ~ arm + (1 | template/item) + (1 | arm:seed), with draw nested in arm for A2; confirmatory CI by hierarchical bootstrap (resample templates, items within templates, seeds within arm; 10,000 resamples).
- **Decision on C1:** superiority if the 95% CI excludes 0 and exceeds margin δ; equivalence by TOST within ±δ; δ set by PI before test splits are touched (dossier example ±3 points, not decided).
- **Secondary:** C2, C3, C4, C5, ID confirmation accuracy, rescue/break, mediation share, ΔIE, internal signature, KL and side-effect deltas.
- **Multiple comparisons:** Holm across the secondary arm contrasts; Holm or FDR across sweeps (layer bands, ablation types). The primary contrast is not corrected.
- **Robustness:** per-draw results for A2 (to see draw variance); per-template effects; results with zero ablation as a third type; results with thinking mode if run; results excluding unparseable items; second family for the winning arm.
- **Figures:** (1) OOD accuracy by arm with seed points and draw identities; (2) rescue vs break scatter per arm; (3) mediation share by arm and ablation type; (4) ΔIE heatmap by layer and component before and after training; (5) pass@k curves vs A0; (6) KL vs OOD gain frontier; (7) layer-band sweep if run.

---

## 11. What we have to build (PROPOSAL; suggested paths in the reasoning-computation repo)

| Item | Path | Notes |
|---|---|---|
| Component spec loader | `rc/rq4/e4/components.py` | Reads RQ2 circuit export (component IDs, scores, ablation types); validates against model config |
| Matched random sampler | `rc/rq4/e4/sample_random.py` | Layer-matched, KV-group-matched, exclusion list, seeded; early-layer variant; band variant |
| Head-sliced / neuron-masked LoRA | `rc/rq4/e4/masked_lora.py` | PEFT LoRA plus gradient masks on A/B factors; parameter-count unit test |
| Training script | `rc/rq4/e4/train.py` | Single entry point for all arms; config per arm; deterministic data order per seed |
| HP grid runner | `rc/rq4/e4/hp_grid.py` | Equal grid size per arm; dev-only selection; writes selected config |
| Configs | `rc/rq4/e4/configs/{arm}.yaml` | One per arm, plus model-specific overrides |
| Evaluation | `rc/rq4/e4/eval_behaviour.py` | Pass@1 fixed tokens, pass@k, rescue/break; vLLM for hook-free generation, adapters merged or LoRA-served |
| Re-localization and mediation | `rc/rq4/e4/relocalize.py`, `rc/rq4/e4/mediation.py` | Wrap RQ2 localization code; nnsight patching; mean/resample/zero ablation; direct vs total |
| Weight-delta analysis | `rc/rq4/e4/weight_overlap.py` | Per-component norms, hypergeometric test |
| Side-effect panel runner | shared, `rc/common/side_effects/` | IFEval, MMLU-Pro or tinyBenchmarks, KL corpus |
| Stats and figures | `rc/rq4/e4/analysis/` | Mixed models, hierarchical bootstrap, TOST, Holm |
| Leakage check | `rc/rq4/e4/check_leakage.py` | Split hash check before every eval |

- **Reused:** D-GEN and F-EXEC generators and executors (RQ4-E0 / PROG-E0); compatibility gate; RQ2 localization code; RQ1 probe and use-test code; S-common statistics module; compute-matched SC/BoN harness (shared with RQ4-E7).

---

## 12. Tools and models

- **PEFT LoRA** (DR-16): training; custom masking on LoRA factors for head and neuron restriction.
- **Plain PyTorch forward hooks on HF models:** ground-truth activation path; used to validate nnsight results.
- **nnsight:** patching, path patching and ablations for re-localization and mediation.
- **vLLM:** hook-free generation for pass@1, pass@k and SC/BoN (fast); LoRA serving or merged adapters. Mechanistic runs use hooked HF replay.
- **pyvene:** only if RQ1 signature requires DAS; otherwise not used.
- **Model-specific notes:**
  - Qwen3-8B: plain GQA transformer, thinking toggle; lowest tooling risk (dossier §14.3). KV groups make head-level matching necessary (section 8.1).
  - Qwen3.5-9B (hybrid Gated DeltaNet): attention-only components exist in only 8 of 32 layers (brief); a "head" circuit can only cover those layers, and DeltaNet layers need a different component definition (state projections). Layer-matched random draws must respect layer type. Higher tooling risk.
  - Llama-3.1-8B-Instruct: standard GQA; no thinking toggle.
  - Olmo 3 7B Think (second family candidate): only final checkpoint used (DR-15); digit tokenization differs from Qwen (brief), so D-GEN answer parsing and value-site positions must be re-derived.
  - Small Qwen (1.7B/4B): pipeline pilots and the A5 full-FT sanity check only; not a substitute for the main model.

---

## 13. Power, feasibility and compute

### 13.1 Sensitivity (INFERENCE, back-of-envelope McNemar from dossier §13.0; pilots replace these)

| Discordant-pair rate | Detectable paired difference (80% power, α 0.05) | Items needed (approx.) |
|---|---|---|
| 20% | 5 points | about 630 |
| 20% | 10 points | about 160 |
| 10% | 5 points | about 310 |

- These ignore seed variance and template clustering; the hierarchical design needs more. Pilot must estimate discordance between A1 and A2 and seed-to-seed variance before n is fixed.
- MATH-P-Hard (279) is underpowered for small effects; treat as secondary.

### 13.2 Compute (dossier §14, estimates, not measurements)

| Component | GPU | Hours (est.) | ₹ (est.) |
|---|---|---|---|
| Localization re-runs and evaluation | A100-40GB | 8 to 14 | about 670 to 1,180 |
| Training (about 7 arms x 3 seeds) | A100-80GB | 10 to 30 | about 1,400 to 4,200 |
| Total (dossier) | | | **₹2,070 to ₹5,380** |

- **Not in the dossier estimate (INFERENCE):** the per-arm dev HP grid (4 LR points x 7 arms of pilot runs) adds roughly 30% to 60% of the training cost; pass@k at large k multiplies sampling cost; the optional layer-band sweep adds 4 to 6 runs; second family adds 50% to 100% of the inference cost. Debugging overhead 30% to 100%.
- **Budget context:** about ₹10,000 total credits; all 11 RQ4 experiments together are estimated at ₹8,000 to ₹19,300 (dossier §14), so they do not all fit. RQ4-E4 alone can take a third to over half of the budget; bundle B (E0 + E1 + E4 + E7 inference arms, about ₹3,800 to ₹9,500) fits only at the low end.
- **Storage (INFERENCE; measure):** restricted adapters are small (MB scale); full-LoRA r = 16 adapters on an 8B model are tens to about a hundred MB each; high-rank LoRA r = 256 adapters are on the order of 1 to 2 GB each; a full-FT 8B checkpoint is about 16 GB in bf16. For 21 runs plus grid pilots: keep only final selected adapters plus 3 intermediate checkpoints per run for A1 and A2; keep full-FT checkpoints only for the selected seed runs (about 50 GB if A5 is run at 8B, otherwise small). Activation caches for re-localization: tens of GB, deleted after summary statistics are written. Store adapters and masks in the project artifact store with hashes.

---

## 14. Falsification criteria and decision gates

### 14.1 Preconditions (all must pass before any RQ4-E4 training compute)

1. Compatibility gate on the chosen model (parity, identity patch, replay fidelity >99%, hooks fire during generation).
2. RQ2 circuit passes MIB-style validation: faithfulness under ≥2 ablation types, attribution vs real patching agreement on a subsample, per-example distribution reported, localization done on a split disjoint from RQ4-E4 evaluation.
3. Base-model accuracy on D-GEN dev neither at floor nor ceiling (pilot defines a usable band, for example 30% to 80%, PI decision).
4. Small-model pipeline pilot runs end to end (training, masking unit tests, re-localization, mediation).
5. PI has set δ (equivalence margin), the mediation-share threshold, and primary metric; pre-registration written before test splits are generated.

### 14.2 Outcomes

| Outcome | Criterion (PI sets numbers) | Interpretation |
|---|---|---|
| Support H4 (L2) | A1 minus pooled A2 on OOD > δ with CI excluding 0; A1 > A3 | Localization matters beyond capacity and layer |
| Support H4 (L3) | L2 plus mediation share in A1 ≥ threshold under ≥2 ablation types, ΔIE of A1 set > ΔIE of A2 sets, internal signature improves on held-out items | Mechanistic improvement |
| Support H4 (L4) | L3 holds on held-out templates, OOD depth, F-EXEC, second family; pass@k at large k above A0 | Generalized mechanistic improvement |
| Contradict H4 | TOST equivalence A1 vs A2 within ±δ on OOD; or mediation share below threshold | Capacity or layer effect, or non-mediated gain |
| Inconclusive | CI spans both δ and 0; or A2 draws disagree with each other by more than δ | Underpowered or draw-sensitive; report, do not claim |
| Re-weighting flag | All arms' pass@k at large k ≤ A0 | Gains are selection of existing solutions |
| Hase flag | Best layer band beats A1 | Localization does not pick the best training site |

- **Stop rule (PROPOSAL):** if the small-model pilot shows no arm beats A0 on dev by more than the noise floor, do not run 8B training; report to PI.

---

## 15. Reproducibility checklist

- [ ] Pre-registration (primary metric, contrast, δ, mediation threshold, n) written before test generation
- [ ] Generator versions, template IDs, split seeds and hashes logged
- [ ] RQ2 circuit export version pinned
- [ ] Random-draw seeds and component lists released for A2a to A2c, A3, A6, A7
- [ ] Masks, adapters, selected configs and full HP grid results released
- [ ] Training seeds, data order, library versions (torch, transformers, peft, nnsight, vLLM) and GPU type logged
- [ ] Decoding settings (temperature, max tokens, stop strings, chat template, thinking flag) logged
- [ ] Parameter-count unit test output saved per arm
- [ ] Forward-pass and token counts logged for compute accounting
- [ ] Evaluation splits regenerated with fresh seeds for the final run
- [ ] Independent re-run (fresh seed, second session) before any result is called confirmed

---

## 16. Risks

| Risk | Likelihood (INFERENCE) | Mitigation |
|---|---|---|
| RQ2 circuit not ready or fails validation | High in the near term | RQ4-E4 waits; do not substitute an unvalidated circuit |
| Circuit too small (P tiny) for any training gain | Medium | Pilot on small model; allow PI to choose top-K by attribution with a fixed budget |
| Restricted arms need very different LR, biasing comparison | Medium | Equal-size per-arm grid; report grid curves |
| Full FT does not fit at 8B | High | High-rank LoRA substitute plus small-model full-FT check; state the substitution |
| Random draws accidentally include circuit-adjacent components | Medium | Exclusion of top-decile attribution components; report attribution mass of each draw |
| Self-repair masks mediation | Medium | Direct and total effects; ≥2 ablation types; LayerNorm-scale freeze diagnostic |
| D-GEN gains do not transfer to natural-language suites | Medium-High | Report as a scoped result; do not overclaim |
| Budget exhaustion | High | Run after cheaper RQ4 experiments; small-model gate; PI-set compute reserve |
| Novelty overlap with an unread circuit-targeted LoRA paper | Medium | Literature Scout pass before any novelty claim |

---

## 17. Open decisions for the PI

1. **Whether RQ4-E4 waits for PROG-E2 (DR-12).** Options: wait; run the small-model pilot only; proceed independently. Trade-off: governance consistency vs calendar time.
2. **Primary model (DR-05).** Qwen3-8B (lowest risk); Qwen3.5-9B (attention heads in 8 of 32 layers only, which constrains head circuits); Llama-3.1-8B-Instruct. Trade-off: tooling vs architectural interest.
3. **Random-draw policy.** Uniform within layer vs excluding top-decile attribution components. Trade-off: purity of the null vs risk of near-circuit draws.
4. **Training targets and split overlap.** Answer-only vs program-generated written trace; whether T_train may overlap RQ2's T_loc. Trade-off: realism and signal vs leakage between localization and training.
5. **Full FT handling.** High-rank LoRA substitute at 8B; 8-bit optimiser attempt; small-model full FT only. Trade-off: fidelity of C3 vs cost and engineering risk.
6. **Compute amortisation horizon** for comparing a trained arm with SC/BoN at matched tokens (for example 1k, 10k, 100k queries). Trade-off: changes who "wins" C5.
7. **Equivalence margin δ and mediation-share threshold.** Set a priori vs from pilot. No literature-validated values exist.
8. **Optional arms A6 (layer-band sweep) and A7 (global-sparse random).** Include vs skip. Trade-off: Hase-style rigour vs about 20% to 40% more training runs.
9. **Second family and when.** Choose now and budget it; defer until L2 passes. Trade-off: L4 requires it.
10. **Thinking mode.** Train and evaluate in non-thinking mode only, or add a thinking-mode evaluation. Trade-off: realism vs token cost.

---

## 18. References used

- Zhang, Wan, Zhang, Cheung, Tian, Shen, Ye. Interpreting and Improving LLMs in Arithmetic Calculation. ICML 2024. [arXiv 2409.01659](https://arxiv.org/abs/2409.01659). FULL (table approximate)
- Prakash, Ren, Moritz, Assogba. Constructive Circuit Amplification. [arXiv 2512.16914](https://arxiv.org/html/2512.16914v1); ICLR 2026 listing. FULL
- Nur'aini, Purwarianti, Aji, Wijaya. Mechanisms are Transferable (CT-SFT). [arXiv 2601.08146](https://arxiv.org/html/2601.08146); venue UNVERIFIED. FULL
- Zhao, He, Zheng, Chen. MCircKE. [arXiv 2604.05876](https://arxiv.org/html/2604.05876). FULL
- Hase, Bansal, Kim, Ghandeharioun. Does Localization Inform Editing? [arXiv 2301.04213](https://arxiv.org/abs/2301.04213). FULL (editing notes); ABSTRACT (methodology notes)
- Wang, Hu, Du, Cheng, Wang, Zou. Towards Understanding Fine-Tuning Mechanisms of LLMs via Circuit Analysis. [arXiv 2502.11812](https://arxiv.org/abs/2502.11812). ABSTRACT
- Yin, Ye, Durrett. LoFiT. [arXiv 2406.01563](https://arxiv.org/abs/2406.01563v2). ABSTRACT
- Mukherjee, Yuan, Hakkani-Tür, Peng. RL Finetunes Small Subnetworks. [arXiv 2505.11711](https://arxiv.org/html/2505.11711). FULL
- Yue et al. Does RL Really Incentivize Reasoning Capacity Beyond the Base Model? [arXiv 2504.13837](https://arxiv.org/abs/2504.13837). ABSTRACT
- Shenfeld, Pari, Agrawal. RL's Razor. [arXiv 2509.04259](https://arxiv.org/abs/2509.04259). ABSTRACT
- Chavan et al. Subspace Tuning (SST). [arXiv 2610.22293](https://arxiv.org/abs/2610.22293). SECONDARY
- Shilov, Fel, Haklay, Bushnaq, Lewis. Large-scale Neuron Community Discovery. [arXiv 2611.23112](https://arxiv.org/abs/2611.23112). ABSTRACT
- Miller, Chughtai, Saunders. Transformer Circuit Faithfulness Metrics Are Not Robust. [arXiv 2407.08734](https://arxiv.org/html/2407.08734v1). FULL
- McGrath et al. The Hydra Effect. [arXiv 2307.15771](https://arxiv.org/abs/2307.15771v1). ABSTRACT
- Rushing & Nanda. Explorations of Self-Repair. [arXiv 2402.15390](https://arxiv.org/abs/2402.15390v2). ABSTRACT
- Mueller et al. MIB: A Mechanistic Interpretability Benchmark. [arXiv 2504.13151](https://arxiv.org/abs/2504.13151v1). ABSTRACT
- Shalev Merin. Copied, Mixed or Computed? [arXiv 2610.28498](https://arxiv.org/abs/2610.28498). ABSTRACT
- Kudo et al. LLMs Faithfully and Iteratively Compute Answers During CoT. [arXiv 2412.01113](https://arxiv.org/abs/2412.01113). ABSTRACT
- Panda, Kadasi, Upperwal, Singh. When LLMs Stop Following Steps. [arXiv 2605.00817](https://arxiv.org/abs/2605.00817). ABSTRACT
- Mirzadeh et al. GSM-Symbolic / GSM-NoOp. arXiv 2410.05229. UNVERIFIED
- Huang et al. MATH-Perturb. [arXiv 2502.06453](https://arxiv.org/abs/2502.06453). ABSTRACT
- Stojanovski et al. Reasoning Gym. [arXiv 2505.24760](https://arxiv.org/abs/2505.24760). ABSTRACT
- IFEval (arXiv 2311.07911), MMLU-Pro (arXiv 2406.01574), tinyBenchmarks (arXiv 2402.14992). UNVERIFIED
- Nguyen, Pham & Nguyen, probe-guided prefix resampling, EMNLP 2026. Cited via the 29 Nov decision register (DR-13) as summarised in the coordinator brief; label and link not available in this session
- RC RQ4 dossier, 27 Nov 2026 (local); research notes `editing_and_training_interventions.md`, `methodology_causal_validity.md` (local)
