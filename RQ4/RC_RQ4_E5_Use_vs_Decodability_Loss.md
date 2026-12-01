# RC Programme, RQ4-E5: Use-targeted vs decodability-targeted auxiliary loss (Design document)

- **Date:** 1 December 2026
- **PI:** Adya Srivastava
- **Status:** Design for PI review. In the RQ4 registry by PI instruction (1 Dec 2026). Not approved to run; nothing frozen; no compute spent; no repository touched.
- **Skills:** Experimental Designer skill protocol followed (loaded by the coordinating session)
- **Sources:** RQ4 dossier (27 Nov 2026) sections 3.5, 4.10, 7.2, 9.2, 11 (D5), 12, 13.0, 13 (E5), 14, 15, 16; research notes `editing_and_training_interventions.md` (Q4, Q5) and `methodology_causal_validity.md`; coordinator brief of 1 Dec 2026. The 29 Nov decision register was not readable in this session (no Projects tool); its content is carried only as summarised in the brief.
- **Naming:** RQ4-E5 is the dossier's E5 (direction D5). PROG-E* refers to the 29 Nov synthesis; RQ1-E* to the RQ1 design.

---

## 0. At a glance

- **Claim (if it succeeds):** an auxiliary loss that trains the model to *use* an intermediate value (its output follows the program-implied answer when that value's representation is swapped in from a counterfactual run) improves OOD length generalization and injected-error handling more than an auxiliary loss that only makes the value *linearly decodable*, at matched data (target L3 to L4).
- **Question:** is "decodable" the right training target for intermediate computation, or must the objective target causal use?
- **RQ4 link:** both halves; it intervenes on the read of an intermediate value by later computation, and tests generalization on OOD length, a held-out operation and a second task.
- **Benchmark:** D-GEN assignment chains (primary; single-digit values make the value a 10-way class); CLRS-Text-style or F-EXEC traces as second task; D-GEN injected-error variants; side-effect panel.
- **Model class:** small model first (Qwen3-1.7B or 4B), then one 7B to 9B model (DR-05 open) only if the small-model result passes a gate.
- **Training:** yes. Three core arms (plain SFT; SFT + decodability loss; SFT + counterfactual-use loss), two recommended control arms, 3 seeds each.
- **Estimated cost (dossier §14, INFERENCE):** small model 6 to 15 GPU-hours, about ₹500 to ₹2,100; 8B 15 to 35 A100-80GB hours, about ₹2,100 to ₹4,900; plus overhead.
- **Biggest risk:** novelty and circularity. Shih, Winnicki & Darve 2606.29522 (running-state supervision) and Bai et al. 2510.00184 are close; the auxiliary-loss and interchange-training literature has not been searched; and a use-trained model will trivially pass a use test at the trained site, so use must be evaluated at held-out sites and conditions.

---

## 1. The claim

### 1.1 If it succeeds (4-level standard, dossier §7.2, itself a HYPOTHESIS)

| Level | What RQ4-E5 would license | What it needs |
|---|---|---|
| L1 | The use-loss arm raises pass@1 at fixed tokens on D-GEN vs plain SFT | ≥3 seeds, paired bootstrap, dev-only selection |
| L2 | The gain depends on the use objective at the *value site*, not on extra supervision, extra forward passes or patching anywhere | Use arm beats decodability arm and the wrong-site interchange control at matched examples and labels |
| L3 | The model's later computation now reads the value from the targeted representation, and that read mediates the gain | Use test improves at held-out variables and positions (not only the trained ones); ablating or patching the value site in the trained model removes the gain; decodability alone (probe arm) does not produce the same signature |
| L4 | L3 holds OOD | OOD length, held-out operation, second task, second model size or family |

### 1.2 If it fails

- Use ≈ decodability (TOST): supports H5-alt-a (more intermediate supervision of any kind helps) or H5-alt-b (decodability is enough), extending Bai et al. (ABSTRACT, toy scale) to a pretrained LM.
- Use arm increases propagation of injected errors: supports H5-alt-c (over-sensitivity); a safety-relevant negative result about training models to trust their own intermediate states.
- Neither auxiliary loss beats plain SFT OOD: the "objective on internals" route does not transfer from toy scale at this budget.

### 1.3 What it can never claim

- That pretrained models in general lack use of intermediate values (it trains a model; it does not diagnose base models; that is RQ1).
- That the use loss teaches a new algorithm, unless pass@k at large k exceeds the base model and OOD length gains hold.
- Anything about natural-language reasoning at large, beyond the external suites actually tested.

---

## 2. Scientific question and hypotheses

**Question (D5).** Does an objective that rewards the model for using an intermediate value improve reliability and generalization more than an objective that only makes the value decodable?

**H5 (HYPOTHESIS, not frozen).** A counterfactual-use loss improves OOD length and injected-error recovery more than a decodability loss at matched data.

| Hypothesis | OOD length acc | Probe acc at value site | Use test at held-out sites | Injected-error propagation | Wrong-site control |
|---|---|---|---|---|---|
| H5 use matters | Use > Dec ≈ SFT | Use ≈ Dec > SFT | Use > Dec ≈ SFT | Use ≤ SFT | Use > wrong-site |
| H5-alt-a more labels | Use ≈ Dec > SFT | Both up | Both up or neither | No difference | Wrong-site ≈ Use |
| H5-alt-b decodability enough | Dec ≥ Use > SFT | Both up | Dec arm also up | No difference | n/a |
| H5-alt-c over-sensitivity | Use ≥ SFT on clean items | n/a | Use up | **Use > SFT** (follows wrong states) | n/a |
| H5-alt-d shortcut (patch-follower) | Use up on ID only, not OOD | n/a | Up at trained site only, not held-out sites | Up | n/a |
| H5-alt-e extra compute | Use ≈ FLOP-matched SFT | n/a | n/a | n/a | Wrong-site ≈ Use |

---

## 3. How it associates to RQ4

- **RQ4 wording:** "Can interventions on the underlying computational mechanisms improve reasoning reliability, and do these improvements generalize?"
- **Which half:** both. The objective is the intervention ("can interventions improve"); OOD length, held-out operation and second task test "do they generalize". Highest reachable level: L4 (dossier §13.1).
- **Mechanism intervened on:** the *read* of an intermediate value by later computation (the "use" step that Shalev Merin-style tests measure, ABSTRACT), contrasted with the *presence* of the value (decodability). This is the training-time counterpart of the "decodable but not a lever" pattern (dossier §9.1, D1).

### 3.1 Dependencies

| Depends on | What is needed | Status |
|---|---|---|
| RQ1 | Use vs decodability distinction operationalized; value sites (layer, position) for D-GEN variables on the discovery split; copy and selectivity controls | Design exists (RQ1 design, 29 Nov); results not available here |
| RQ2 | Read sites for intermediate values (where later positions read the variable) | Not available |
| RQ3 | Propagation behaviour of injected errors in the base model, to detect over-sensitivity | Not available |
| RQ4-E0 / PROG-E0 | D-GEN with injection hooks and counterfactual-pair generation; compatibility gate | Not built |
| RQ4-E1 | Lever-dissection results inform whether the value site is a plausible lever at all | Downstream / parallel |
| RQ4-E7 | Would include a winning E5 arm in the compute-matched head-to-head | Downstream |

### 3.2 Conflicts with the 29 Nov decision register (flagged, not resolved)

- **DR-12 (direct):** the Paper B (RQ4) training arm is to be chosen by a pre-declared rule on the outcome of PROG-E2 (natural-error anatomy / consistency-gating). RQ4-E5 is a candidate Paper B training arm. Running it at 8B before PROG-E2 reports would pre-empt that rule. This design positions the small-model run as method development and infrastructure, and the 8B run as conditional on DR-12. PI decides.
- **DR-13:** any RQ4 claim needs pass@1 at fixed tokens vs compute-matched SC / best-of-N and Nguyen-style probe-guided prefix resampling (Nguyen, Pham & Nguyen, EMNLP 2026; label not available here), mediation, OOD and rescue/break. Included (sections 7, 9).
- **DR-14:** rejects "probe prediction of recoverability" as a contribution. The decodability arm here is a *control*, not a contribution, and no recoverability probe is proposed. No conflict if framed this way.
- **DR-05, DR-16:** model unresolved; tooling followed.

---

## 4. Evidence base

| Source (label) | What it shows | Gap for RQ4-E5 |
|---|---|---|
| Shih, Winnicki & Darve 2606.29522 (preprint; read in full via extraction in the 29 Nov Programme Synthesis and Decision Register, so FULL there; this document's author worked only from the one-line summary, so re-read before any claim) | Running-state supervision makes the *written* state causally used; R = 0.80 to 0.94 on group walks; random controls about 0.02 | **Closest prior.** Must be read in full before any claim. Apparent differences (INFERENCE from the one-line summary only): written text state vs latent residual state; group walks vs assignment chains; no head-to-head of decodability vs use objectives is mentioned |
| Bai et al. 2510.00184 (ABSTRACT) | Reverse-engineering an ICoT multiplication model; an auxiliary loss predicting the running sum via a linear regression probe supplies the inductive bias to learn multi-digit multiplication | Numbers, model size and OOD not retrieved; this is exactly the decodability-style objective; competing explanation (a) "any intermediate supervision would help" untested (dossier §9.2) |
| Deng, Choi, Shieber 2405.14838 (ABSTRACT) | Stepwise CoT internalization: GPT-2 Small up to 99% on 9x9 multiplication; Mistral-7B over 50% on GSM8K without steps | No mechanistic verification in abstract |
| Lin et al. 2503.07604 (ABSTRACT) | Implicit reasoning from unfixed-pattern data is shortcut-based and fails to generalize | Warns that ID gains from internal objectives may be shortcuts |
| Wang et al. 2405.15071 (ABSTRACT) | Grokked transformers: composition fails OOD, comparison succeeds | OOD failure of internalized composition |
| RLTT, Williams & Tureci 2602.10520 (ABSTRACT) | Rewarding latent trajectories beats GRPO on looped LMs | Architecture-specific; no mechanistic check |
| Dalton 2611.13552 (ABSTRACT) | Carry decodable at similar accuracy in SFT and RLVR checkpoints that differ in accuracy; manipulating it does not reliably control output | Undercuts decodability-only objectives (INFERENCE in dossier) |
| Shalev Merin 2610.28498 (ABSTRACT) | Probes can read copied inputs; clamp test detects an unwritten bridge but not a readable-but-unused one | Defines the use test and copy control |
| Tanyel & Ayvaz 2611.05033 (FULL, partial); Sutter et al. 2507.08802 (ABSTRACT) | Learned interventions inflate effects relative to whole-state patching; non-linear alignment maps are vacuous | Use evaluation must reference whole-state patching (e/G*) and avoid expressive learned maps |
| Hou et al. 2611.14912 (FULL, partial) | SFT matches RL at matched rollout budget (43.7 vs 43.8), single seed | Matching data and compute is essential |

- **Residual gap (INFERENCE, dossier §12):** a head-to-head of use-targeted vs decodability-targeted auxiliary losses with OOD evaluation.
- **Novelty risk:** Low-Medium in the dossier, but explicitly provisional: the implicit-CoT, auxiliary-loss and interchange-intervention-training lines were not searched in any note (dossier §12 and §16 item 17). The objective proposed here is structurally an interchange-intervention training objective; that line (named in dossier §16, no paper read) may already contain this comparison. **A Literature Scout plus Novelty Auditor pass on these lines, and a full read of Shih et al. and Bai et al., must precede any novelty claim or freeze.**

---

## 5. Design overview

- **Estimand (primary, PROPOSAL):** Δ = pass@1 at fixed tokens (use arm) minus pass@1 (decodability arm) on the D-GEN OOD-length split, averaged over seeds and items.
- **Unit of randomization:** training seed within arm (data order, init of probe and LoRA, counterfactual sampling).
- **Unit of analysis:** evaluation item (paired across arms), nested in template; seeds second level.

| Arm | Objective | Examples seen | Intermediate labels used | Extra forward passes per step |
|---|---|---|---|---|
| S0 No training | none | 0 | none | 0 |
| S1 Plain SFT | L_SFT on x and on x' (counterfactual inputs as ordinary examples) | x and x' | none | 0 |
| S2 SFT + decodability | L_SFT + λ_dec L_dec on x and x' | x and x' | v(x), v(x') | 0 (probe head is cheap) |
| S3 SFT + counterfactual use | L_SFT + λ_use L_use | x and x' | v(x), v(x') (to build pairs), y*(x, v') | about 1 (counterfactual run for donor) |
| S4 Control: wrong-site use (recommended) | L_SFT + λ_use L_use with the patch at a matched non-value site | x and x' | same as S3 | same as S3 |
| S5 Control: FLOP-matched SFT (optional) | L_SFT with more steps to match S3 FLOPs | more | none | 0 |

| Comparison | Arms | Answers |
|---|---|---|
| C1 (primary) | S3 vs S2 | Use vs decodability at matched data and labels |
| C2 | S3 vs S4 | Value-site specificity of the use objective (rules out "interchange regularization anywhere") |
| C3 | S2 vs S1; S3 vs S1 | Does any auxiliary loss help |
| C4 | S3 vs S5 | Extra compute |
| C5 | Injected-error propagation S3 vs S1 | H5-alt-c |
| C6 | Best arm vs compute-matched SC/BoN and probe-guided prefix resampling on S0 | DR-13 |

---

## 6. Benchmarks and ground truth

- **Primary: D-GEN** (Proposed; from Kudo et al. 2412.01113, ABSTRACT, and Panda et al. 2605.00817, ABSTRACT). Chains of v = d and v = d ± v over single-digit values (taken mod 10 or constrained to stay in 0 to 9; PI decision 17.5), distractors, dials for depth, write-to-read distance, fan-out and redundancy. The executor gives every intermediate value, the final answer and, for any counterfactual assignment, the program-implied answer. A second independent executor checks a sample. No LLM labels.
- **Counterfactual pairs:** for item x with target variable u at step t and value v, generate x' identical except that the assignment defining u yields v' ≠ v (change one literal d or one operand). y*(x, v') is the executor's answer for x with u forced to v' and everything downstream recomputed. This is a program intervention, so y* is exact.
- **Injected-error variants:** D-GEN injection hooks write a wrong value for u into the visible text (or force it in a written trace), with the executor computing both the propagated answer and the correct answer, so each output is classified as correct, propagated-error or other.
- **Second task:** CLRS-Text-style algorithm traces (SECONDARY) or F-EXEC traced Python (Proposed; `sys.settrace` plus a second tracer) with variable state as the intermediate value. PI picks one (17.6).
- **Held-out operation:** an operation absent from training (for example v = v − v with two variables, or v = 2·v mod 10; PROPOSAL), with the same value vocabulary.
- **Side-effect panel:** IFEval, MMLU-Pro or tinyBenchmarks subsets (UNVERIFIED), KL to base on neutral text, output perplexity, repetition, unparseable rate.

### 6.1 Splits

| Split | Contents | Item count (range, pilot fixes) |
|---|---|---|
| Value-site discovery (RQ1) | Used to pick layer and position of the value representation; never used for evaluation | per RQ1 |
| Train | Templates T_train, depth 2 to d_train, training operations | 5k to 50k pairs (small model); fewer at 8B |
| Dev | T_train fresh instances, depth ≤ d_train | 300 to 600 |
| Confirmation ID | T_train fresh, touched once | 600 to 1,200 |
| OOD length | depth d_train + 2 to d_train + 8 | 600 to 1,200 |
| Held-out operation | new operation, depth ≤ d_train | 400 to 800 |
| Injected-error | ID and OOD depths, error at varied steps | 400 to 800 |
| Second task | per task | 400 to 800 |
| Held-out-site use set | variables, positions and depths not used as training sites | 200 to 500 |

- **Leakage:** split hashes, template IDs and generator seeds logged; a check fails if any evaluation instance appears in training; final evaluation sets regenerated with fresh seeds.

---

## 7. Controls and baselines

| Control | Alternative explanation it rules out |
|---|---|
| S2 decodability arm with the same labels and examples as S3 | "Any intermediate supervision helps" (H5-alt-a); decodability sufficient (H5-alt-b) |
| S1 sees x' as ordinary examples | S3 benefiting merely from more or more diverse inputs |
| S4 wrong-site interchange | Interchange training acts as a generic regularizer or augmentation, independent of where the value lives |
| S5 FLOP-matched SFT (optional) | S3's extra forward pass is just more compute |
| Use evaluated at held-out sites, variables and depths | Circularity: the trained site passes the use test by construction (H5-alt-d) |
| Injected-error propagation measurement | Over-sensitivity (H5-alt-c) |
| Whole-state reference e/G* for any learned subspace used in evaluation | Objective-inflated learned effects (Tanyel & Ayvaz, FULL partial) |
| Probe selectivity (control task) and copy control | Probe reading copied input digits rather than a computed value (Shalev Merin, ABSTRACT) |
| Random-init model control for any learned probe or map in evaluation | Vacuous alignment (Sutter et al., ABSTRACT) |
| LoRA vs full FT on the small model, same HP protocol | Result being a PEFT artefact |
| Compute-matched SC / BoN with executor verifier; probe-guided prefix resampling (DR-13); equal-cost prompting | Gain purchasable without training |
| Pass@k at large k vs base | Re-weighting (Yue et al., ABSTRACT) |

---

## 8. Interventions and implementation

### 8.1 Notation

- Model f_θ; input x with target answer y; target variable u with value v ∈ {0, ..., 9}.
- Value site s = (l, p): residual stream after layer l at token position p, chosen by RQ1 on the discovery split only (for example, the position of the token that completes u's assignment, or the first later position that reads u; PI decision 17.3). h_s(x) ∈ R^d is the activation there.
- Executor E gives v(x), y(x) and y*(x, v') (answer with u forced to v').

### 8.2 Losses (PROPOSAL; exact forms to be confirmed in pilot)

- **Plain SFT:** L_SFT(x) = − Σ_t log p_θ(y_t | x, y_<t), over answer (and optional written-trace) tokens.
- **Decodability loss:** a linear probe g_φ(h) = softmax(W h + b), W ∈ R^{10×d}, trained jointly with θ:
  - L_dec(x) = − log g_φ(h_s(x))[v(x)].
  - Gradient flows into θ (the point is to make v decodable at s) and into φ. A numeric variant (MSE on a scalar readout, closer to Bai et al.'s linear regression probe) is an option; categorical is the default because values are single digits.
- **Counterfactual-use loss (interchange objective):**
  1. Sample a counterfactual x' with v(x') = v' ≠ v(x), differing from x only in the assignment that defines u (section 6).
  2. Donor pass: compute h_s(x') with no gradient (stop-gradient; option: allow gradient, decision 17.4).
  3. Patched pass on x: run f_θ on x with h_s(x) replaced by h_s(x') (whole-state replacement at site s; subspace replacement is an option only if RQ1 identifies a validated subspace).
  4. Target: the program-implied answer y* = y*(x, v'), which differs from y(x) whenever u influences the answer (pairs where it does not are excluded or kept as "no-change" items at a fixed ratio).
  5. L_use(x, x') = − Σ_t log p_θ(y*_t | x with h_s ← h_s(x'), y*_<t).
  - Interpretation: the model is rewarded when its downstream computation reads u from site s and recomputes the answer accordingly. The objective is supervised by an exact program, not by another model.
- **Wrong-site control (S4):** identical, but s is replaced by a matched site s̃ (same layer, a position that RQ1 shows does not encode u, for example a distractor variable's position or a filler token), and the target is still y*(x, v'). If the model learns to follow this, it is learning a shortcut unrelated to where u lives; a large S4 gain would undercut C1.
- **Total objectives:** S2: L_SFT + λ_dec L_dec; S3: L_SFT + λ_use L_use (L_SFT on both x and x'); S4: as S3 at s̃. λ selected on dev per arm (grid of 3 to 4 values, same grid size per arm).

### 8.3 Training recipe (PROPOSAL; values chosen on dev)

- **Stage 1, small model (recommended first; dossier §13 E5):** Qwen3-1.7B or 4B (debugging models in the brief). Full FT is feasible on one A100-80GB at 1.7B (INFERENCE: about 16 bytes per parameter for AdamW mixed precision, roughly 27 GB plus activations, with the extra patched pass); at 4B it is borderline and should be measured. Run both full FT and LoRA at 1.7B for a PEFT-artefact check.
- **Stage 2, 8B (conditional on gate and DR-12):** LoRA only (full FT does not fit on 80GB with standard AdamW; INFERENCE, see RQ4-E4 section 8.2). LoRA on all attention and MLP projections at a rank chosen on dev; the decodability probe and the use objective act on the residual stream, so the LoRA placement must include layers ≤ l.
- **Optimiser and schedule:** AdamW, cosine with 3% to 5% warmup, bf16, gradient checkpointing. LR grid of 4 values per arm (full FT roughly 1e-5 to 1e-4 at 1.7B; LoRA roughly 5e-5 to 5e-4). Same number of grid points, same step budget and same examples per arm.
- **Selection:** one pilot seed per grid cell; select by dev pass@1 at fixed tokens (not by probe accuracy or use accuracy, to avoid favouring the arm whose auxiliary metric is the selection metric); then 3 fresh seeds at the selected config.
- **Matching:** identical example set (x and x' pairs) and order per seed across S1 to S4; S3 and S4 cost about 1.5x to 2x the FLOPs of S1 per step because of the donor pass; logged and handled by S5 if included.
- **Mode:** non-thinking (answer-only or short program trace); thinking mode not used for training.

### 8.4 Evaluation-time interventions (for mechanistic measures)

- Use test at held-out sites: interchange at value sites of variables, positions and depths never used in training; measure interchange accuracy (IIA = fraction of items where the patched output equals y*).
- Whole-state reference: IIA under whole-state patching is the reference G* for any subspace result (e/G*).
- Mediation: in each trained model, mean- and resample-ablate h_s (and RQ2 read heads if available) and measure how much of the arm's gain over S0 disappears.
- On-manifold check: Mahalanobis distance (PCA space) of patched activations relative to natural activations at s; flag items beyond a pilot-set percentile.

---

## 9. Measurements

- **Pass@1 at fixed tokens:** greedy, fixed max-new-token budget per split, exact match after deterministic parsing; unparseable counts as wrong and is reported.
- **Rescue / break vs S0 and vs S1:** counts of wrong-to-right and right-to-wrong items, net, and per-item distribution across seeds.
- **Injected-error outcome rates:** on injected items, P(correct), P(propagated: output equals executor's answer under the injected value), P(other). Propagation ratio = P(propagated, arm) / P(propagated, S1). H5-alt-c predicts > 1 for S3.
- **Probe accuracy:** fresh linear probe (not the trained φ) fit on train-split activations, evaluated on held-out items at s and at held-out sites; selectivity = accuracy minus control-task accuracy; copy-control accuracy reported.
- **Use (IIA) at held-out sites:** fraction of items where output equals y* after interchange; reported relative to S0 and with e/G* where subspaces are used.
- **Mediation share:** MS = 1 minus [acc(M with s ablated) minus acc(S0 with s ablated)] / [acc(M) minus acc(S0)], per ablation type, bootstrap CI.
- **Pass@k at large k:** n samples per item (64 to 256), unbiased estimator 1 minus C(n minus c, k) / C(n, k).
- **KL to base** on neutral text; side-effect deltas (IFEval, MMLU-Pro or tinyBenchmarks); output perplexity under S0; repetition rate.
- **Compute:** training FLOPs and tokens per arm; inference tokens per query; amortised cost for C6.

---

## 10. Analysis plan

- **Primary outcome:** pass@1 at fixed tokens on D-GEN OOD length.
- **Primary contrast (C1):** S3 minus S2.
- **Model:** mixed-effects logistic regression, correct ~ arm + depth + (1 | template/item) + (1 | arm:seed); hierarchical bootstrap (templates, items, seeds; 10,000 resamples) for CIs.
- **Decision on C1:** superiority if CI excludes 0 and exceeds δ (PI-set); equivalence by TOST within ±δ (supports H5-alt-a or H5-alt-b depending on whether both beat S1).
- **Key secondary (pre-registered):** C2 (S3 vs S4), C5 (propagation ratio S3 vs S1, one-sided test for increase), held-out operation, second task, use at held-out sites, probe accuracy, mediation share.
- **Multiple comparisons:** Holm across secondary contrasts; FDR across depth bins and site sweeps.
- **Robustness:** λ sensitivity (dev grid curves shown); categorical vs MSE decodability loss; stop-gradient vs gradient donor; full FT vs LoRA at small scale; excluding no-change pairs; per-depth accuracy curves.
- **Figures:** (1) accuracy vs depth by arm (ID to OOD), seed bands; (2) probe accuracy vs use (IIA) per arm at trained and held-out sites, the key "decodable vs used" plot; (3) injected-error outcome stacked bars by arm; (4) mediation share by arm; (5) KL vs OOD-gain frontier; (6) pass@k curves vs S0.

---

## 11. What we have to build (PROPOSAL; suggested paths in the reasoning-computation repo)

| Item | Path | Notes |
|---|---|---|
| Counterfactual pair generator | `rc/rq4/e5/pairs.py` | Wraps D-GEN; produces (x, x', v, v', y, y*), no-change flag; second-executor check on a sample |
| Held-out operation and injected-error builders | `rc/rq4/e5/splits.py` | Uses D-GEN injection hooks |
| Site resolver | `rc/rq4/e5/sites.py` | Maps RQ1 site spec to token positions per tokenizer (Qwen vs Olmo digit tokenization differ) |
| Patch-in-training hook | `rc/rq4/e5/interchange_hook.py` | Plain PyTorch forward hook that replaces h_s with a donor tensor during a gradient-carrying forward pass; unit tests for identity patch (donor = own activation gives identical loss) and gradient flow |
| Loss modules | `rc/rq4/e5/losses.py` | L_SFT, L_dec (categorical and MSE), L_use, wrong-site variant |
| Training loop | `rc/rq4/e5/train.py` | Custom loop (two forward passes per step for S3/S4); full FT and PEFT LoRA paths; deterministic data order |
| HP grid and selection | `rc/rq4/e5/hp_grid.py` | Equal grid per arm, dev pass@1 selection |
| Configs | `rc/rq4/e5/configs/{arm}_{model}.yaml` | |
| Evaluation | `rc/rq4/e5/eval_behaviour.py`, `rc/rq4/e5/eval_mech.py` | vLLM for pass@1/pass@k; nnsight for use test, mediation; fresh probes with selectivity and copy control |
| Stats and figures | `rc/rq4/e5/analysis/` | Shared S-common module |

- **Reused:** D-GEN, F-EXEC or CLRS-Text-style generators (RQ4-E0 / PROG-E0); compatibility gate; RQ1 probe and use-test code; side-effect panel; SC/BoN harness (RQ4-E7).
- **Engineering risk:** High (custom training loop; dossier §14.1). The identity-patch unit test and a gradient check are mandatory before any run.

---

## 12. Tools and models

- **Plain PyTorch forward hooks (DR-16 ground truth):** the patched training pass must carry gradients, so the training-time interchange is implemented with HF forward hooks, not with an inference-only library.
- **nnsight:** evaluation-time patching, ablation, mediation.
- **pyvene:** only if RQ1 provides a DAS subspace for the value; then e/G* and random-init controls are mandatory.
- **PEFT LoRA:** 8B stage and the small-model PEFT comparison.
- **vLLM:** hook-free generation for pass@1, pass@k, SC/BoN.
- **Model notes:**
  - Qwen3-1.7B / 4B: cheap, same tokenizer family as Qwen3-8B, so value-site conventions transfer; mechanisms may differ from 8B (dossier §14.3), so small-model results are not a substitute.
  - Qwen3-8B: lowest tooling risk; thinking toggle unused in training.
  - Qwen3.5-9B: the value may live in Gated DeltaNet recurrent state rather than the residual stream at a single position; attention-only layers are 8 of 32 (brief). The interchange site must be defined per layer type; higher risk.
  - Olmo 3 7B: digit tokenization differs from Qwen (brief); site resolver and answer parser must be re-validated.

---

## 13. Power, feasibility and compute

### 13.1 Sensitivity (INFERENCE, back-of-envelope McNemar from dossier §13.0; pilots replace these)

| Discordant-pair rate | Detectable paired difference (80% power, α 0.05) | Items needed (approx.) |
|---|---|---|
| 20% | 5 points | about 630 |
| 20% | 10 points | about 160 |
| 10% | 5 points | about 310 |

- Seed variance and template clustering increase n; OOD-length differences between arms may be large (toy-scale results in the literature are often large) or nil, so the pilot's discordance estimate is decisive.

### 13.2 Compute (dossier §14, estimates, not measurements)

| Stage | GPU | Hours (est.) | ₹ (est.) |
|---|---|---|---|
| Small model, 3 arms x 3 seeds | A100-40GB or 80GB | 6 to 15 | about 500 to 2,100 |
| 8B, 3 arms x 3 seeds | A100-80GB | 15 to 35 | about 2,100 to 4,900 |

- **Not in the dossier estimate (INFERENCE):** control arms S4 (and S5) add about 30% to 70%; the per-arm dev grid adds about 30% to 60%; S3/S4 steps cost about 1.5x to 2x S1 steps; mechanistic evaluation and pass@k add sampling cost; overhead 30% to 100%.
- **Budget context:** about ₹10,000 credits; all 11 RQ4 experiments are estimated at ₹8,000 to ₹19,300 (dossier §14) and do not all fit. The small-model stage is affordable; the 8B stage competes directly with RQ4-E4 and should be conditional on DR-12 and the small-model gate.
- **Storage (INFERENCE; measure):** 1.7B full-FT checkpoint about 3.4 GB in bf16; keep the selected seed checkpoints only (about 3 arms x 3 seeds plus controls, roughly 30 to 60 GB) and probe heads (KB scale); 8B LoRA adapters tens to about a hundred MB each. Donor activations are computed on the fly, not cached.

---

## 14. Falsification criteria and decision gates

### 14.1 Preconditions

1. Literature Scout plus Novelty Auditor pass on auxiliary-loss, implicit-CoT and interchange-intervention-training lines; full reads of Shih et al. 2606.29522 and Bai et al. 2510.00184. If either already runs the use vs decodability head-to-head with OOD, RQ4-E5 is redesigned or dropped (PI decision).
2. Compatibility gate (parity, identity patch, replay fidelity >99%, hooks fire during generation) on the chosen model.
3. Training-hook unit tests: identity patch gives identical loss; gradients reach θ through the patched pass; donor stop-gradient behaves as configured.
4. RQ1 provides a value site on the discovery split with above-chance probe selectivity in the base model.
5. Base accuracy on D-GEN dev in a usable band; OOD-length base accuracy not at floor.
6. PI sets δ, the propagation-ratio threshold and the primary metric; pre-registration before test generation.

### 14.2 Outcomes

| Outcome | Criterion (PI sets numbers) | Interpretation |
|---|---|---|
| Support H5 (L2) | S3 minus S2 on OOD length > δ, CI excluding 0; S3 > S4 | Use objective at the value site beats decodability |
| Support H5 (L3) | L2 plus use (IIA) rises at held-out sites in S3 but not S2; mediation share in S3 ≥ threshold; propagation ratio not above threshold | Downstream read improved and mediates |
| Support H5 (L4) | L3 holds on held-out operation, second task, and at 8B (or second family) | Generalized |
| Contradict H5 | TOST equivalence S3 vs S2; or propagation ratio S3/S1 above threshold (H5-alt-c) | More-labels or decodability-sufficient account; or over-sensitivity |
| Shortcut flag | S3 > S2 ID but not OOD; use rises only at trained sites | H5-alt-d |
| Generic-regularizer flag | S4 ≈ S3 | Interchange training helps irrespective of site |
| Inconclusive | CI spans both 0 and δ | Underpowered; report |

- **Gate from small model to 8B (PROPOSAL):** proceed only if small-model S3 vs S2 is at least inconclusive-leaning-positive on dev-like OOD, S4 does not match S3, and DR-12 permits.

---

## 15. Reproducibility checklist

- [ ] Pre-registration (primary metric, contrast, δ, propagation threshold, n) before test generation
- [ ] Generator and executor versions, pair-generation seeds, split hashes logged
- [ ] RQ1 site specification pinned (layer, position rule, tokenizer)
- [ ] Unit-test outputs (identity patch, gradient flow) archived
- [ ] Full HP and λ grid results released per arm
- [ ] Seeds, data order, library versions, GPU type logged
- [ ] Checkpoints or adapters, probe heads and configs released
- [ ] Decoding settings and chat templates logged
- [ ] FLOPs and token counts per arm logged
- [ ] Evaluation sets regenerated with fresh seeds for the final run
- [ ] Independent re-run before any result is called confirmed

---

## 16. Risks

| Risk | Likelihood (INFERENCE) | Mitigation |
|---|---|---|
| Prior work (Shih et al.; interchange-training line) already does this | Medium-High, unknown | Precondition 1 |
| Circularity: use test passes by construction at trained site | High if unaddressed | Evaluate use at held-out sites, variables and depths only |
| Shortcut: model learns to copy any patched value | Medium | S4 control; OOD and held-out operation; on-manifold check |
| Over-sensitivity raises error propagation | Medium | Pre-registered propagation outcome; report as a finding either way |
| Value site from RQ1 is wrong or distributed across positions | Medium | Site sweep on dev only; multi-position patch variant as option |
| Custom training loop bugs | High | Unit tests, small-model first, second-session code review |
| Small-model mechanisms differ from 8B | Medium | Treat small-model results as method development; 8B conditional |
| Hybrid architecture (Qwen3.5-9B) complicates site definition | High if chosen | Prefer a dense model for E5 |
| Budget | High | Small model only unless gate and DR-12 pass |

---

## 17. Open decisions for the PI

1. **DR-12 sequencing.** Options: small-model stage now as method development, 8B only after PROG-E2; wait entirely for PROG-E2; proceed at 8B. Trade-off: governance and budget vs calendar time.
2. **Literature pass first?** Run Literature Scout and Novelty Auditor on auxiliary-loss / implicit-CoT / interchange-training lines and full-read Shih et al. and Bai et al. before any build; or build infrastructure in parallel. Trade-off: novelty safety vs time.
3. **Value-site definition.** Assignment-completion token; first downstream reading position; multi-position. Trade-off: cleanliness vs coverage of a distributed representation.
4. **Donor gradient.** Stop-gradient donor (simpler, cheaper) vs gradient through both runs. Trade-off: cost vs possibly stronger use shaping.
5. **Value arithmetic.** Mod-10 values vs constrained generation that stays in 0 to 9. Trade-off: mod arithmetic may be unnatural for the model vs restricted template space.
6. **Second task.** CLRS-Text-style traces vs F-EXEC. Trade-off: closeness to D-GEN vs programme reuse and realism.
7. **Control arms.** Include S4 (recommended) and S5 (optional). Trade-off: about 30% to 70% more compute vs ruling out generic-regularizer and extra-compute accounts.
8. **Small model.** Qwen3-1.7B (full FT easy) vs Qwen3-4B (closer to 8B, full FT borderline). Trade-off: fidelity vs cost.
9. **Margins and thresholds.** δ and propagation-ratio threshold a priori vs from pilot.
10. **Decodability loss form.** Categorical (default) vs MSE as in Bai et al.'s regression probe. Trade-off: fit to single-digit values vs closeness to the prior work being contrasted.

---

## 18. References used

- Shih, Winnicki & Darve. Running-state supervision. arXiv 2606.29522. Carried from the coordinator brief (29 Nov register summary); not in the RQ4 dossier or notes; label not available, treat as UNVERIFIED until read
- Bai, Pres, Deng, Tan, Shieber, Viégas, Wattenberg, Lee. Why Can't Transformers Learn Multiplication? [arXiv 2510.00184](https://arxiv.org/abs/2510.00184). ABSTRACT
- Deng, Choi, Shieber. From Explicit CoT to Implicit CoT. [arXiv 2405.14838](https://arxiv.org/abs/2405.14838). ABSTRACT
- Lin, Xie, Yuan, Yang. Implicit Reasoning in Transformers is Reasoning through Shortcuts. [arXiv 2503.07604](https://arxiv.org/abs/2503.07604). ABSTRACT
- Wang, Yue, Su, Sun. Grokked Transformers are Implicit Reasoners. [arXiv 2405.15071](https://arxiv.org/abs/2405.15071v3). ABSTRACT
- Williams & Tureci. RLTT. [arXiv 2602.10520](https://arxiv.org/abs/2602.10520). ABSTRACT
- Dalton. How Post-Training Influences Verbalized Algorithmic Computation in LMs. [arXiv 2611.13552](https://arxiv.org/abs/2611.13552). ABSTRACT
- Shalev Merin. Copied, Mixed or Computed? [arXiv 2610.28498](https://arxiv.org/abs/2610.28498). ABSTRACT
- Tanyel & Ayvaz. Whose Effect Is It? [arXiv 2611.05033](https://arxiv.org/pdf/2611.05033). FULL (partial)
- Sutter, Minder, Hofmann, Pimentel. The Non-Linear Representation Dilemma. [arXiv 2507.08802](https://arxiv.org/abs/2507.08802v2). ABSTRACT
- Hou, Zhang, Cheng, Pan, Li, Yang. Rethinking "RL Generalizes, SFT Memorizes". [arXiv 2611.14912](https://arxiv.org/pdf/2611.14912). FULL (partial)
- Yue et al. Does RL Really Incentivize Reasoning Capacity Beyond the Base Model? [arXiv 2504.13837](https://arxiv.org/abs/2504.13837). ABSTRACT
- Shenfeld, Pari, Agrawal. RL's Razor. [arXiv 2509.04259](https://arxiv.org/abs/2509.04259). ABSTRACT
- Miller, Chughtai, Saunders. Transformer Circuit Faithfulness Metrics Are Not Robust. [arXiv 2407.08734](https://arxiv.org/html/2407.08734v1). FULL
- Kudo et al. LLMs Faithfully and Iteratively Compute Answers During CoT. [arXiv 2412.01113](https://arxiv.org/abs/2412.01113). ABSTRACT
- Panda, Kadasi, Upperwal, Singh. When LLMs Stop Following Steps. [arXiv 2605.00817](https://arxiv.org/abs/2605.00817). ABSTRACT
- Markeeva et al. CLRS-Text. [arXiv 2406.04229](https://arxiv.org/abs/2406.04229). SECONDARY
- IFEval (arXiv 2311.07911), MMLU-Pro (arXiv 2406.01574), tinyBenchmarks (arXiv 2402.14992). UNVERIFIED
- Nguyen, Pham & Nguyen, probe-guided prefix resampling, EMNLP 2026. Via the 29 Nov register (DR-13) as summarised in the brief; label and link not available in this session
- RC RQ4 dossier, 27 Nov 2026 (local); research notes `editing_and_training_interventions.md`, `methodology_causal_validity.md` (local)
