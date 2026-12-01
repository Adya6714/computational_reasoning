# RC Programme, RQ4-E7: Head-to-head of fixes vs compute-matched sampling, revised E5_fix (Design document)

- **Date:** 1 December 2026
- **PI:** Adya Srivastava
- **Status:** Design for PI review. In the RQ4 registry by PI instruction (1 Dec 2026). Not approved to run; nothing frozen; no compute spent; no repository touched.
- **Skills:** Experimental Designer skill protocol followed (loaded by the coordinating session)
- **Short name:** Fix_Head_to_Head. Dossier ID E7, direction D7. Revises the older programme plan "E5_fix" (not to be confused with RQ4-E5, the auxiliary-loss experiment).
- **References this protocol:** RC_RQ4_00_Common_Protocol (B, M, G, SE, S, R-common; compute accounting; oracle policy). Only additions and changes are written here.
- **How to read section 8.4:** the original E5_fix plan is kept as the baseline design. The 14 recommendations from dossier §15.2 are listed as PROPOSALS against it (P-01 to P-14). None is adopted until the PI approves it.

---

## 0. At a glance

- **Claim (if it succeeds):** a mechanism-matched fix beats the best generic fix, including compute-matched self-consistency, best-of-N and probe-guided prefix resampling, by a pre-set margin at a pre-set cost ratio, while breaking fewer correct answers than a pre-set ceiling. With mediation, L3; with held-out templates, PI-LLM, an unrelated suite and a second family, L4.
- **Question:** does any mechanism-level fix beat, or add to, generic fixes and sampling at the same compute?
- **RQ4 link:** the decisive test of "can interventions improve reliability" against the alternative that selection and added compute explain the gain; also tests "do improvements generalize".
- **Benchmark:** RQ4-E0 / D-GEN families (held-out templates, OOD length), PI-LLM, an unrelated reasoning suite (GSM-Symbolic / NoOp, BBEH subsets), F-EXEC optional.
- **Model class:** slot M1, thinking on and off where available; M2 for the winning arm.
- **Training:** partly (arm F7, component-restricted LoRA, reused from RQ4-E4 where possible).
- **Estimated cost:** inference arms 10 to 25 A100-40GB hours, ₹840 to 2,100; plus 7 to 15 A100-80GB hours, ₹1,000 to 2,100 if the LoRA arm is not reused (dossier §14.1, INFERENCE).
- **Biggest risk:** no fix passes its own gate in RQ4-E1 to E6, leaving no matched arm worth testing; second risk, thinking-mode traces make compute-matched SC expensive and dominant.

---

## 1. The claim

**If it succeeds (H7 supported)**
- L1: the pre-declared matched fix M* raises `Acc_TE(B)` over the best generic fix G* by at least the margin, at cost ratio at most the ceiling, with break rate below the ceiling, on the confirmation split.
- L2: M* also beats its random-direction, random-component (layer-matched) and other-site controls at the same cost.
- L3: in the fixed model, ablating or patching the targeted component removes at least the PI-set share of M*'s gain (mediation), and the pre-registered internal signature (for example read-site decodability of the correct intermediate value, or attention mass on the source token) improves on held-out items; localization came from a method independent of the fix.
- L4: L3 holds on held-out templates, OOD length, PI-LLM, an unrelated suite and in M2.
- Also: `pass@1(B)` rises for M* while SC raises only `maj@k`, which separates mechanism change from selection (D7 expectation, HYPOTHESIS).

**If it fails**
- Generic wins or equivalence (TOST): the pre-declared stop rule applies (to the line or per fix; PI decision). Paper claim: "on these tasks, a compute-matched generic fix is at least as good as the best mechanism-matched fix", which is itself a useful negative result given that no inspected reasoning-steering paper has an equal-cost prompting baseline (dossier §15.2).
- Complementarity (H7-alt-b): the stacked arm wins; claim limited to "the fix adds to sampling", at L1 or L2.

**What it can never claim**
- That an oracle arm's gain is achievable; oracle arms are upper bounds only.
- L3 or L4 for any arm other than the winner (mechanistic measurements are run only for the winner).
- That a fix "repairs a mechanism" if the gain is explained by output length or variance reduction (section 9 checks).

---

## 2. Scientific question, hypothesis, competing hypotheses

**Question:** at matched total compute, does the best mechanism-matched fix beat the best generic fix (prompting, thinking mode, SC, BoN, probe-guided resampling), and is the win mediated by the targeted mechanism?

**Primary hypothesis H7 (HYPOTHESIS, dossier E7):** a mechanism-matched fix (whichever of RQ4-E1 to E6 passes its own gate, or the arm chosen under DR-12) beats the best generic fix by the pre-set margin at the pre-set cost ratio, and breaks fewer correct answers than the pre-set ceiling.

| Hypothesis | Statement | Distinguishing prediction |
|---|---|---|
| H7 | Matched fix wins | Δ = Acc_TE(M*) − Acc_TE(G*) ≥ margin; pass@1(B) rises for M*; break < ceiling |
| H7-alt-a generic suffices | Thinking mode or SC is at least as good at matched tokens (per E5_fix, ends the steering line) | TOST equivalence or Δ < 0 |
| H7-alt-b complementary | Matched fix and SC are complementary | Stacked arm beats both M* and SC at matched TE; gains concentrated on systematic errors SC cannot vote away |
| H7-alt-c variance reduction | M* makes samples agree rather than raising correctness | Higher answer agreement across samples with no rise in per-sample pass@1; SC on M* gains little |
| H7-alt-d length or mode switch | Gain comes from longer generation (Mehrafarin pattern, FULL) | Gain vanishes when output length is matched or capped |
| H7-alt-e weak priors hold | Error-signal-based fixes (F5, F6) fail as in Yuan et al. (ABSTRACT), Sun et al. (11.8% of flagged errors corrected, FULL), Goel et al. (break about equals rescue, ABSTRACT) | F5 and F6 rescue minus break near 0; pre-registered expectation (P-07) |

---

## 3. How it associates to RQ4

- **Which half:** both. It is the decisive "can interventions improve reliability" test against selection and compute alternatives, and its generalization block tests "do improvements generalize".
- **Mechanism intervened on:** whatever the winning upstream fix targets: read routing (F4, from RQ4-E3), intermediate-value direction (F6, informed by RQ4-E1), identified components (F7, from RQ4-E4), or a passing fix from RQ4-E2 (self-donor) or RQ4-E6 (verification heads, deferred by DR-15).
- **Dependencies**
  - RQ1: none directly (dossier §15.1); F6 needs read sites and value format indirectly through RQ4-E1.
  - RQ2: none directly; F7 needs RQ2 circuits through RQ4-E4.
  - RQ3: error taxonomy for stratified reporting (propagated vs natural; computation vs read errors).
  - RQ4: RQ4-E0 (benchmark, splits, baseline curves); outcomes of RQ4-E1 to E6; RQ4-E3 (label-free redirection and random-position control); RQ4-E4 (adapters, random-component draws).
  - PROG-E2 via DR-12.
- **Conflicts with the 29 Nov register (per brief; not resolved)**
  - **DR-12:** the Paper B arm is to be chosen by a pre-declared rule on the PROG-E2 outcome. Positioning: E7 takes the DR-12 arm as its pre-declared primary M*; other passing fixes become secondary contrasts under Holm. If DR-12 picks an arm not among F4 to F7, E7 adds it as a matched-fix slot.
  - **DR-13:** requires pass@1 at fixed tokens vs compute-matched SC/BoN and Nguyen-style probe-guided prefix resampling, mediation, OOD, rescue/break. E7 is the implementation of DR-13's comparison frame (consistent).
  - **DR-14:** rejects error-awareness steering and probe prediction of recoverability as contributions. Positioning: E7 has no error-awareness steering arm; F6 steers along a correct-minus-competitor value direction; F5 (probe-triggered re-ask) and B4 (probe-guided resampling) are baselines, not contributions.
  - **DR-15:** defers verification heads. An E6-derived arm is absent unless the PI reverses DR-15.

---

## 4. Evidence base

| Finding | Label | Relevance |
|---|---|---|
| SC beats debate at equal responses (GSM8K: 85.3 vs 83.2 at 6; 88.2 vs 83.0 at 9); earlier self-correction gains came from oracles, prompts or extra samples | FULL (Huang et al. 2310.01798) | Why compute-matched SC is mandatory |
| Compute-optimal allocation over 4x more efficient than best-of-N; helps only where base success is non-trivial | ABSTRACT (Snell et al. 2408.03314) | Stronger compute baselines exist |
| Imperfect verifiers cap resampling gains | ABSTRACT (Stroebl et al. 2411.17501) | Label-free BoN will plateau; report curves |
| Longer reasoning can lower accuracy | ABSTRACT (Gema et al. 2507.14417) | Thinking arm may not dominate |
| Over 90% of reflections confirmatory; training gains land in first answers | FULL (Kang et al. 2510.08308) | Supports pass@1 as the mechanism-sensitive metric |
| Steering, probe-guided BoN, self-correction and patching all fail to fix errors | ABSTRACT (Yuan et al. 2605.09502) | Low prior for F5, F6 |
| Probe-triggered re-prompt corrects 11.8% of flagged errors; 178 true vs 22 false positives | FULL (Sun et al. 2507.12379) | F5 prior; false-positive reporting |
| Reprompting breaks about as many as it rescues | ABSTRACT (Goel et al. 2608.07528) | Break accounting |
| Attention redirection corrects most stale-value errors, preserves nearly all correct answers, needs per-input adjustment | ABSTRACT (Guo et al. 2609.38866) | F4 label-free vs oracle split |
| Best-controlled steering increment about 7 points over random vectors on one pair | FULL (Venhoff et al. 2510.07364) | Margin calibration |
| CCA +4.4 to +12.1 on GSM-Symbolic; LoRA baseline reportedly tuned on test | FULL (CCA 2512.16914) | Margin calibration; F7 baseline hygiene |
| SEAL up to +14.1 on hard MATH-500 at 1.5B, +0.6 on QwQ-32B | FULL (SEAL 2504.07986) | Margin calibration; shrinkage with scale |
| Prompting beats representation steering on a broad steering benchmark | ABSTRACT (AxBench 2501.17148) | Generic arms are strong |
| Probe-guided prefix resampling | Nguyen, Pham & Nguyen, EMNLP 2026: brief / decision register only; UNVERIFIED here | Required comparator B4 under DR-13 |

- **Closest competing work:** Huang et al. 2024 (compute-matched framing, no mechanism); Snell et al. 2024; Nguyen, Pham & Nguyen 2026 (UNVERIFIED here).
- **Residual gap (INFERENCE, dossier D7):** no mechanism-level intervention has been evaluated against compute-matched SC/BoN at matched tokens.
- **Novelty risk:** low to medium for the frame; depends on Nguyen et al.'s scope, which must be read before any novelty claim.

---

## 5. Design overview

- **Primary estimand:** `Δ = Acc_TE(B; M*) − Acc_TE(B; G*)` on the confirmation split at the primary budget B, where M* is the pre-declared matched fix and G* is the best generic arm, both selected on dev by a pre-registered rule. Alternative primary (PI decision): `pass@1(B)` difference.
- **Unit of randomization:** item (fresh generator seeds), with all arms run on the same items (paired design). Sampling seeds fixed per item and arm.
- **Unit of analysis:** item, clustered by template; seeds for F7.
- **Budgets:** at least two total-TE budgets per item, B1 = 1.0x and B2 = 1.5x the reference (non-thinking greedy) mean TE, plus B3 = a larger budget (for example 4x) for the frontier only (PROPOSAL).

**Arms**

| ID | Arm | Class | Source |
|---|---|---|---|
| F1 | Restate the question | Generic (prompt) | E5_fix fix 1 |
| F2 | Thinking mode on | Generic (serial compute) | E5_fix fix 2 |
| F3 | Written-state scaffold | Generic (prompt) | E5_fix fix 3 |
| F4 | Attention redirection, label-free rule | Matched (read routing) | E5_fix fix 4; RQ4-E3 Step 2/3 |
| F5 | Probe-triggered re-ask | Matched trigger, text action (classification is an open decision) | E5_fix fix 5 |
| F6 | Steering along correct-minus-competitor direction, fixed vector | Matched (value direction) | E5_fix fix 6; RQ4-E1 |
| F7 | Component-restricted LoRA | Matched (weights) | E5_fix fix 7; RQ4-E4 |
| F-slot | Any other fix passing its own L2 gate in RQ4-E1 to E6, or the DR-12 arm | Matched | RQ4-E2, E6, DR-12 |
| SC-k | Self-consistency, k matched to the compared arm's TE | Generic (selection) | P-01 |
| BoN-k | Best-of-N with label-free verifier (re-executes the model's written steps) | Generic (selection) | P-01 |
| PGPR | Nguyen-style probe-guided prefix resampling at matched TE | Generic (internal-signal selection) | DR-13 |
| STACK | M* applied within SC, total TE matched | Stacked | H7-alt-b |
| C-RD | Random-direction steering (norm-matched, same site) | Control | P-06 |
| C-RC | Random-component LoRA (layer-matched, 3 draws) and different-layer set | Control | P-06, P-10 |
| C-RP | Redirection to random earlier positions | Control | RQ4-E3 |
| C-OS | Other-site versions of F4, F6, F7 | Control | P-06 |
| C-FL | Full LoRA, same data and hyperparameter-selection protocol | Training baseline | P-10 |
| O-F4 | Per-input oracle redirection (Guo et al. style) | Oracle upper bound | P-04 |
| O-F6 | Per-item correct-minus-competitor vector using test labels | Oracle upper bound | P-04 |
| O-PK | pass@k with a ground-truth verifier | Oracle upper bound | Common Protocol §8 |
| O-EL | Re-ask given the true error location (Tyen et al. style) | Oracle upper bound | Common Protocol §8 |

Generic vs matched classification of F1 to F7 is an ASSUMPTION based on dossier H7-alt-a (thinking mode and SC named as generic); the PI should confirm, especially for F3 and F5.

**Comparisons**

| Comparison | Purpose |
|---|---|
| M* vs G* at B1, B2 | Primary (pass mark) |
| M* vs SC-k, BoN-k, PGPR at matched TE | DR-13 requirement; selection explanation |
| STACK vs M* and vs SC | Complementarity |
| M* vs C-RD, C-RC, C-RP, C-OS | L2 specificity |
| F7 vs C-FL vs C-RC | Localization vs plain training |
| Each label-free arm vs its O- arm | Share of oracle gain recovered |
| pass@1(B) vs maj@k across arms | Mechanism vs selection |

---

## 6. Benchmarks and ground truth

- **Primary:** RQ4-E0 / D-GEN families on which E0 showed propagation (PE > 0) and on which the upstream fix was developed. Ground truth from executors A and B.
- **Generalization (E5_fix plan plus G-common):**
  - Held-out templates and OOD length bins from E0 splits.
  - PI-LLM (ABSTRACT): prompting fixes had limited success there, so a mechanism gain would be more diagnostic (dossier §15.2).
  - Unrelated reasoning suite: GSM-Symbolic / NoOp (UNVERIFIED details) and BBEH subsets (ABSTRACT); MATH-P-Hard (ABSTRACT, 279 items, underpowered alone).
  - M2 on the winning arm.
- **Side-effect suite:** SE-common (IFEval, MMLU-Pro or tinyBenchmarks; KL on neutral text; fluency).
- **Splits:** discovery (fitting vectors, probes, masks), dev (strengths, k, thresholds, prompt variants, selection of M* and G*), confirmation (fresh seeds, once), held-out templates, OOD, external.
- **Leakage:** all selection on dev; selection log timestamped before confirmation generation; external suites never used for selection.
- **Item counts (ranges; pilot fixes them):** confirmation a few hundred to about 1,000 items on the primary family (section 13); PI-LLM and external suites sized by budget.

---

## 7. Controls and baselines

| Control or baseline | Rules out |
|---|---|
| SC-k and BoN-k at matched TE | Gain is selection over extra samples (Huang et al., FULL) |
| PGPR at matched TE | Gain is internal-signal-guided selection, not mechanism change |
| F2 thinking on | Gain is generic serial compute |
| F1, F3 prompting with tuning parity | Gain is available from a prompt (AxBench, ABSTRACT) |
| C-RD random direction | Any same-norm perturbation at that site helps |
| C-RC random components, layer-matched | Capacity or layer, not component identity (CT-SFT, FULL) |
| C-RP random-position redirection | Any redirection disrupts stale reads equally |
| C-OS other-site | Localization did not inform the site (Hase et al., FULL) |
| C-FL full LoRA | Gain is task-data training |
| Length-matched decoding check | H7-alt-d: gain is longer output |
| Zero-strength hooked run | Hook artefact |
| O- arms (reported separately) | Calibrate ceiling; never part of pass mark |

---

## 8. Interventions and implementation

### 8.1 Arm operations

- **F1 restate:** prefix instruction to restate the question in own words before solving. Prompt variants tuned on dev with the same trial count as M*'s sweep.
- **F2 thinking on:** model's native thinking mode; generation capped at B. Unconstrained thinking accuracy and TE reported as a reference, outside the matched comparison.
- **F3 written-state scaffold:** instruction to write every variable's current value after each step. Paired with D13 text-only and latent-only repairs where available (P-12).
- **F4 label-free redirection:** imported from RQ4-E3: at identified read heads, at the query position, shift attention toward the latest assignment of the queried variable found by string match (rule) or by a small learned gate fitted on discovery. Strength on dev.
- **F5 probe-triggered re-ask:** a linear probe on hidden states at step boundaries (trained on discovery) flags a likely wrong step; the pipeline appends a fixed "re-check the last step" instruction and continues. Threshold on dev. All extra tokens count in TE.
- **F6 correct-minus-competitor steering:** direction `d = mean(h | correct value) − mean(h | competitor value)` at the read site, fitted on discovery items where the competitor is the propagated or stale value; applied as a fixed vector at test with strength α chosen on dev. No per-item labels at test time.
- **F7 component-restricted LoRA:** reuse RQ4-E4 adapters for the identified-component arm; otherwise train on the RQ4-E4 data with the same protocol (3 seeds).
- **SC-k:** k samples, temperature and top-p tuned on dev, majority vote over extracted answers, k set so total TE matches the compared arm within ±5% on dev.
- **BoN-k:** k samples scored by a label-free verifier that parses the model's written steps and checks each written operation against the model's own previous written values; ties broken by mean log-probability. Never compares to ground truth.
- **PGPR:** generic operationalisation until the paper is read: a probe scores the prefix at each step boundary; if the score is below τ, the last step is discarded and resampled, up to the TE budget; τ on dev. Must be reconciled with Nguyen, Pham & Nguyen's actual method before use.
- **STACK:** M* applied to each SC sample; k reduced so total TE matches B.

### 8.2 Site, layer and strength selection (discovery and dev only)

- Sites for F4, F6, F7 come from upstream experiments (RQ4-E1, E3, E4) on their discovery splits; E7 re-sweeps strength (and layer within plus or minus 2 of the upstream site, PROPOSAL) on E7 dev.
- Selection rule for M* and G* pre-registered: the arm with the highest dev `Acc_TE(B1)` subject to dev break rate below the ceiling and cost ratio at most the ceiling. If DR-12 names the arm, that arm is M* regardless of dev rank.

### 8.3 On-manifold checks

- M3 off-manifold distance for F4 and F6 at the chosen strength; strengths producing activations beyond a PI-set percentile of the natural distribution are excluded on dev.
- SE4 fluency and unparseable rate over the strength sweep.

### 8.4 Original E5_fix plan and proposed changes (PROPOSALS, not decisions)

**Original E5_fix plan (programme context, as summarised in dossier §15.2):** head-to-head of the 7 fixes, generic fixes tuned at the same budget, held-out templates, PI-LLM, an unrelated suite. **Pass mark:** matched fix beats the best generic fix by at least 10 points at no more than 1.5x cost and breaks under 3% of correct answers. **Stop rule:** if a generic fix wins, stop the steering line.

| # | Original plan | Proposed change | Rationale and evidence | Cost impact (INFERENCE) |
|---|---|---|---|---|
| P-01 | Generic fixes are prompting and thinking only | Add compute-matched SC and BoN (and PGPR per DR-13) | Huang et al. (FULL): SC beats debate and self-correction at equal samples; without sampling arms a matched fix can win against weak generics | Main inference cost driver |
| P-02 | "1.5x cost" undefined | Define cost as TE: generated tokens, extra forward passes, and fitting cost amortised over stated Q; state reference (proposed: non-thinking greedy) | Thinking mode will likely exceed 1.5x on its own; plan must say 1.5x relative to what | Logging only |
| P-03 | Accuracy only | Add `pass@1(B)` at fixed tokens alongside `Acc_TE(B)` | Separates mechanism change from selection ([IV] HYPOTHESIS) | Negligible |
| P-04 | Fixes 4 and 6 may use per-input targets | Require oracle-free test-time targets; report O-F4 and O-F6 separately as upper bounds | Guo et al. need per-input adjustment (ABSTRACT); fix 6 is fine only as a fixed fitted vector | Small (oracle arms on a subset) |
| P-05 | No mechanistic test | Mediation and internal signature for the winning matched fix | Without mediation the result stays at L2 ([MC] level iii) | Moderate, winner only |
| P-06 | No specificity controls | Random-direction, layer-matched random-component and other-site controls for fixes 4, 6, 7 | [ET], [MC] | Moderate |
| P-07 | No stated prior | Pre-register the low prior for fixes 5 and 6 from Yuan et al. (ABSTRACT), Sun et al. (11.8%, FULL), Goel et al. (ABSTRACT), Jia & Mu (about 25% flips at best, ABSTRACT) | Makes a null interpretable | None |
| P-08 | "If a generic fix wins, stop" | Replace with TOST at a pre-set margin; "not significantly better" is not "generic wins" | Avoid stopping on an underpowered null | Needs adequate n |
| P-09 | 10-point margin | Calibrate: reported targeted increments are often smaller (about 7 over random, Venhoff, FULL; +4.4 to +12.1 CCA, FULL; +14.1 shrinking to +0.6 SEAL, FULL). 10 points is strict; PI decides | Strictness vs realistic effects | Smaller margin needs more items |
| P-10 | Fix 7 alone | Add layer-matched random components, full LoRA with the same hyperparameter-selection protocol, and post-training re-localization | CCA's LoRA reportedly tuned on test (FULL) | Training cost unless reused from RQ4-E4 |
| P-11 | Fix 5 accuracy only | Report rescue and break separately and the probe's false-positive rate | Sun et al.: 178 true vs 22 false positives (FULL) | Negligible |
| P-12 | Fix 3 alone | Pair the scaffold with D13 text-only and latent-only repairs to identify which channel it acts on | Channel attribution | Small, if D13 arms exist |
| P-13 | One family | Add a second family to generalization and side-effect tests | [MC] level iv | +50% to 100% of inference cost for replicated arms |
| P-14 | Selection not specified | Choose layers, strengths, adapters on dev; evaluate test once | Tanyel & Ayvaz (FULL partial) | None |

---

## 9. Measurements

- `Acc_TE(B)`: accuracy of the full arm pipeline at total TE ≤ B per item (Common Protocol §3.3, §7).
- `pass@1(B)`: per-sample accuracy at B generated tokens; for SC/BoN arms, the mean single-sample accuracy of their samples.
- `maj@k`: SC accuracy as a function of k (frontier).
- **Cost ratio:** `CR = mean TE(arm) / mean TE(non-thinking greedy)`, with fitting cost amortised at Q = 100, 1,000, 10,000 and break-even Q.
- **Rescue and break:** `R`, `K` vs unintervened greedy at the same budget; break rate `K / #(base right)`; net `R − K`.
- **Oracle share:** `gain(label-free) / gain(O- arm)`.
- **Variance-reduction check (H7-alt-c):** answer agreement rate and answer entropy across k samples per item, per arm.
- **Length check (H7-alt-d):** mean generated tokens per arm; gain re-estimated in length-matched strata.
- **F5 probe quality:** true positive, false positive, false negative counts against executor-derived step correctness.
- **Error-type stratification (RQ3):** gains split by propagated-injected, natural computation errors and read/stale errors.
- **Winner-only mechanistic (M-common):** `med_share` under two ablation types; internal signature (read-site probe accuracy for the correct value with selectivity and copy controls; attention mass on source vs written token for F4); M3 off-manifold distance; M4 e/G* if the winner is a learned map; dose-response on dev.
- **Side effects (SE-common):** IFEval, MMLU-Pro or tinyBenchmarks deltas; KL on neutral text; perplexity, repetition, unparseable and loop rates.

---

## 10. Analysis plan

- **Primary contrast:** Δ at B2 (1.5x, matching the original cost ceiling) between M* and G* on the confirmation split; paired, template-clustered bootstrap CI (10,000 resamples).
- **Pass-mark evaluation (two versions, PI chooses before confirmation):**
  - Original: Δ ≥ 10 points, CR(M*) ≤ 1.5, break rate(M*) < 3%. The original wording does not say whether the 10 points applies to the point estimate or the CI lower bound; proposal: lower 95% CI bound > 0 and point estimate ≥ margin.
  - Revised (if P-08, P-09 adopted): margin from pilot or calibration; stop rule by TOST.
- **Stop rule logic (if P-08 adopted):**
  - Matched wins: lower CI bound of Δ > 0 and pass mark met.
  - Generic wins: upper CI bound of Δ < 0.
  - Equivalent: both TOST one-sided tests reject at the PI margin; treated as "generic at least as good", stop rule applies.
  - Inconclusive: none of the above; no stop; report underpowered.
  - Whether the stop applies to the whole steering line or per fix is a PI decision (dossier §16 item 8).
- **Secondary (Holm across the pre-registered set):** M* vs each of SC-k, BoN-k, PGPR at B1 and B2; STACK vs M* and vs SC; M* vs C-RD, C-RC, C-RP, C-OS; F7 vs C-FL; each fix vs plain greedy (rescue minus break).
- **Mixed model (robustness):** `correct ~ arm * budget + family + (1 | template) + (1 | item)`; `(1 | seed)` for F7.
- **Generalization:** the primary contrast repeated on held-out templates, OOD length, PI-LLM, the unrelated suite and M2; reported per axis, no pooling.
- **Robustness:** alternative k for SC; temperature; alternate verifier for BoN; length-matched strata; exclusion of items where any arm is unparseable.
- **Figures:** accuracy vs TE frontier per arm (with B1, B2 marked); rescue/break bars; oracle-share plot; mediation bar for the winner; forest plot of Δ across generalization axes.

---

## 11. What we have to build (PROPOSAL; paths under the reasoning-computation repo)

**`rc/rq4/e7/`**
- `arms/f1_restate.py`, `arms/f2_thinking.py`, `arms/f3_scaffold.py`.
- `arms/f4_redirect.py` (imports RQ4-E3 `redirect` module; label-free rule and gate).
- `arms/f5_probe_reask.py` (probe training on discovery, trigger, re-ask continuation, TE accounting).
- `arms/f6_steer_ccd.py` (direction fitting, fixed-vector application, strength sweep).
- `arms/f7_lora_restricted.py` (loads RQ4-E4 adapters or trains with the E4 protocol).
- `arms/slot_loader.py` (loads any passing fix from RQ4-E1, E2, E6 or the DR-12 arm by config).
- `sampling/sc.py`, `sampling/bon_labelfree.py` (written-step re-executor), `sampling/pgpr.py`.
- `stacked.py`.
- `oracle/o_f4.py`, `oracle/o_f6.py`, `oracle/o_passk.py`, `oracle/o_errorloc.py` (all write to a separate results table flagged `oracle=true`).
- `controls/` thin wrappers over `rc/rq4/common/controls/` (random direction, random components, random positions, other site).
- `budget/match.py`: dev-time calibration of k and caps per arm to hit B1, B2 within ±5%.
- `mech/winner.py`: mediation, signature, off-manifold, e/G* for the winner only.
- `analysis/frontier.py`, `analysis/primary.py`, `analysis/tost.py`, `analysis/rescue_break.py`, `analysis/oracle_share.py`, `analysis/variance_length.py`, `analysis/figures.py`.
- `configs/arms.yaml`, `configs/budgets.yaml`, `configs/selection_rule.yaml`.
- `prereg/rq4/e7/prereg_v1.md` template: primary metric, M* rule (or DR-12 arm), G* rule, margin, CR ceiling, break ceiling, TOST margin, Holm family.

**Reused:** RQ4-E0 benchmark, splits, baseline curves, outcome classifier and harness; `rc/rq4/common/` accounting, baselines, controls, mech, stats, side-effect runners, compatibility gate; RQ4-E3 redirection code; RQ4-E4 adapters and random draws.

---

## 12. Tools and models

- **Libraries:** vLLM for F1, F2, F3, SC, BoN (hook-free); HF plus hooks or nnsight for F4, F6, PGPR, F5 (need activations during generation); PEFT for F7 and C-FL; stats per Common Protocol.
- **Fairness note:** hooked arms run slower in wall-clock than vLLM arms; matching is on TE, not wall-clock, and wall-clock is reported separately.
- **Model notes**
  - Qwen3-8B: F2 available; thinking traces long, so SC at matched TE in thinking mode is expensive and B must be set per mode.
  - Qwen3.5-9B: F4 (attention redirection) reaches only the attention layers (8 of 32 per brief); F6 at recurrent layers needs custom hooks; if M1 is this model, F4 is a weaker test.
  - Llama-3.1-8B-Instruct: no F2; generic set is F1, F3, SC, BoN, PGPR.
  - Olmo 3 7B Think: digit tokenization differs from Qwen (brief); F6 directions and probes are re-fitted per model, never transferred.
  - M0 for pipeline debugging only.

---

## 13. Power, feasibility and compute

**Sensitivity (INFERENCE, dossier §13.0 back-of-envelope; pilots replace):**

| Discordant pairs | Detectable paired difference (80% power, alpha 0.05, single contrast) | Items |
|---|---|---|
| 20% | 10 points | about 160 |
| 20% | 5 points | about 630 |
| 10% | 5 points | about 310 |

- Holm over the secondary family (about 10 contrasts) and template clustering both raise required n; the pilot estimates discordance and the design effect, then n is set by simulation (`power_sim.py`).
- A 10-point margin needs fewer items than a recalibrated 5-point margin (P-09 trade-off).
- MATH-P-Hard (279) and AIME-type sets are underpowered for small effects and serve as anchors only.

**Compute (dossier §14.1 estimates, INFERENCE):**
- Inference arms: 10 to 25 A100-40GB hours, ₹840 to 2,100 (SC/BoN at matched TE, thinking on).
- LoRA arm if not reused from RQ4-E4: 7 to 15 A100-80GB hours, ₹1,000 to 2,100.
- M2 on the winning arm: +50% to 100% of the replicated inference cost; overhead 30% to 100%.
- Portfolio context: all 11 RQ4 experiments are estimated at ₹8,000 to ₹19,300 and do not all fit the about ₹10,000 budget. E7 inference arms are in bundles A and B (dossier §14.2).

**Storage:** sampled outputs for SC/BoN (text, small); activations only for the winner's mechanistic block.

**Pilot needed:** yes; M0 then M1 on about 100 dev items per arm to calibrate budgets, discordance and break rates.

---

## 14. Falsification criteria and decision gates

**Preconditions**
1. Compatibility gate passed for M1 (Common Protocol §5).
2. RQ4-E0 complete for the primary family (PE > 0; baseline curves exist).
3. At least one matched fix has passed its own L2 gate in RQ4-E1 to E6, or DR-12 has named the arm. If none, E7 does not run as a head-to-head (PI may run a generic-only frontier study instead).
4. Pre-registration filed: metric, M* and G* rules, margin, CR and break ceilings, TOST margin, Holm family, budgets.
5. Budget matching verified on dev (all matched arms within ±5% TE).

**Outcomes**
- **Support H7:** pass mark met on confirmation; L2 controls beaten; then mediation and signature tested for L3; generalization axes for L4.
- **Contradict H7 (H7-alt-a):** generic wins or TOST equivalence; stop rule applies as pre-registered.
- **H7-alt-b:** STACK beats both M* and SC with CI; report complementarity at L1 or L2.
- **H7-alt-c or alt-d:** gain disappears in per-sample pass@1 or length-matched strata; claim downgraded to selection or length effect.
- **Inconclusive:** CIs too wide; no stop; report as underpowered and request PI decision on extension.

---

## 15. Reproducibility checklist

- [ ] Pre-registration filed and hashed before confirmation generation.
- [ ] Selection log (strengths, layers, k, thresholds, prompt variants, M* and G*) timestamped.
- [ ] Vectors, probes, masks, adapters, random draws, seeds released.
- [ ] TE logs per item and arm, including fitting cost and Q.
- [ ] Oracle results stored and reported separately.
- [ ] Model revisions, library lock file, decoding settings, chat templates.
- [ ] Fresh confirmation seeds; split manifest hashes.
- [ ] Independent re-run of the primary contrast before "confirmed".

---

## 16. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| No upstream fix passes | E7 has no M* | Gate 3; generic frontier study as fallback |
| Thinking-mode cost | Matched SC in thinking mode exceeds budget | Run thinking-mode comparisons on a subset; per-mode budgets |
| Weak generic arms | Spurious "win" | Tuning parity; SC, BoN, PGPR mandatory |
| Label-free BoN verifier too weak or too strong | Mis-stated selection baseline | Report BoN curve and verifier precision on dev |
| PGPR definition differs from Nguyen et al. | Wrong DR-13 comparator | Read the paper before freezing |
| Margin too strict | Real but smaller effects declared failures | P-09 calibration; TOST |
| Variance reduction or length masquerading as mechanism | Overclaim | Section 9 checks |
| LoRA arm not reusable from RQ4-E4 | Extra ₹1,000 to 2,100 | Run F7 only if RQ4-E4 passes |
| DR-12 arm not in F4 to F7 | Design change | F-slot mechanism |

---

## 17. Open decisions for the PI

1. **Adopt P-01 to P-14** individually, as a block, or partially. Trade-off: rigour and comparability vs cost (P-01, P-06, P-13 are the costly ones).
2. **Pass mark** (dossier §16 item 7): keep 10 points / 1.5x / 3%; recalibrate after pilots; switch to equivalence-based rule. Also: does "10 points" apply to the point estimate or the CI lower bound?
3. **Stop rule** (item 8): as written; TOST at a set margin; per fix rather than per line.
4. **Cost reference:** non-thinking greedy (proposed) or thinking-on; amortisation Q.
5. **Primary metric:** `Acc_TE(B)` (proposed for the head-to-head) or `pass@1(B)`.
6. **Generic vs matched classification** of F3 and F5.
7. **M* selection:** DR-12 arm (proposed default when available) or dev-best passing fix.
8. **Budgets:** B1 = 1.0x, B2 = 1.5x, B3 = 4x (proposed) or other.
9. **Thinking mode:** run every arm in both modes; thinking as a generic arm only (cheaper).
10. **Oracle arms:** include O-F4, O-F6, O-PK, O-EL as upper bounds (proposed) or drop to save cost.
11. **M2:** for the winner only (proposed) or for all arms.
12. **DR-15 and verification heads:** keep the E6-derived slot closed (current register) or reopen.

---

## 18. References used

- Huang et al. 2310.01798, FULL. https://arxiv.org/abs/2310.01798
- Snell et al. 2408.03314, ABSTRACT. https://arxiv.org/abs/2408.03314
- Stroebl, Kapoor, Narayanan 2411.17501, ABSTRACT. https://arxiv.org/abs/2411.17501v1
- Gema et al. 2507.14417, ABSTRACT. https://arxiv.org/abs/2507.14417v2
- Kang et al. 2510.08308, FULL. https://arxiv.org/html/2510.08308v1
- Yuan et al. 2605.09502, ABSTRACT. https://arxiv.org/abs/2605.09502
- Sun, Stolfo, Sachan 2507.12379, FULL. https://arxiv.org/abs/2507.12379
- Goel, Bandyopadhyay, Shenk 2608.07528, ABSTRACT. https://arxiv.org/abs/2608.07528
- Jia & Mu 2609.25366, ABSTRACT. https://arxiv.org/abs/2609.25366
- Guo et al. 2609.38866, ABSTRACT. https://arxiv.org/abs/2609.38866
- Venhoff et al. 2510.07364, FULL. https://arxiv.org/html/2510.07364v3
- Prakash, Ren, Moritz, Assogba (CCA) 2512.16914, FULL. https://arxiv.org/abs/2512.16914v1
- Chen et al. (SEAL) 2504.07986, FULL. https://arxiv.org/html/2504.07986v3
- Wu et al. AxBench 2501.17148, ABSTRACT. https://arxiv.org/abs/2501.17148
- Mehrafarin, Parekh, Konstas 2604.23351, FULL. https://arxiv.org/abs/2604.23351
- Tyen et al. 2311.08516, ABSTRACT. https://arxiv.org/abs/2311.08516v3
- Hase et al. 2301.04213, FULL. https://arxiv.org/abs/2301.04213
- Nur'aini et al. (CT-SFT) 2601.08146, FULL. https://arxiv.org/html/2601.08146
- Tanyel & Ayvaz 2611.05033, FULL partial. https://arxiv.org/pdf/2611.05033
- Wang & Sun, PI-LLM 2506.08184, ABSTRACT. https://arxiv.org/abs/2506.08184
- Kazemi et al. BBEH 2502.19187, ABSTRACT. https://arxiv.org/abs/2502.19187
- Huang et al. MATH-Perturb 2502.06453, ABSTRACT. https://arxiv.org/abs/2502.06453
- GSM-Symbolic (Mirzadeh et al. 2410.05229), IFEval, MMLU-Pro, tinyBenchmarks: UNVERIFIED (no links in notes).
- Nguyen, Pham & Nguyen, EMNLP 2026 (probe-guided prefix resampling): brief / decision register only; UNVERIFIED here.
- RQ4 dossier (27 Nov 2026) sections 3.6, 7.2, 11 (D7), 13.0, 13 E7, 14, 15, 16; RC_RQ4_00_Common_Protocol and RC_RQ4_E0_Benchmark_Build (1 Dec 2026).
