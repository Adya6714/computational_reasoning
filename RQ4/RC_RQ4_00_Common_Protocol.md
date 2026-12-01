# RC Programme, RQ4-00: Common Protocol for all RQ4 experiments (Design document)

- **Date:** 1 December 2026
- **PI:** Adya Srivastava
- **Status:** Design for PI review. In the RQ4 registry by PI instruction (1 Dec 2026). Not approved to run; nothing frozen; no compute spent; no repository touched.
- **Skills:** Experimental Designer skill protocol followed (loaded by the coordinating session)
- **Scope:** the shared protocol that RQ4-E0 to RQ4-E10 reference. Each experiment document lists only what it adds to or changes in this protocol.
- **Sources:** RQ4 dossier of 27 Nov 2026 (sections 6, 7, 13.0, 14, 15, 16), the RQ4 research notes, and the coordinator brief of 1 Dec 2026. The 29 Nov decision register (DR-01 to DR-20) and the RQ1 design were not readable in this session (no Projects tool); everything attributed to them here comes from the brief and must be checked against those documents.
- **Naming:** RQ4-E0 to RQ4-E10 are this question's experiments. PROG-E0 to PROG-E5 are the 29 Nov programme experiments. RQ1-E1 to RQ1-E6 are RQ1's. "E5_fix" is the older programme plan that RQ4-E7 revises; it is not RQ4-E5.

---

## 1. Purpose

- Fix one shared standard for what each RQ4 result may claim, so that 11 experiments do not each invent their own controls, statistics and cost rules.
- Define the shared packages (B, M, G, SE, S, R-common) once, with operational definitions.
- Define the shared benchmark layer, split policy and the no-AI-judge rule.
- Define compute accounting, so that "compute-matched" means the same thing in every experiment (DR-13 requires compute-matched comparisons for any RQ4 claim, per the brief).
- Define the oracle policy, naming, repository layout, the portfolio budget and the dependency graph.
- Everything here is a PROPOSAL. Thresholds, margins, sample sizes, models and benchmarks remain Proposed until the PI approves them.

**RQ4 (fixed wording):** "Can interventions on the underlying computational mechanisms improve reasoning reliability, and do these improvements generalize?"

---

## 2. Evidence standard (L1 to L4)

Source: dossier §7.2, itself a HYPOTHESIS from the methodology notes, not frozen. Requirements are cumulative: L3 needs everything in L1 and L2.

| Level | Claim licensed | Requirements (cumulative) |
|---|---|---|
| L1 Behaviour change | The intervention changes the target metric | Pre-registered primary metric and contrast; at least 3 seeds where training is involved; paired, item-clustered bootstrap CIs; multiplicity correction across layers, sites and strengths; full per-item effect distribution including the fraction made worse (break count); held-out test disjoint from fitting and selection; capability retention and fluency or KL over the strength sweep; equal-cost prompting baseline; compute-matched SC and BoN (DR-13); LoRA or SFT baseline for training arms; answer-format balancing |
| L2 Mechanism-specific behaviour change | The effect depends on this site, direction or component | Norm- and rank-matched random direction or subspace at the same site; same intervention at non-target sites and layers; size- and layer-matched random components for weight edits; off-target task; whole-state reference e/G* and random-init model control for learned maps; at least two ablation types; off-manifold distance and neutral-text perplexity |
| L3 Mechanistic improvement | The targeted mechanism got better and mediates the gain | Localization by a method independent of the intervention; post-intervention mediation (ablate or patch the mechanism, report direct and total effects because of self-repair); a pre-registered internal signature (for example intermediate-value decodability at the read site, attention routing) on held-out data with selectivity- and copy-controlled probes; dose-response |
| L4 Generalized mechanistic improvement | L3 holds beyond the fitting distribution | Pre-declared OOD axes (surface, structure, length or depth, domain); contamination-controlled fresh instances; the internal signature also holds OOD; compute- and data-matched SFT or RL comparison; second model family and at least two sizes; released code, vectors, seeds; independent re-run |

Programme-wide additions (INFERENCE from dossier §7.2, compatible with the table):
- **Non-oracle targeting** at test time for any pass-mark claim (section 9 below).
- **Copy control** for any "repaired intermediate value" (Shalev Merin minimal pairs, ABSTRACT).
- **Rescue and break accounting** on base-correct and base-wrong items separately.
- **Pass@1 at fixed token budget** reported for every arm, to separate mechanism change from selection or added compute.

Rule: every RQ4 result statement carries its level (for example "L2 on D-GEN held-out templates, Qwen slot M1 only"). No result may be stated at a level whose requirements were not all met. No literature-validated threshold exists for "substantial" mediation shrinkage or acceptable off-manifold distance (dossier §7.2); the PI sets both before any confirmation run.

---

## 3. Shared packages

### 3.1 B-common: baselines

| ID | Baseline | Rules out |
|---|---|---|
| B1 | Equal-cost prompting: restate the question; "check each intermediate value"; written-state scaffold (E5_fix fixes 1 and 3) | Gain is available from a prompt at the same cost (AxBench: prompting beats representation steering, ABSTRACT) |
| B2 | Self-consistency (majority vote) at matched total TE (section 7) | Gain is selection over samples, not a mechanism change (Huang et al. 2310.01798, FULL: SC beats debate at equal samples) |
| B3 | Best-of-N with a **label-free** programmatic verifier at matched TE (the verifier re-executes the model's own written steps for internal consistency; it never sees ground truth). A ground-truth verifier is pass@k and is an oracle arm | Gain is verification plus selection |
| B4 | Probe-guided prefix resampling in the style of Nguyen, Pham & Nguyen (EMNLP 2026), at matched TE. Required by DR-13 per the brief. This paper is not in the RQ4 dossier or notes: UNVERIFIED here; the operational definition must be checked against the paper before use | Gain comes from using an internal signal to select, not from changing the computation |
| B5 | Thinking mode on vs off where the model has a toggle (E5_fix fix 2) | Gain is generic added serial compute |
| B6 | Training arms: LoRA and full FT (or high-rank LoRA if full FT does not fit; state the substitution) on the same data, steps and hyperparameter-selection protocol | Gain is just training on the task data (CCA's LoRA baseline reportedly tuned on test, FULL) |
| B7 | Random direction, norm- and rank-matched, same site | Any perturbation of that size at that site helps |
| B8 | Random components, size- and layer-matched (at least 3 draws), plus a different-layer set | Capacity or layer, not component identity, drives the gain (CT-SFT random heads competitive, FULL) |
| B9 | Other-site controls: same intervention at non-target layers and positions | Localization did not inform the edit site (Hase et al. 2301.04213, FULL) |
| B10 | Zero-strength hooked run (hooks on, no edit) | Hook or numerics artefact |

Tuning parity (PROPOSAL): every baseline gets the same number of dev-split tuning trials as the intervention it is compared with (prompt variants, k, temperature). A fix that was tuned with 50 sweeps against a baseline tuned with 1 is not a fair head-to-head.

### 3.2 M-common: mechanistic measurements

- **M1 Probe accuracy** for each targeted intermediate value, before and after intervention, on held-out items, with a selectivity control (control task or random labels) and a copy control (minimal pairs where the value is copied vs computed).
- **M2 Mediation**: after the intervention, ablate or patch the targeted component; report total effect, direct effect and the share of the gain removed: `med_share = (gain_fix − gain_fix_with_component_ablated) / gain_fix`. Report under at least two ablation types (zero, mean, resample; Miller et al. 2407.08734, FULL, show metrics are not robust to this choice).
- **M3 Off-manifold distance** of intervened activations: Mahalanobis distance in a PCA space fitted on natural activations at the same layer and position (after Vogels et al., FULL summarised), reported as a percentile of the natural distribution.
- **M4 Whole-state ratio** for learned interventions: `e/G*`, where e is the learned intervention's effect and G* is the effect of patching the whole residual state at the same site from the counterfactual run (Tanyel & Ayvaz 2611.05033, FULL partial: learned DAS often exceeds the total effect). Plus a random-init model control.
- **M5 Dose-response**: strength vs internal signature vs output, on dev.

### 3.3 Behavioural measurements (all experiments)

- `pass@1(B)`: one sample, generation capped at B generated tokens, correct if the rule-extracted answer equals ground truth; unparseable or truncated counts as wrong.
- `Acc_TE(B)`: accuracy of the full pipeline (single sample, SC vote, BoN pick, or fix plus re-ask) when total TE per item is at most B.
- Rescue `R = #(base wrong → arm right)`, break `K = #(base right → arm wrong)`, against the unintervened model at the same budget and decoding. Break rate = K / #(base right).
- Per-item effect distribution, including the anti-steered fraction.
- Tokens generated, TE (section 7), wall-clock, GPU-hours.

### 3.4 G-common: generalization tests

- G1 Held-out templates, never used for fitting or selection.
- G2 Another task with a different value type (number vs entity vs code state).
- G3 OOD length or depth beyond the fitting range (length bins defined in section 4.4).
- G4 Second model family (slot M2, section 6).
- G5 Prompt format: zero-shot, few-shot, different system prompt.
- G6 External anchors: GSM-Symbolic / NoOp, MATH-P-Hard, BBEH subsets, Reasoning Gym held-out tasks (details UNVERIFIED or ABSTRACT, section 4.3).

### 3.5 SE-common: side effects

- SE1 Unrelated suite: IFEval and MMLU-Pro, or tinyBenchmarks subsets for cheap sweeps (details UNVERIFIED; tinyBenchmarks IRT anchors fitted on unintervened models may be biased under intervention, HYPOTHESIS).
- SE2 Correct answers broken on the target task (break rate).
- SE3 KL to the base model on a fixed neutral-text set (forgetting tracks KL per RL's Razor 2509.04259, ABSTRACT).
- SE4 Fluency without an AI judge: perplexity of outputs under the unintervened model, n-gram repetition rate, unparseable-answer rate, loop rate (identical line repeated 3 or more times, PROPOSAL).

### 3.6 S-common: statistics

- Paired, item-level bootstrap (10,000 resamples), **clustered by template** (resample templates, then items within template), for every contrast with a baseline. Hierarchical bootstrap over seeds and items for trained arms.
- Mixed-effects logistic models where a covariate structure matters: `correct ~ arm + covariates + (1 | template) + (1 | item)`, plus `(1 | seed)` for trained arms.
- At least 3 seeds for any training.
- Selection on discovery and dev only; single evaluation on the confirmation split.
- Multiplicity: Holm across the pre-registered confirmatory contrasts; Benjamini-Hochberg FDR across exploratory sweeps (layers, sites, strengths) that are reported but not used for claims.
- Nulls: TOST against an equivalence margin set by the PI in advance (the dossier's example, plus or minus 3 points, is not a decision).
- Power (INFERENCE, back-of-envelope McNemar approximation from dossier §13.0; pilots replace these): at 20% discordant pairs, about 630 items for a 5-point paired difference at 80% power and alpha 0.05, about 160 for 10 points; at 10% discordance, about 310 for 5 points. AIME (n = 30) and MATH-Perturb P-Hard (n = 279) are underpowered for small effects. Every experiment runs a pilot to estimate discordance, then sizes n by simulation including the template-cluster design effect.
- Pre-registration of primary metric, primary contrast, margin and selection rule before the confirmation split is touched.

### 3.7 R-common: reproducibility

- Release code, vectors, masks, LoRA weights, seeds, decoding settings, generator seeds and split manifests with SHA-256 checksums.
- Regenerate fresh confirmation instances from the generators for the final run (contamination control, GSM1k concern, ABSTRACT).
- Log every forward pass and every generated token per item (section 7).
- Model weights pinned by repository revision hash; library versions pinned in a lock file.
- Independent re-run (fresh seed, second session or second person) before any result is called confirmed.

---

## 4. Shared benchmark layer

### 4.1 D-GEN (Proposed; shared with RQ1 and RQ3)

- Procedural assignment-chain generator derived from Kudo et al. 2412.01113 (ABSTRACT: `v = d`, `v = d ± v`, single-digit values, distractors) and Panda et al. 2605.00817 procedures (ABSTRACT: accuracy 63% at 5 steps to 20% at 95 steps).
- Dials: write-to-read distance, fan-out, redundancy (number of independent copies of a value), width and depth, distractor count.
- Injection hooks: wrong value at step k in the prompt or in a forced model-written prefix (built in RQ4-E0).
- Ground truth: executor; a second independent implementation checks the output (RQ4-E0 proposes checking all items, since it is cheap).

### 4.2 F-EXEC (Proposed)

- Traced Python execution from CRUXEval (800 functions), the LiveCodeBench execution split (date-split), REval (HumanEval / ClassEval variable-state tasks). Details of all three are UNVERIFIED in the RQ4 dossier.
- Ground truth by `sys.settrace` plus a second tracer; input re-sampling for contamination; counterfactual pairs by re-execution; identifier renaming controls.

### 4.3 Existing suites usable (labels as in the dossier; details UNVERIFIED unless stated)

| Suite | Use in RQ4 | Label |
|---|---|---|
| PI-LLM 2506.08184 | Interference and staleness (RQ4-E3, E7, E9) | ABSTRACT |
| Entity tracking boxes (Kim & Schuster; Tang et al. code) | Entity-valued state | UNVERIFIED (Kim & Schuster); ABSTRACT (Tang) |
| CICM (Guo et al. 2609.38866) | Staleness replication (RQ4-E3) | ABSTRACT; dataset details UNVERIFIED |
| GSM-Symbolic / NoOp | Behavioural OOD anchor | UNVERIFIED |
| MATH-Perturb P-Hard (279) | Behavioural OOD anchor, underpowered alone | ABSTRACT |
| BBEH | Unsaturated held-out anchor | ABSTRACT |
| Reasoning Gym held-out tasks | Held-out task generalization | ABSTRACT |
| CLRS-Text | Algorithm traces | SECONDARY |
| IFEval, MMLU-Pro, tinyBenchmarks | SE1 panel | UNVERIFIED |

### 4.4 Ground truth and the no-AI-judge rule

- Every label is produced by a program (executor, tracer, regex answer extractor) or by a human. No LLM produces labels, judges outputs, extracts answers or classifies reasoning steps.
- LLMs may act only as bug-finders on generator code (for example reviewing a generator for logic errors). Any bug they flag is fixed and verified by a human and by tests.
- Rule-based classifiers (answer extraction, step parsing, correction detection) are validated against a PI-labelled sample (PROPOSAL: 200 items per family) and their agreement is reported.

### 4.5 Split policy and leakage rules

| Split | Contents | Used for |
|---|---|---|
| Discovery | In-distribution templates, length bins L1 to L2 | Localization, direction fitting, site selection, probe training |
| Dev | Same templates as discovery, disjoint items and seeds | Strength, layer, k and threshold selection; pilots |
| Confirmation | Same templates, fresh generator seeds drawn at run time | Primary contrast, touched once |
| Held-out templates | Templates never used in discovery or dev | G1 |
| OOD length | Length bins beyond the fitting range | G3 |
| External anchors | Section 4.3 | G6 |

Leakage rules (PROPOSAL):
- Splits are made at template level. A template ID appears in exactly one of {fitting templates, held-out templates}.
- Counterfactual partners and injected-error variants always stay in the same split as their base item.
- Variable names, entity names and number values are re-drawn per item; deduplicate by canonical program form across splits.
- A split manifest (item ID, template ID, seed, split, canonical hash) is written and checksummed before any model sees the data; every run records the manifest hash.
- Site, layer and strength choices are recorded in a selection log with timestamps before the confirmation split is generated.

---

## 5. Shared tooling stack and compatibility gate

Tooling (DR-16, Proposed, per brief):

| Need | Tool | Why |
|---|---|---|
| Ground-truth activation access | Plain PyTorch forward hooks on Hugging Face models | Fewest abstractions; reference path for all others |
| Patching, path patching, attention suppression | nnsight | Intervention graphs on HF models |
| DAS only | pyvene | Purpose-built for interchange interventions |
| Hook-free generation (SC, BoN, baselines) | vLLM | Throughput |
| Hooked generation and replay | HF with hooks (slower) | vLLM generally cannot host activation hooks (dossier §14.1) |
| Training | PEFT LoRA | Standard; component-restricted masks via target modules or gradient masks |
| Statistics | numpy/scipy bootstrap; statsmodels or lme4 for mixed models; TOST | Standard |
| Not core | TransformerLens, SAELens, circuit-tracer | Model support and parity risk for the candidate models |

**Compatibility gate (must pass before any research compute, per model):**
1. Parity: HF and vLLM greedy outputs identical on a fixed 200-item set (or logit difference below a tolerance set on the debugging model).
2. Identity patch: patching each hooked site with its own activation changes no output token and leaves logits within numerical tolerance.
3. Replay fidelity above 99%: teacher-forcing a vLLM-generated trace through the hooked HF model reproduces the argmax token at at least 99% of positions.
4. Hooks fire during generation: per-step call counts logged and equal to the expected count.
5. Chat template and thinking-block handling verified for forced-prefix generation (RQ4-E0 need).
Gate results are stored under `rc/rq4/common/gates/reports/` with model revision hashes. The gate is run first on the debugging slot M0.

---

## 6. Model policy and per-model notes

- Designs are model-agnostic with three slots: **M1** primary, **M2** second family, **M0** debugging only. DR-05 is a conflict the PI decides; nothing here picks a model.
- Results from M0 are never reported as findings about M1.

| Candidate | Slot | Notes for RQ4 (INFERENCE unless labelled) |
|---|---|---|
| Qwen3-8B | M1 candidate | Dense GQA transformer; thinking toggle gives a clean B5 condition; thinking traces are long, raising SC and BoN cost; best tooling per programme notes |
| Qwen3.5-9B (hybrid Gated DeltaNet) | M1 or M2 candidate | Per the brief, attention-only interventions reach only 8 of 32 layers; recurrent state needs custom hooks; young tooling (vLLM and nnsight support must be checked in the gate) |
| Llama-3.1-8B-Instruct | M1 or M2 candidate | No thinking toggle, so B5 does not apply; number tokenization must be checked, not assumed |
| Olmo 3 7B Think (with SFT, DPO, RLVR checkpoints) | M2 candidate; required for RQ4-E8 | Open data helps contamination checks; Dalton 2611.13552 (ABSTRACT) already uses Olmo 3 stage checkpoints, raising novelty risk for RQ4-E8 |
| Qwen3-4B / Qwen3-1.7B | M0 | Pipeline debugging; RQ4-E5 small-model arm |

- Digit tokenization differs between Qwen and Olmo (brief). Generators store per-model token spans for every intermediate value; no experiment assumes one token per digit.
- L4 requires M2 and at least two sizes (dossier §7.2); budget for this must be reserved (section 10).

---

## 7. Compute accounting rules

Unit: **token-equivalent (TE)**. All rules are PROPOSAL.

1. Each generated token = 1 TE (decode).
2. Each prompt or prefix token processed without KV-cache reuse = 1 prefill token, logged separately. Primary matching uses generated TE plus extra-pass TE (B-common definition); a FLOP-proxy (approximately 2 × parameters × all tokens processed, INFERENCE) is reported as a secondary column.
3. Extra forward passes: any pass a method adds (self-donor recompute, probe re-read, consensus donors, re-ask) counts its generated tokens in full and its re-processed context as prefill tokens. A probe evaluated on activations already computed costs 0 extra TE but is logged.
4. Hooked passes count the same TE as unhooked; the slowdown is reported as wall-clock, not TE.
5. One-time fitting cost (vector extraction, probe training, localization, LoRA training, hyperparameter sweeps on dev) is converted to TE: forward-only passes at 1 TE per token processed; training at about 3 TE per training token (forward plus backward, INFERENCE). Amortised per query as `TE_fit / Q`, reported at Q = 100, 1,000 and 10,000, plus the break-even Q at which the fix's total cost equals the matched baseline's. Q is a PI decision.
6. Reference unit for cost ratios: non-thinking greedy decoding of the same model on the same item (dossier §15.2 recommendation 2). Cost ratio = mean TE(arm) / mean TE(reference).
7. Matching: SC, BoN and B4 get k (or resampling budget) such that mean TE per item on dev is within plus or minus 5% of the compared arm's; every comparison is also shown as an accuracy-vs-TE curve over at least two budgets.
8. Measured GPU-hours and ₹ from JarvisLabs billing are logged per run next to the dossier §14 estimate.

---

## 8. Oracle policy

- **Definition:** an arm is an oracle if, at test time, it uses anything derived from that item's ground truth: correct answer, correct intermediate value, error location, a donor from a correct run, per-item strength or target chosen with labels, or a verifier that checks against ground truth (pass@k).
- **Policy (proposed default; dossier §16 decision 9 remains the PI's):** oracle versions are reported only as labelled upper bounds, with IDs prefixed `O-`, in a separate table, never in pass marks, primary contrasts or headline claims.
- Semi-oracles (for example known error location, as in Tyen et al. 2311.08516, ABSTRACT) are labelled `O-` as well.
- Every non-oracle arm documents where each test-time input comes from; fitted quantities (vectors, masks, thresholds) must be fitted on discovery or dev only.
- Reporting rule: "share of oracle gain recovered" = gain(label-free) / gain(oracle), with CI.

---

## 9. Naming and file layout (PROPOSAL; to be reconciled with the existing reasoning-computation repo, which is not readable in this session)

```
rc/
  bench/                      # owned by PROG-E0 if the PI agrees (shared with RQ1, RQ3)
    dgen/  fexec/  external/
  rq4/
    common/
      accounting/   te_counter.py, fitting_cost.py, budget_matcher.py
      baselines/    prompts.py, sc.py, bon_labelfree.py, probe_prefix_resample.py, thinking.py
      controls/     random_direction.py, random_components.py, other_site.py, zero_strength.py
      mech/         probes.py, mediation.py, ablations.py, manifold.py, whole_state_ratio.py
      side_effects/ ifeval.py, mmlu_pro.py, tinybench.py, kl_neutral.py, fluency.py
      stats/        cluster_bootstrap.py, glmm.py, tost.py, multiplicity.py, power_sim.py
      gates/        compat_gate.py, reports/
      io/           run_manifest.py, schema.py
    e0/ ... e10/      # one folder per experiment
configs/rq4/e<n>/*.yaml
prereg/rq4/e<n>/prereg_v<k>.md
results/rq4/e<n>/<run_id>/   # manifest.json: git SHA, model revision, split hash, seeds, decoding, TE log
```

- Run IDs: `rq4-e<n>_<model-slot>_<split>_<YYYYMMDD>_<short-hash>`.
- Arm IDs: experiment-local (for example `F4`, `SC-k8`, `O-F4`), defined in each design document.

---

## 10. Portfolio budget (estimates, INFERENCE from dossier §14; not measurements)

Budget envelope: about ₹10,000 JarvisLabs credits, about 119 A100-40GB hours (₹84/h) or about 71 A100-80GB hours (₹140/h).

| ID | Short name | GPU | GPU-hours (est.) | ₹ (est.) | Main cost driver |
|---|---|---|---|---|---|
| RQ4-E0 | Benchmark build and baseline sweep | A100-40GB | 3 to 8 | 250 to 670 | Baseline sweeps |
| RQ4-E1 | Lever dissection | A100-40GB | 8 to 16 | 670 to 1,340 | Activation caching |
| RQ4-E2 | Self-donor repair | A100-40GB | 10 to 20 | 840 to 1,680 | Donor passes, matched SC |
| RQ4-E3 | Read routing, Guo replication | A100-40GB | 6 to 12 | 500 to 1,010 | Attention edits during generation |
| RQ4-E4 | Component-restricted LoRA | 40GB + 80GB | 8 to 14 + 10 to 30 | 2,070 to 5,380 | About 7 arms x 3 seeds training |
| RQ4-E5 | Use vs decodability loss | small model / 8B | 6 to 15 / 15 to 35 | 500 to 2,100 / 2,100 to 4,900 | Custom training loop |
| RQ4-E6 | Verification-head amplification | A100-40GB | 6 to 12 | 500 to 1,010 | Alpha grid, long outputs |
| RQ4-E7 | Fix head-to-head | 40GB (+80GB) | 10 to 25 (+7 to 15) | 840 to 2,100 (+1,000 to 2,100 if LoRA not reused) | SC/BoN at matched TE |
| RQ4-E8 | Stage-checkpoint diff and grafting | A100-40GB | 8 to 16 | 670 to 1,340 | Several checkpoints |
| RQ4-E9 | Interference relief | A100-40GB | 6 to 12 | 500 to 1,010 | Long PI-LLM contexts |
| RQ4-E10 | Transfer matrix | A100-40GB | 8 to 20 | 670 to 1,680 | Tasks squared |
| **All 11** | (E5 small, E7 inference arms) | | | **about 8,000 to 19,300** | |

Add-ons (INFERENCE, dossier §14.1): debugging and idle overhead 30% to 100%; a second family adds 50% to 100% of the replicated experiment's inference cost. With overhead alone, the full portfolio is about ₹10,400 to ₹38,600.

**Conclusion: the 11 experiments do not all fit ₹10,000.** Even the low estimate leaves about ₹2,000 before overhead and nothing for M2.

Bundles (dossier §14.2, before overhead):

| Bundle | Contents | ₹ (est.) | Fits ₹10,000? |
|---|---|---|---|
| A inference-first | E0 + E1 + E2 + E3 + E9 + E7 inference arms | about 3,600 to 7,800 | Yes at low and middle range; tight after overhead |
| B training-centred | E0 + E1 + E4 + E7 inference arms | about 3,800 to 9,500 | Only at the low end; little room for M2 |
| C post-training analysis | E0 + E1 + E6 + E8 | about 2,100 to 4,400 | Yes, with room for M2 or E9 |
| D all | E0 to E10 (E5 small) | about 8,000 to 19,300 | No |

Proposed reserve (dossier §16 decision 19, PI decides): hold 20% to 30% of credits for replication and reruns.

---

## 11. Dependency graph

Edges read "A -> B" as "B needs an output of A". Inputs from RQ1 to RQ3 are taken from dossier §15.1; the decision-register edge (DR-12) is from the brief.

```
RQ1 value format (content / pointer / reconstruction) --> RQ4-E1, RQ4-E2, RQ4-E10
RQ1 use tests, copy controls ----------------------------> RQ4-E1, RQ4-E5
RQ1 staleness, capacity (width x depth x distance) -----> RQ4-E3, RQ4-E9
RQ2 write/read sites, read heads -----------------------> RQ4-E1, RQ4-E2, RQ4-E3, RQ4-E5, RQ4-E9
RQ2 validated circuits (MIB-style) ---------------------> RQ4-E4, RQ4-E8 (Olmo family)
RQ3 propagation curves, error taxonomy -----------------> RQ4-E2, RQ4-E7 (stratification)
RQ3 recovery / verification heads ----------------------> RQ4-E6
PROG-E0 (shared benchmark build, with RQ3) <==> RQ4-E0  (build once)
PROG-E2 outcome --(DR-12 pre-declared rule)--> choice of the Paper B arm --> RQ4-E7 primary matched fix

RQ4-E0 --> RQ4-E1, E2, E3, E5, E6, E7, E9 (benchmark, splits, baseline curves)
RQ4-E1 --> RQ4-E2 (if values are content codes) or RQ4-E3 (if pointers)
RQ4-E3 --> RQ4-E7 arm F4 (label-free redirection; random-position control)
RQ4-E4 --> RQ4-E7 arm F7 (reuse adapters)
RQ4-E1 .. RQ4-E6 (any fix passing its own L2 gate) --> RQ4-E7
any fix at L2 (E1 to E9) --> RQ4-E10
RQ4-E7 winner --> RQ4-E10 (priority source for transfer)
```

Critical path (INFERENCE): compatibility gate -> RQ4-E0 / PROG-E0 -> RQ1 value-format result -> RQ4-E1 -> one of RQ4-E2 / E3 -> RQ4-E7 -> RQ4-E10.

### 11.1 Conflicts with the 29 Nov decision register (flagged, not resolved)

| Register item (per brief) | Affected RQ4 experiments | Positioning proposed in the designs |
|---|---|---|
| DR-12: Paper B arm chosen by a pre-declared rule on PROG-E2 outcome | RQ4-E7 (choice of primary matched fix) | E7 accepts the DR-12 arm as its pre-declared primary matched fix; other fixes become secondary contrasts |
| DR-13: compute-matched SC/BoN and Nguyen-style probe-guided resampling, mediation, OOD, rescue/break for any claim | All | Built into B-common, M-common, G-common (consistent) |
| DR-14 rejects as contributions: error-awareness steering; stale-binding mechanism; injected-only recovery anatomy; probe prediction of recoverability | RQ4-E1 error-awareness arm; RQ4-E3 Guo replication; RQ4-E0 injected variants; RQ4-E7 F5 | Positioned as control, replication gate or infrastructure, never as headline |
| DR-15 defers verification heads, stage checkpoints, capacity grid, hybrid recurrent carriage | RQ4-E6, RQ4-E8, RQ4-E9, Qwen3.5-9B slot | Designs exist in the registry; running them conflicts with DR-15 until the PI decides |

---

## 12. Open decisions for the PI

1. **Evidence standard adoption.** Adopt L1 to L4 as written; adopt with changes; keep as guidance only. Trade-off: rigour and comparability vs flexibility.
2. **Primary metric.** `pass@1(B)`; `Acc_TE(B)` at matched TE; rescue minus break. Trade-off: separating mechanism from selection vs comparability with prior papers.
3. **TOST margins and mediation threshold.** Set a priori (for example plus or minus 3 points) or from pilots. No literature-validated value exists.
4. **Oracle policy.** Proposed default: labelled upper bounds only. Alternative: ban oracle arms entirely. Trade-off: useful ceilings vs simplicity.
5. **Cost reference unit and Q.** Non-thinking greedy as reference (proposed) or thinking-on; Q for amortisation. Trade-off: thinking-on makes everything look cheap; non-thinking makes thinking-mode arms fail any 1.5x ceiling.
6. **Models.** DR-05: M1 and M2 choices; whether Qwen3.5-9B enters (conflicts with DR-15 deferral of hybrid recurrent carriage).
7. **Bundle.** A, B, C, or a mix; all 11 do not fit.
8. **Reserve.** 20% to 30% for replication or none.
9. **Ownership of the benchmark build.** PROG-E0 owns D-GEN and F-EXEC core and RQ4-E0 adds RQ4 parts (proposed), or RQ4-E0 is merged into PROG-E0.
10. **Pre-registration timing.** Before E0 pilots; after pilots and before confirmation (proposed); per experiment.
11. **Classifier validation sample size.** 200 PI-labelled items per family (proposed) or smaller.
12. **Full-text reads before freezing.** Yuan, Guo, Goel, Jia & Mu, Xiong, Bai (dossier §16 item 16), and now Nguyen, Pham & Nguyen for B4.

---

## 13. References used

All from the RQ4 dossier bibliography unless marked "brief". Labels as carried; never upgraded.

- Kudo et al. 2412.01113, ABSTRACT. https://arxiv.org/abs/2412.01113
- Panda, Kadasi, Upperwal, Singh 2605.00817, ABSTRACT. https://arxiv.org/abs/2605.00817
- Wang & Sun, PI-LLM 2506.08184, ABSTRACT. https://arxiv.org/abs/2506.08184
- Guo et al. 2609.38866, ABSTRACT. https://arxiv.org/abs/2609.38866
- Huang et al. 2310.01798, FULL. https://arxiv.org/abs/2310.01798
- Tanyel & Ayvaz 2611.05033, FULL partial. https://arxiv.org/pdf/2611.05033
- Miller, Chughtai, Saunders 2407.08734, FULL. https://arxiv.org/html/2407.08734v1
- Vogels et al. 2510.13285, FULL summarised. https://arxiv.org/html/2510.13285v1
- Hase et al. 2301.04213, FULL. https://arxiv.org/abs/2301.04213
- McGrath et al. 2307.15771, ABSTRACT; Rushing & Nanda 2402.15390, ABSTRACT.
- Shalev Merin 2610.28498, ABSTRACT. https://arxiv.org/abs/2610.28498
- Prakash, Ren, Moritz, Assogba (CCA) 2512.16914, FULL. https://arxiv.org/abs/2512.16914v1
- Nur'aini et al. (CT-SFT) 2601.08146, FULL. https://arxiv.org/html/2601.08146
- Wu et al. AxBench 2501.17148, ABSTRACT. https://arxiv.org/abs/2501.17148
- Shenfeld, Pari, Agrawal (RL's Razor) 2509.04259, ABSTRACT. https://arxiv.org/abs/2509.04259
- Tyen et al. 2311.08516, ABSTRACT. https://arxiv.org/abs/2311.08516v3
- Dalton 2611.13552, ABSTRACT. https://arxiv.org/abs/2611.13552
- Zhang, Da, Lee et al. (GSM1k) 2405.00332, ABSTRACT. https://arxiv.org/abs/2405.00332v1
- Huang et al. MATH-Perturb 2502.06453, ABSTRACT. https://arxiv.org/abs/2502.06453
- Kazemi et al. BBEH 2502.19187, ABSTRACT. https://arxiv.org/abs/2502.19187
- Stojanovski et al. Reasoning Gym 2505.24760, ABSTRACT. https://arxiv.org/abs/2505.24760
- Markeeva et al. CLRS-Text 2406.04229, SECONDARY. https://arxiv.org/abs/2406.04229
- GSM-Symbolic (Mirzadeh et al.), Kim & Schuster entity tracking, IFEval, MMLU-Pro, tinyBenchmarks: UNVERIFIED (no links in notes).
- Nguyen, Pham & Nguyen, EMNLP 2026 (probe-guided prefix resampling): brief / decision register only; UNVERIFIED here; no link.
- CRUXEval, LiveCodeBench, REval, CICM dataset details: brief only; UNVERIFIED here.
