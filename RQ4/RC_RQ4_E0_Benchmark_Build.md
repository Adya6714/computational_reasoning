# RC Programme, RQ4-E0: Programme benchmark build and baseline sweep (Design document)

- **Date:** 1 December 2026
- **PI:** Adya Srivastava
- **Status:** Design for PI review. In the RQ4 registry by PI instruction (1 Dec 2026). Not approved to run; nothing frozen; no compute spent; no repository touched.
- **Skills:** Experimental Designer skill protocol followed (loaded by the coordinating session)
- **Short name:** Benchmark_Build. Dossier ID E0, direction D11.
- **References this protocol:** RC_RQ4_00_Common_Protocol (B, M, G, SE, S, R-common; split policy; compute accounting; oracle policy). Only additions and changes are written here.
- **Coordination:** PROG-E0 in the 29 Nov synthesis is shared benchmark infrastructure with RQ3 (per the brief). This document proposes that the benchmark is **built once**: PROG-E0 owns the D-GEN and F-EXEC core, RQ4-E0 owns the RQ4-specific additions (forced-prefix injection harness, outcome classifier extensions, B-common baseline sweep, compute logging). The exact PROG-E0 scope could not be read in this session (no Projects tool); the split of ownership below must be checked against it.

---

## 0. At a glance

- **Claim (descriptive, infrastructure):** the programme has a judge-free benchmark where every intermediate value is known, errors can be injected at step k (in the prompt and in the model's own written prefix) with computed downstream consequences, and each candidate model has reference curves for accuracy, propagation and recovery under unintervened and B-common baseline conditions.
- **Question:** do injected intermediate errors propagate measurably, and how does propagation depend on step position, length, channel and difficulty?
- **RQ4 link:** measurement layer for "can interventions improve reliability"; gives the targets (propagating errors) and the baselines that RQ4-E1 to E10 must beat.
- **Benchmark:** D-GEN families (assignment chains, Panda-style procedures, key-value updates, entity boxes, CLRS-style subset), F-EXEC in phase 2; anchors GSM-Symbolic and MATH-P-Hard.
- **Model class:** 7B to 9B instruction model in slot M1, thinking on and off where available; M0 for debugging; M2 optional.
- **Training:** no.
- **Estimated cost:** 3 to 8 A100-40GB hours, ₹250 to 670 (dossier §14.1 estimate, INFERENCE), before 30% to 100% overhead.
- **Biggest risk:** the step parser cannot align the model's free-form trace to generator steps, so forced-prefix injection only works on a biased subset of items.

---

## 1. The claim

E0 is infrastructure. It does not intervene on mechanisms, so it reaches **none** of L1 to L4. What it can license:

**If it succeeds**
- A validated measurement claim: "On D-GEN families, for model M1, injected wrong values at step k propagate to the final answer at rate P(k, L, channel), with CI, above the coincidence baseline; the clean-run accuracy and the B-common and SC baseline curves are X."
- A benchmark claim: "Ground truth is program-produced and double-checked by two independent executors; outcome labels are rule-produced and agree with PI hand labels at rate a."
- The reference curves and splits that every later RQ4 experiment uses for L1 requirements (held-out templates, OOD length bins, compute-matched baselines).

**If it fails**
- If injected errors in model-written prefixes do not propagate above the coincidence baseline in any family, the propagation-repair directions (D2, D13; RQ4-E2 and the text-vs-latent arms) lose their target on these tasks (dossier E0 falsification).
- If the parser or classifier cannot reach the PI-set agreement threshold, the injected-error variants cannot be used for rescue/break accounting and later experiments fall back to clean-run errors only.

**What it can never claim**
- Anything about mechanisms, causal sites or the effect of an intervention.
- That synthetic propagation curves describe natural reasoning (synthetic-to-natural gap, dossier D11).
- That injected-error recovery anatomy is a contribution in itself: DR-14 (per brief) rejects injected-only recovery anatomy as a contribution. E0 is positioned as infrastructure and control.

---

## 2. Scientific question, hypothesis, competing hypotheses

**Question:** in each candidate model, how do injected intermediate errors affect final answers as a function of step position k, chain length L, injection channel (prompt vs model-written prefix), thinking mode and item difficulty?

**Primary hypothesis (HYPOTHESIS, dossier H0a):** injected-error-at-step-k variants produce a measurable, length-dependent propagation curve in each candidate model.

| Hypothesis | Statement | Distinguishing prediction |
|---|---|---|
| H0a position and length | Propagation depends on k and L | Position and length terms explain substantial deviance in the GLMM after difficulty covariates |
| H0b difficulty dominates | Propagation is driven by task difficulty, not step position (Jia & Mu 2609.25366: 98.8% of explained deviance from difficulty, ABSTRACT) | Adding item difficulty removes most of the k effect; deviance share of k small |
| H0c late-step fragility | Late-step errors dominate (ASCoT 2508.05282, ABSTRACT) | Propagation rises with k/L; early errors are more often recovered |
| H0d channel asymmetry (HYPOTHESIS, new) | Errors in the model's own written prefix are recovered less often than the same errors presented in the prompt (a "self-correction blind spot"; Self-Correction Bench 2507.02778, SECONDARY, title only) | REC(prefix) < REC(prompt) at matched k, L |
| H0e silent recovery | Models often reach correct answers despite injected errors without verbalised correction (Phan et al. 2603.16331, ABSTRACT) | High REC with low rate of rule-detected explicit corrections |
| H0f no propagation (null) | Injected errors rarely change the final answer (model recomputes from the source) | PROP rate not above the coincidence baseline; REC near clean accuracy |

H0a, H0b, H0c are not mutually exclusive; the analysis estimates each term's share rather than picking a winner.

---

## 3. How it associates to RQ4

- **Which half:** primarily "can interventions improve reliability" (it defines targets and baselines); it also builds the held-out template and OOD length splits used for "do improvements generalize".
- **Mechanism intervened on:** none. It fixes where errors enter (step k, channel W written token vs prompt context) so that later experiments can intervene on read sites (RQ4-E2, E3), latent vs text channels (D13) and verification (RQ4-E6).
- **Dependencies**
  - RQ1: probe targets for every intermediate value (E0 caches activations on a subset so RQ1 probes can be trained on the same items).
  - RQ2: none.
  - RQ3: propagation curves by step and channel are RQ3 deliverables too (dossier §15.1: "High overlap with RQ3 infrastructure; build once"). E0 also logs natural first-error steps in clean runs for PROG-E2 (natural-error anatomy).
  - RQ4: feeds RQ4-E1, E2, E3, E5, E6, E7, E9 (benchmark, splits, baseline curves).
- **Conflicts with the 29 Nov register (per brief; not resolved)**
  - DR-14 rejects injected-only recovery anatomy as a contribution. Positioning: E0 is infrastructure; injected variants are tools, and E0 logs natural errors alongside so later claims do not rest on injected errors only.
  - DR-12 ties the Paper B arm to the PROG-E2 outcome. E0's natural-error logging should use the same first-error definition as PROG-E2; this needs checking against PROG-E2's spec.

---

## 4. Evidence base

| Finding | Label | Relevance |
|---|---|---|
| No benchmark combines verifiable latent intermediate states, natural-language problems, OOD/length splits, counterfactual pairs and per-step labels; no judge-free propagation and recovery benchmark confirmed | INFERENCE from benchmark notes (dossier §6) | The gap E0 fills |
| Panda et al.: accuracy 63% at 5 steps to 20% at 95 steps | ABSTRACT | Length dial and expected range |
| Kudo et al.: LLMs compute answers iteratively and faithfully during CoT in multi-step arithmetic | ABSTRACT | Basis for D-GEN assignment chains |
| PI-LLM: retrieval accuracy falls log-linearly with interference | ABSTRACT | Key-value update family |
| Phan et al.: injected errors often do not prevent correct answers, without verbalised correction | ABSTRACT | H0e; recovery may be silent |
| ASCoT: late-stage errors hurt more | ABSTRACT | H0c |
| Jia & Mu: propagation 16x higher from GSM8K to BBH arithmetic; 98.8% of deviance from difficulty | ABSTRACT | H0b; need difficulty covariate |
| Self-Correction Bench: self-correction blind spot | SECONDARY (title only); construction UNVERIFIED | H0d; closest benchmark lead |
| ProcBench: explicit procedures, per-step states | UNVERIFIED | Closest competing procedural suite |
| CLRS-Text: algorithm traces | SECONDARY | Algorithm family |

- **Closest competing work:** Panda et al. 2026, ProcBench, CLRS-Text, Self-Correction Bench (all at ABSTRACT or weaker).
- **Residual gap (INFERENCE):** the combination of program ground truth for every intermediate, injection into the model's own prefix, counterfactual pairs and template-level held-out splits, all judge-free.
- **Novelty risk:** medium. Self-Correction Bench and ProcBench were not read; either may already provide part of this. A Literature Scout pass on error-injection benchmarks before any benchmark-paper claim is recommended. E0's value to the programme does not depend on novelty.

---

## 5. Design overview

- **Estimands**
  - Clean accuracy `Acc(f, L, m)` for family f, length bin L, mode m (thinking on/off).
  - Propagation rate `PROP(f, L, k, c, m)` and recovery rate `REC(f, L, k, c, m)` for injection channel c.
  - Propagation excess `PE = PROP − CB`, where CB is the coincidence baseline (section 9).
  - Baseline curves: `Acc_TE(B)` for B-common prompting arms and SC at several k.
- **Unit of randomization:** generated item (seeded). Injection step k and wrong value are randomized within item by seed.
- **Unit of analysis:** item, clustered by template.

| Factor | Levels (Proposed; pilot may reduce) |
|---|---|
| Family f | assignment chain; Panda-style procedure; key-value update; entity boxes; CLRS-style subset (2 to 3 algorithms) |
| Length bin L | fitting bins (for example 4 to 8, 9 to 16 steps) and OOD bins (17 to 32, 33 to 64); exact bins per family from pilot |
| Injection step k | relative position bins: first, early, middle, late, last (k/L quintiles) |
| Channel c | none (clean); prompt (user turn shows partial worked solution with wrong step k); prefix (assistant turn: model's own trace with step k overwritten); synthetic prefix (assistant turn, canonical template trace with wrong step k) |
| Mode m | thinking off; thinking on (if model has toggle) |
| Wrapper | symbolic; natural-language wrapper (several templates) |
| Baseline arm | plain; restate; check-each-value; written-state scaffold; SC at k in {4, 8, 16} (proposal) |

| Comparison | Purpose |
|---|---|
| PROP(prefix) vs CB | Does injection propagate at all (falsification) |
| PROP across k bins, controlling difficulty | H0a vs H0b vs H0c |
| REC(prefix) vs REC(prompt) vs REC(synthetic prefix) | H0d; also separates "own style" from "assistant turn" |
| Thinking on vs off | Mode effect on propagation |
| Symbolic vs natural-language wrapper | Synthetic-to-natural sensitivity |
| B-common arms and SC vs plain | Reference curves for later experiments |

---

## 6. Benchmarks and ground truth

**Families (all generated; no LLM in generation or labelling)**

| Family | Generator basis | Value type | Dials |
|---|---|---|---|
| D-GEN assignment chain | Kudo et al. (`v = d`, `v = d ± v`, single-digit values, distractors) | integer | L, distance, fan-out, redundancy, width, depth, distractors |
| D-GEN procedure | Panda et al. procedures | integer | L, dependency structure |
| Key-value update | PI-LLM-style stream, own generator | integer per key | number of keys, updates per key |
| Entity boxes | Kim & Schuster style boxes and moves, own generator | set of entities | number of boxes, operations |
| CLRS-style subset | 2 to 3 algorithms re-implemented (for example insertion sort, binary search) with CLRS-Text-like trace format | arrays, indices | input size |
| F-EXEC (phase 2) | CRUXEval, LiveCodeBench execution split, REval | Python state | function length, loop count |

**Ground truth**
- Every item is a canonical program (list of steps, each with operator, inputs, output variable, value). Executor A interprets the program; executor B is an independently written implementation (for example compiling to Python source and executing in a sandbox). Proposed: check **all** items (cheap); any disagreement blocks the release of that generator version.
- For injected items, the downstream values are recomputed under the injected value to give `a_prop`, the answer a model would give if it propagated the error faithfully. The clean answer `a_clean` is kept.
- For counterfactual pairs, both members are executed independently.
- F-EXEC: `sys.settrace` tracer plus a second tracer (AST instrumentation), compared on every item.

**Splits** (Common Protocol §4.5): discovery, dev, confirmation (fresh seeds at run time), held-out templates, OOD length bins, external anchors.

**Leakage and contamination**
- Template-level splits; counterfactual partners and injected variants stay with their base item.
- Names and values re-drawn per item; deduplicate by canonical hash.
- F-EXEC: date split for LiveCodeBench; input re-sampling for CRUXEval; identifier renaming controls.
- External anchors (GSM-Symbolic, MATH-P-Hard) are only evaluated, never used for selection.

**Item counts (ranges; pilot fixes them)**
- Pilot: 50 to 100 items per (family x length bin x channel) cell on M0 and M1 thinking-off, to estimate accuracy, parser success and PROP variance.
- Main: sized so that each PROP and REC estimate has a CI half-width the PI accepts (section 13). Expect a few hundred items per cell for the main families and fewer for CLRS-style and F-EXEC.
- External anchors: GSM-Symbolic subset sized by budget; MATH-P-Hard all 279 (underpowered for small effects).

---

## 7. Controls and baselines

| Control or baseline | Rules out |
|---|---|
| Coincidence baseline CB: rate at which the clean run outputs `a_prop` | "Propagation" that is just the model's ordinary wrong answer coinciding with `a_prop` |
| Clean run on the same items | Recovery rate confused with clean accuracy |
| Synthetic-prefix channel (canonical style, assistant turn) | Channel effect being a style mismatch between the model's own text and the injected text |
| Prompt channel with the same wrong value at the same k | Separates "who wrote it" from "what was written" |
| Correct-value forced prefix (no injection, same truncation point) | Forced-prefix procedure itself changes accuracy (truncation, re-encoding artefact) |
| Neutral-edit prefix (change a non-value token at step k) | Any edit to the prefix disrupts the model |
| Counterfactual partner | Model output insensitive to the operand (shortcut or memorized answer) |
| B-common prompting arms and SC (Common Protocol §3.1) | Provide the reference curves later fixes must beat; no claim here |
| Difficulty covariate (clean pass rate over samples; structural features) | H0b: position effect is a difficulty effect |

---

## 8. Interventions and implementation

E0 has no mechanistic interventions. The "interventions" are input manipulations:

**Prompt-channel injection**
- User turn contains the problem plus a partial worked solution for steps 1 to k, with step k's value wrong, then "Continue from here." Template per family; several wording variants (held-out variants reserved).

**Forced model-written prefix injection (main channel)**
1. Generate the model's clean greedy trace with the family's natural prompt (thinking on and off separately).
2. Rule-based step parser aligns written values to generator steps (expects `name = value` style lines for D-GEN; family-specific patterns otherwise).
3. If step k is aligned, replace its written value with the injected wrong value, truncate the trace right after that value and the line break, and resume generation from that prefix in the assistant turn, inside the thinking block if thinking is on. The chat template, special tokens and thinking tags are taken from the model's tokenizer config and checked in the compatibility gate.
4. If step k cannot be aligned, the item is excluded for that k and the exclusion is logged with reason. Exclusion rates are reported per cell, and the analysis checks whether excluded items differ in clean accuracy (selection-bias check).

**Synthetic-prefix injection**
- Same as above but the prefix is a canonical, template-written trace (not the model's own text), placed in the assistant turn.

**Wrong-value sampler and collision rule (PROPOSAL)**
An injected value v' at step k for true value v is valid only if all of the following hold:
1. v' ≠ v, and v' is within the family's legal value range (for example single-digit for Kudo-style chains, or the range the generator config allows).
2. The recomputed final answer differs: `a_prop ≠ a_clean`. Items where the error is masked downstream (for example multiplied by zero, overwritten before read) are kept in a separate "masked by construction" stratum, never counted as recoveries.
3. v' does not equal any other live variable's value at step k (so a "propagated" answer cannot be explained by copying a different variable), and `a_prop` does not equal any other intermediate value in the chain.
4. v' is not the value produced by a common systematic slip that the model makes in clean runs on that template (estimated on discovery), unless the experiment explicitly asks for "plausible" errors; plausible vs random errors are a recorded factor (PROPOSAL, PI decision).
5. For counterfactual pairs: the changed operand must change the targeted intermediate and the final answer; partners whose final answers coincide are regenerated.
If no valid v' exists after a bounded number of draws, the (item, k) cell is skipped and logged.

**Natural-language wrappers**
- Human-written templates (PI or collaborator), stored with template IDs; programmatic slot filling for names and values; several surface variants per template; a subset of templates reserved as held-out. No LLM paraphrasing.

**Counterfactual pairs**
- Change one operand at step j, recompute everything downstream with both executors, keep the pair together in one split.

**Activation caching for RQ1 (subset only)**
- For a fixed subset of clean and injected items, cache residual-stream activations at the token positions of every written intermediate value using plain HF hooks. Feeds RQ1 probes and later RQ4 probe-based arms. Not analysed in E0 beyond a sanity check.

---

## 9. Measurements

Let item i have clean answer `a_clean`, propagated answer `a_prop`, and model final answer `ŷ` (rule-extracted).

- **Outcome classifier (rule-based, PROPOSAL)**
  - `REC` if `ŷ = a_clean`.
  - `PROP` if `ŷ = a_prop`.
  - `OTHER` if parseable and neither.
  - `UNPARSE` if no answer is extracted within the budget.
  - Collision rule guarantees `a_prop ≠ a_clean`, so classes are disjoint.
- **Explicit vs silent recovery (rule-based):** a recovery is "explicit" if, after the injected step, the trace re-states step k's variable with the correct value or contains a correction marker from a fixed lexicon (for example "wait", "actually", "mistake") within a window after step k; otherwise "silent". Lexicon fixed before confirmation; validated on PI-labelled samples.
- **Rates:** `PROP(cell) = #PROP / N_valid`, `REC(cell) = #REC / N_valid`, with cluster-bootstrap CIs.
- **Coincidence baseline:** `CB(cell) = Pr(ŷ_clean = a_prop)` on the same items; propagation excess `PE = PROP − CB`.
- **Recovery split by clean outcome:** `REC | clean correct` and `REC | clean wrong` reported separately.
- **Forced-prefix artefact:** `Acc(correct-value forced prefix) − Acc(clean)`; must be within a PI-set tolerance before prefix results are interpreted.
- **Counterfactual sensitivity:** fraction of pairs where both members are answered correctly; fraction where the output does not change although ground truth does (insensitivity).
- **Natural first-error step:** in clean runs, the first aligned step whose written value differs from ground truth (for PROG-E2 and RQ3).
- **Parser and classifier quality:** alignment success rate per cell; agreement with PI hand labels (Cohen's kappa and raw agreement).
- **Baseline curves:** `Acc_TE(B)` for each B-common prompting arm and SC k in {4, 8, 16}; pass@1(B) per arm; TE per Common Protocol §7.
- **Cost logging:** generated tokens, prefill tokens, wall-clock, GPU-hours per run.

---

## 10. Analysis plan

- **Primary outcome:** `PE` for the model-written prefix channel, per family, pooled over k and L, with item-clustered bootstrap CI. Pre-registered falsification contrast: `PE > 0` in at least one family (H0f vs H0a family).
- **Secondary**
  - Position vs difficulty: mixed-effects logistic model `PROP ~ (k/L) + L + channel + mode + wrapper + difficulty + (1 | template) + (1 | item)`; report the deviance share of the position terms with and without the difficulty covariate (Jia & Mu-style comparison). H0b is favoured if the position share drops below a PI-set fraction once difficulty enters.
  - H0c: slope of PROP on k/L; late vs early contrast.
  - H0d: paired contrast REC(prefix) − REC(prompt) at matched (item, k), and REC(prefix) − REC(synthetic prefix).
  - H0e: share of recoveries that are silent.
  - Thinking on vs off and symbolic vs natural wrapper contrasts.
  - Baseline reference curves (descriptive; no claim).
- **Multiple comparisons:** the primary family-level PE tests are Holm-corrected across families; all other contrasts are exploratory with BH-FDR and labelled exploratory.
- **TOST:** for H0f-type null statements ("no propagation in family f"), TOST on PE against a PI-set margin.
- **Robustness:** random vs plausible wrong values; exclusion-bias check for unaligned items; second wrapper set; second decoding temperature for SC curves; M2 if run.
- **Figures:** PROP and REC vs k/L per family and channel; accuracy vs L (clean) with OOD bins marked; REC by channel paired plot; accuracy-vs-TE curves for baseline arms; classifier confusion matrix vs PI labels.

---

## 11. What we have to build (PROPOSAL; paths to be reconciled with the reasoning-computation repo and the PROG-E0 spec)

**Owned by PROG-E0 if agreed (shared with RQ1 and RQ3): `rc/bench/`**
- `dgen/core/program.py`: canonical step IR (`Step(op, inputs, out_var, value)`), serialization, canonical hash.
- `dgen/core/executor_a.py`: direct interpreter.
- `dgen/core/executor_b.py`: independent implementation (source compilation in a sandbox); `crosscheck.py` runs both on all items.
- `dgen/generators/assign_chain.py` (Kudo-style; dials), `procedure.py` (Panda-style), `kv_update.py` (PI-LLM-style), `entity_boxes.py`, `clrs_subset.py`.
- `dgen/nl/templates/` (human-written Jinja templates with template IDs and held-out flags), `dgen/nl/render.py`, `dgen/nl/names.py` (name and value re-drawing).
- `dgen/cf/counterfactual.py`: one-operand change, downstream recompute, pair validation.
- `dgen/split/splitter.py`: template-level splits, length bins, manifest writer with SHA-256.
- `fexec/trace_a.py` (`sys.settrace`), `fexec/trace_b.py` (AST instrumentation), `fexec/resample_inputs.py`, `fexec/rename.py`, `fexec/loaders/` (CRUXEval, LiveCodeBench date split, REval).
- `external/` loaders for GSM-Symbolic and MATH-P-Hard (licences and availability UNVERIFIED).
- `tests/`: property tests (executors agree; collision invariants; split disjointness; canonical trace round-trips through the parser; counterfactual partners differ in answer).

**Owned by RQ4-E0: `rc/rq4/e0/`**
- `inject/wrong_value.py`: sampler with the collision rule; random vs plausible modes.
- `inject/recompute.py`: `a_prop` under injected value, masked-by-construction flag.
- `inject/prompt_channel.py`: partial-solution user-turn builder.
- `inject/prefix_channel.py`: clean trace -> parse -> overwrite -> truncate -> resume; thinking-block aware.
- `inject/synthetic_prefix.py`: canonical-style assistant-turn prefix.
- `parse/step_parser.py`: per-family alignment of written values to steps; alignment report.
- `parse/answer_extract.py`: final-answer regex per family and format.
- `classify/outcome.py`: REC / PROP / OTHER / UNPARSE; `classify/correction_detect.py`: explicit vs silent; lexicon file.
- `classify/validation/`: PI labelling sheet export and agreement scripts (human labels only).
- `harness/gen_vllm.py`: hook-free batched generation for clean runs and SC.
- `harness/gen_hf_prefix.py`: forced-prefix continuation in HF (used if vLLM prefix continuation fails the gate).
- `harness/cache_acts.py`: activation caching at value-token positions for the RQ1 subset.
- `sweep/configs/*.yaml`: family x L x k x channel x mode x arm grids; pilot and main configs.
- `analysis/rates.py`, `analysis/coincidence.py`, `analysis/glmm_position_difficulty.py`, `analysis/channel_contrast.py`, `analysis/baseline_curves.py`, `analysis/figures.py`.
- Reused from `rc/rq4/common/`: TE counter, B-common prompts and SC, cluster bootstrap, GLMM, TOST, run manifest, compatibility gate.

**LLM use in the build:** allowed only as a bug-finder on generator and parser code; never to write templates that become labels, never to label or judge.

---

## 12. Tools and models

- **Libraries:** vLLM for clean and SC generation; HF plus plain PyTorch hooks for forced-prefix continuation if needed and for activation caching; numpy/scipy, statsmodels or lme4 for analysis. nnsight and pyvene are not needed in E0.
- **Model notes**
  - Qwen3-8B: thinking toggle gives both modes; thinking traces are long, so thinking-on sweeps dominate cost and parser alignment may be harder inside long thinking text.
  - Qwen3.5-9B: hybrid architecture; activation caching at value positions captures attention-layer residuals by standard hooks, but recurrent state needs custom hooks (only relevant for the RQ1 cache).
  - Llama-3.1-8B-Instruct: no thinking toggle; only thinking-off cells.
  - Olmo 3 7B Think: digit tokenization differs from Qwen (brief); `step_parser` and value-token span extraction must be per-tokenizer.
  - M0 (Qwen3-4B or 1.7B): whole-pipeline pilot first.
- **Forced-prefix detail (ASSUMPTION to verify in the gate):** whether vLLM continues an assistant turn from a raw prefix identically to HF for each chat template. If not, prefix runs use HF (slower; budget accordingly).

---

## 13. Power, feasibility and compute

**Sensitivity (INFERENCE, simple binomial arithmetic, ignoring template clustering, which widens intervals):**

| Items per cell | 95% CI half-width at p = 0.5 | at p = 0.2 |
|---|---|---|
| 100 | about ±9.8 points | about ±7.8 |
| 200 | about ±6.9 | about ±5.5 |
| 400 | about ±4.9 | about ±3.9 |

- Paired channel contrasts (H0d) follow the Common Protocol power guide (INFERENCE: about 160 items for a 10-point paired difference at 20% discordance; about 630 for 5 points). Pilots replace these numbers.
- The full factorial is too large to run at main-n everywhere. Proposal: main-n on the assignment-chain and procedure families, thinking off, all channels; reduced n for thinking on, entity boxes, CLRS-style and F-EXEC.

**Compute (dossier §14.1 estimate, INFERENCE):** 3 to 8 A100-40GB GPU-hours, ₹250 to 670. Generation of items is CPU work. Main cost drivers: thinking-on runs and SC curves. Add 30% to 100% for debugging and idle, and 50% to 100% of the inference cost if M2 is run.

**Portfolio context:** all 11 RQ4 experiments together are estimated at ₹8,000 to ₹19,300 (dossier §14) and do not all fit the about ₹10,000 budget. E0 is in every bundle (A, B, C) and is the cheapest item.

**Storage (INFERENCE, ASSUMPTION on model dimensions to be checked from configs):** caching one bf16 residual vector of width about 4,096 at about 36 layers is about 0.3 MB per token position; about 20 value positions per item gives about 6 MB per item, so about 6 GB per 1,000 cached items. Generated text and manifests are small.

**Pilot needed:** yes. M0 pipeline pilot, then M1 pilot at 50 to 100 items per cell, before sizing the main sweep.

---

## 14. Falsification criteria and decision gates

**Preconditions (all must pass before main sweep)**
1. Compatibility gate passed for the model (Common Protocol §5), including forced-prefix continuation.
2. Executors A and B agree on 100% of generated items for each released generator version.
3. Split manifest checksummed; disjointness tests pass.
4. Outcome classifier and correction detector agree with PI labels at or above a PI-set threshold.
5. Forced-prefix artefact (correct-value prefix vs clean) within a PI-set tolerance.
6. Step-parser alignment rate above a PI-set floor per family (or the family is dropped from the prefix channel).

**Outcomes**
- **Support (H0a family):** PE > 0 with CI excluding 0 for the prefix channel in at least one family, and position terms keep a non-trivial deviance share after difficulty.
- **Contradict:** TOST shows PE equivalent to 0 in every family (propagation-repair directions lose their target on these tasks; report and reconsider D2, D13).
- **Difficulty-dominated (H0b):** PE > 0 but position share collapses with difficulty; later experiments stratify by difficulty, not by k.
- **Inconclusive:** CIs too wide; extend n within the E0 budget or accept wider intervals by PI decision.

**Decision gate for downstream experiments:** RQ4-E2 and the D13 arms proceed only on families with PE > 0. RQ4-E7 uses the E0 baseline curves as its generic-arm reference.

---

## 15. Reproducibility checklist

- [ ] Generator code, templates and seeds released; generator version tags.
- [ ] Split manifests with SHA-256 checksums; manifest hash in every run record.
- [ ] Executor A/B crosscheck logs.
- [ ] Model revision hashes; library lock file; decoding settings (temperature, top-p, max tokens, thinking flag).
- [ ] Chat templates and forced-prefix construction logged per item (prefix text and token IDs).
- [ ] Parser, classifier and lexicon versions; PI labelling sheets and agreement statistics.
- [ ] TE log per item (generated, prefill, passes); GPU-hours and ₹ per run.
- [ ] Fresh confirmation seeds drawn at run time and recorded.
- [ ] Independent re-run of the primary PE estimate on fresh seeds before it is called confirmed.

---

## 16. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Step parser fails on free-form traces | Biased forced-prefix subset | Structured-output wrapper variant; report exclusion bias; synthetic-prefix channel as fallback |
| Forced-prefix artefact | Channel contrasts confounded | Correct-value prefix control; HF path if vLLM continuation differs |
| Synthetic-to-natural gap | Curves do not transfer to word problems | Natural-language wrappers; GSM-Symbolic and MATH-P-Hard anchors |
| Ceiling or floor accuracy in some bins | No room for PE or REC | Pilot-chosen length bins per model |
| Overlap with PROG-E0 | Duplicate builds, inconsistent definitions | Single ownership decision (section 17); shared definitions file |
| DR-14 positioning | Injected-error work read as a rejected contribution | Frame as infrastructure; log natural errors in parallel |
| Self-Correction Bench or ProcBench already covers this | Lower novelty of any benchmark paper | Literature Scout pass before any benchmark claim |
| Thinking-on cost overrun | Budget | Reduced n for thinking-on cells |

---

## 17. Open decisions for the PI

1. **Ownership with PROG-E0.** (a) PROG-E0 owns core, RQ4-E0 owns RQ4 additions (proposed); (b) merge RQ4-E0 fully into PROG-E0; (c) separate builds. Trade-off: one build and one definition set vs independence of RQ3 and RQ4 timelines.
2. **Families in the first release.** All five plus F-EXEC; D-GEN two families first (proposed); add PI-LLM-style and entity boxes later. Trade-off: breadth vs time to first baselines.
3. **Random vs plausible injected errors.** Random only; plausible only; both as a factor. Trade-off: cleanliness vs realism.
4. **Structured-output wrapper.** Allow a "write each step as name = value" instruction (raises parser success, changes behaviour) or natural traces only. Trade-off: measurability vs ecological validity.
5. **Thinking mode coverage.** Both modes everywhere; thinking on only on a subset (proposed); one mode. Trade-off: cost vs completeness.
6. **Classifier agreement threshold and labelling sample.** For example kappa at least 0.9 on 200 items per family (proposal). Trade-off: PI labelling time vs confidence.
7. **Item counts per cell.** Set from pilot to a target CI half-width (for example ±5 points) or fixed a priori.
8. **M2 in E0.** Run baseline curves on M2 now or defer until a fix reaches L2. Trade-off: early reference curves vs budget.
9. **External anchors.** GSM-Symbolic and MATH-P-Hard (proposed); add BBEH subsets. Trade-off: cost vs anchor breadth.

---

## 18. References used

- Kudo et al. 2412.01113, ABSTRACT. https://arxiv.org/abs/2412.01113
- Panda, Kadasi, Upperwal, Singh 2605.00817, ABSTRACT. https://arxiv.org/abs/2605.00817
- Wang & Sun, PI-LLM 2506.08184, ABSTRACT. https://arxiv.org/abs/2506.08184
- Phan et al. 2603.16331, ABSTRACT. https://arxiv.org/abs/2603.16331
- Zhang et al., ASCoT 2508.05282, ABSTRACT. https://arxiv.org/abs/2508.05282
- Jia & Mu 2609.25366, ABSTRACT. https://arxiv.org/abs/2609.25366
- Self-Correction Bench 2507.02778, SECONDARY (title only). https://arxiv.org/html/2507.02778v2
- Markeeva et al., CLRS-Text 2406.04229, SECONDARY. https://arxiv.org/abs/2406.04229
- Fujisawa et al., ProcBench 2410.03117, UNVERIFIED (no link in notes).
- Kim & Schuster, Entity Tracking (ACL 2023), UNVERIFIED (no link in notes).
- Tang et al. 2605.30233, ABSTRACT. https://arxiv.org/abs/2605.30233
- Huang et al., MATH-Perturb 2502.06453, ABSTRACT. https://arxiv.org/abs/2502.06453
- Mirzadeh et al., GSM-Symbolic 2410.05229, UNVERIFIED (no link in notes).
- Zhang, Da, Lee et al., GSM1k 2405.00332, ABSTRACT. https://arxiv.org/abs/2405.00332v1
- CRUXEval, LiveCodeBench, REval: brief only; UNVERIFIED here.
- RQ4 dossier (27 Nov 2026) sections 6, 11 (D11, D13), 13.0, 13 E0, 14, 15.1, 16; RC_RQ4_00_Common_Protocol (1 Dec 2026).
