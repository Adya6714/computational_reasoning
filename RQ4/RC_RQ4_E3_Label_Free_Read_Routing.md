# RC Programme, RQ4-E3: Label-free read routing (W vs S vs P) with a Guo et al. replication (Design document)

- **Date:** 1 December 2026
- **PI:** Adya Srivastava
- **Status:** Design for PI review. In the RQ4 registry by PI instruction (1 Dec 2026). Not approved to run; nothing frozen; no compute spent; no repository touched.
- **Skills:** Experimental Designer skill protocol followed (loaded by the coordinating session)
- **Sources used:** RQ4 dossier (27 Nov 2026) sections 3.3, 3.4, 7, 9, 11 (D3, D12), 12, 13.0, 13 (E3), 14, 15, 16; RQ4 research notes closest_work_novelty.md [CW], inference_time_and_verification.md [IV], methodology_causal_validity.md [MC]; the 1 Dec shared brief. The Projects tool was not available in this session, so the 29 Nov decision register and the RQ1 design document were not read directly; everything about them comes from the brief.

---

## 0. At a glance

- **Claim (if it succeeds):** when a model has written a wrong intermediate value (W), a label-free rule that redirects attention at identified read heads away from W and toward the source (S) recovers a stated share of the per-input oracle redirection gain, beats random-position and suppression-only controls and compute-matched sampling, and preserves correct answers, including where the old value is the right answer.
- **Question:** after a wrong or outdated value is present, which source does the model read (its own written token W, the original source S, or the latent channel P), and can attention be redirected to the right source without per-input labels?
- **RQ4 link:** first half (improve reliability by intervening on read selection), with indirect-query, multi-hop and second-family tests for the second half.
- **Benchmarks:** Step 1 on CICM (Guo et al. 2609.38866) and D-GEN reassignment items; Steps 2 and 3 on D-GEN injected-W and natural-W items, PI-LLM, entity tracking, and F-EXEC loop-updated variables.
- **Model class:** a plain-attention 7B to 9B model is strongly preferred (DR-05 open); hybrid Qwen3.5-9B only with the limitation in §12.
- **Training:** no LM training; Step 3 trains a small gate (logistic or tiny MLP) on a training split.
- **Estimated cost:** 6 to 12 A100-40GB GPU-hours, about ₹500 to ₹1,010 (dossier §14, estimate), before overhead.
- **Biggest risk:** Step 1 fails to replicate (then this line stops); or label-free rules work only through external parsing (tool use) or through distractor suppression, not routing.

---

## 1. The claim

Levels from the dossier's proposed 4-level standard (§7.2, HYPOTHESIS, not frozen).

**If it succeeds:**

| Level | What RQ4-E3 could claim | Requirements |
|---|---|---|
| L1 | Label-free redirection raises accuracy on held-out items with wrong W | Paired rescue/break; pass@1 at fixed tokens |
| L2 | The gain depends on redirecting to S at identified read heads: it beats redirection to a random earlier position, redirection in non-identified heads, and suppression-only | Controls in §7 |
| L3 | Attention mass shifts from W to S at the read heads as intended; the value probe at the read position flips to the S value; the gain disappears when the redirected heads are ablated; read heads localized independently (RQ2 path patching) of the redirection itself | Mediation; probe; attention measurements |
| L4 | L3 holds on indirect queries, multi-hop reads, held-out templates and a second family, at matched compute vs SC and Nguyen-style resampling | G-common; DR-13 |

- **Contribution claim (positioned for DR-14):** label-free routing on the model's **own wrong written values** (W), plus the W/S/P attribution of where the error is read from. The staleness mechanism itself is not the contribution.
- The Guo et al. replication (Step 1) is a **positive control and gate**: it shows the redirection machinery works in our harness before testing new rules.

**If it fails, it licenses:**

- If Step 1 fails: a documented replication failure of a training-free redirection result under controlled conditions (dossier D12 value), and the line stops.
- If Step 1 passes and Step 2 fails: "the redirection gain needs per-input targeting; label-free rules recover less than X% of it" (TOST), which bounds the deployability of read-routing fixes.
- If errors persist when attention is redirected: the error sits in P (latent carry), which points to RQ4-E2-style latent repair and informs RQ2.
- If suppression-only matches redirection: the effect is interference relief (RQ4-E9 territory), not routing.

**It can never claim:**

- A new staleness mechanism (DR-14; Guo et al. already report attention drift, ABSTRACT).
- That a string-match rule is model-internal: it is external structure (a parser) and is reported as partial tool use (dossier D3).
- Anything about recurrent-state routing in hybrid models (DR-15 defers it).

---

## 2. The scientific question, hypothesis, competing hypotheses

**Question.** After a wrong written value W is present, does the failure come from attention reading W, from the latent stream P already carrying the wrong value, or from failing to read S; and can attention at read heads be redirected to the right source without labels?

**Primary hypothesis H3 (HYPOTHESIS, dossier E3):** after an injected or natural wrong written value, errors come mainly from attention reading W; label-free redirection to S raises accuracy.

| Hypothesis | Prediction | Distinguishing measurement |
|---|---|---|
| H3 routing through W | Read heads put high mass on W on failing items; redirection to S rescues; probe at read position flips to S value | Attention mass W vs S; rescue under redirection; probe |
| H3-alt-a latent carry (P) | Redirection changes attention but errors persist; probe at read position still shows wrong value from earlier positions | Rescue low despite attention shift; P probe unchanged; latent patch (RQ4-E2) rescues |
| H3-alt-b interference relief | Suppression-only (reduce attention to distractors, no boost to S) gives the same gain | Suppression-only control |
| H3-alt-c oracle dependence | Per-input oracle redirection works; label-free rules recover little | Oracle-gain retention |
| H3-alt-d parser effect | String-match rules win, probe-gated and learned-gate rules do not | Rule family contrast; report as tool use |
| H3-alt-e parallel aggregation (Tang et al.) | No identifiable per-step read; only final-query-token attention matters | Head localization across positions |
| H3-alt-f harm on legitimate old values | Rules break items where the old value is the correct answer | Built-in harm test items |

---

## 3. How it associates to RQ4

- **RQ4 (fixed wording):** "Can interventions on the underlying computational mechanisms improve reasoning reliability, and do these improvements generalize?"
- **Which half:** both. Steps 1 and 2 address "can interventions improve reliability"; indirect queries, multi-hop reads and the second family address "do improvements generalize".
- **Mechanism intervened on:** attention selection at read sites (which stored position is read), as opposed to the stored value (dossier D3; [CW] INFERENCE that selection-level edits work where value steering fails).

**Dependencies:**

| On | Needed | If missing |
|---|---|---|
| RQ1 | Staleness after reassignment; value format (pointer-like formats make E3 the primary repair route) | Use D-GEN pilot to characterise staleness |
| RQ2 | Read heads (path patching) and W vs S vs P routing | Localize on discovery split by activation patching; L3 weakened (not independent) |
| RQ3 | Direction 1 channel attribution; natural-W error items | Use RQ4-E0 injected-W items |
| RQ4-E0 / PROG-E0 | D-GEN reassignment and injected-W variants; compatibility gate | Cannot start |
| RQ4-E1 | If RQ1/E1 find pointer-like values, E3 becomes the main repair route | n/a |
| RQ4-E2 | The latent-only repair arm separates H3 from H3-alt-a | Run a minimal latent patch inside E3 |
| RQ4-E9 | Suppression-only control overlaps E9's interference-relief edit | Share code |

**Conflicts with the 29 Nov decision register (from the brief; not resolved here):**

- **DR-14** rejects "stale-binding mechanism (Guo et al.)" as a contribution. E3 positions Step 1 as a **replication gate and positive control** only. The contribution is label-free routing on the model's own wrong written values (W) and the W/S/P attribution. If the PI prefers, Step 1 can be shrunk to the minimum needed to show the harness reproduces the effect (Open decision 1).
- **DR-15** defers hybrid recurrent carriage. With Qwen3.5-9B, E3 can only redirect in attention layers; routing through Gated DeltaNet state is out of scope.
- **DR-13:** E3 reports pass@1 at fixed tokens, compute-matched SC/BoN, Nguyen-style probe-guided prefix resampling, mediation, OOD and rescue/break.
- **DR-12:** E3 is a candidate Paper B arm only if the pre-declared PROG-E2 rule selects a routing arm; PI to decide how E3 sits under that rule.

---

## 4. Evidence base

- Stale binding: probes recover the updated value while the model outputs the old one; component tests in Qwen and Pythia point to "attention drift"; training-free redirection corrects most old-value errors across families when the current value is requested directly, preserving nearly all correct answers; needs per-input adjustment; no numbers in abstract (Guo et al. 2609.38866, ABSTRACT; abstract re-checked 27 Nov per dossier header).
- Back attention (lower layers attend to higher-layer states) improves four LLMs on five multi-hop datasets (Yu, Belinkov & Ananiadou 2502.10835, ABSTRACT).
- Compact attention-head rebinding circuit in Gemma and Llama; no repair experiment (Oh & Demberg 2606.08644, ABSTRACT).
- Second-hop use moderate and contextual; the read step is the weak link (Yang et al. 2402.16837, ABSTRACT).
- No incremental state update; parallel aggregation at the last token; fragile suppression tag; nullifying it "partially" helps (Tang et al. 2605.30233, ABSTRACT).
- Suppressing stimulus content "improves performance" on working-memory interference (Xiong et al. 2604.09670, ABSTRACT).
- PI-LLM: retrieval falls log-linearly toward zero with interference; prompt mitigations had limited success (Wang & Sun 2506.08184, ABSTRACT).
- Competing explanations for Guo's success (dossier §9.2, INFERENCE): oracle effect from knowing the current position; direct requests make the read site trivial; consistent with "selection, not value, is the bottleneck".

**Closest competing work:** Guo et al. 2026; Yu et al. 2025; Oh & Demberg 2026 (all ABSTRACT).

**Residual gap (INFERENCE, dossier §12):** label-free targeting; reads of the model's own wrong token (W) vs source (S); indirect queries.

**Novelty risk:** High for staleness; Medium beyond (dossier §12). Guo et al. already have training-free redirection that preserves correct answers. Only label-free targeting and the W/S/P split are open. A full read of Guo et al. (and their code, availability not checked) is a precondition.

---

## 5. Design overview

**Primary estimand (PROPOSAL):** oracle-gain retention of the best pre-registered label-free rule R* on held-out W-error items:

ρ = (acc_R* − acc_base) / (acc_oracle − acc_base),

with the accompanying contrast acc_R* − acc_random-position (must be > 0). Rescue and break reported separately.

**Unit of randomization:** item; all conditions applied to every item (paired).

**Unit of analysis:** item; head-level attention measures nested in item.

**Three steps (sequential, gated):**

| Step | Content | Gate to next step |
|---|---|---|
| Step 1 | Replicate Guo et al. per-input redirection on stale-binding items (positive control) | Replication criterion met (§14) |
| Step 2 | Label-free rules R1 to R4 on W-error items; W/S/P attribution | Best rule within a PI-set distance of oracle, or clearly above random, to justify Step 3 |
| Step 3 | Small learned gate trained on a training split | n/a |

**Factors (Steps 2 and 3):**

| Factor | Levels |
|---|---|
| Routing condition | none; oracle per-input; R1 latest-assignment; R2 S-over-W on string conflict; R3 probe-gated W suppression with S boost; R4 unconditional W down-weighting; learned gate (Step 3) |
| Item class | injected-W (prompt / forced prefix); natural-W; stale-binding; legitimate-old-value (harm test); correct items |
| Value type | copy-type intermediate (S holds the value); computed-type (S holds operands) |
| Query type | direct; indirect; multi-hop |
| Task | D-GEN; PI-LLM; entity tracking; F-EXEC loop variables |
| Strength | sweep on discovery; fixed per rule for test |

**Main comparisons:**

| # | Comparison | Purpose |
|---|---|---|
| P1 (primary) | R* vs oracle (ρ) and R* vs random-position | H3-alt-c; L2 |
| S1 | R* vs suppression-only | H3-alt-b |
| S2 | R* vs non-identified heads | Head specificity |
| S3 | Rule families: string-match (R1, R2) vs model-internal (R3, gate) | H3-alt-d |
| S4 | W/S/P attribution: attention redirect vs latent patch vs text fix on the same items | H3 vs H3-alt-a |
| S5 | R* vs SC, BoN and Nguyen-style resampling at matched compute | DR-13 |
| S6 | Harm test items | H3-alt-f |
| S7 | Indirect, multi-hop, held-out templates, second family | L4 |

---

## 6. Benchmarks and ground truth

**Suites:**

- **CICM (Guo et al. 2609.38866)** for Step 1 staleness (brief; details UNVERIFIED; release status not checked). If unavailable, D-GEN reassignment items stand in, with that substitution reported.
- **D-GEN:** reassignment chains; injected wrong written value at step k in the prompt or in a forced model-written prefix (Direction 1 W channel); copy-type (v = d) and computed-type (v = d ± v) intermediates; distractors; write-to-read distance dial. Executor ground truth plus second implementation.
- **PI-LLM (2506.08184):** key-value updates under proactive interference (ABSTRACT; details UNVERIFIED).
- **Entity tracking boxes** (Kim & Schuster 2305.02363, UNVERIFIED; Tang et al. code per brief).
- **F-EXEC:** variables updated in loops (a natural staleness case); ground truth by sys.settrace plus second tracer.
- No LLM labels or judges anything.

**Definitions of W, S, P on these tasks:**

- **W:** token span where the model itself wrote the value of variable x (in its trace or forced prefix).
- **S:** token span in the prompt that defines x (copy-type: the literal value; computed-type: the operand definitions).
- **P:** the latent value of x in the residual stream at the read position, measured by a value probe (not a token position).

**Harm-test items:** queries where the old value is correct ("what was x before it was reassigned?", "value of x after line 3" in F-EXEC). Built by the generator so ground truth is exact.

**Splits (PROPOSAL):** discovery (head localization, strengths, gate training data, probe fitting); confirmation; held-out test; held-out templates; indirect and multi-hop query types held out from discovery; second family. Fresh generator seed for test.

**Leakage prevention:** rules use only the test item's context and model internals; oracle redirection is a labelled reference arm; the gate is trained on discovery items only, with templates disjoint from test.

**Item counts:** ranges set by pilot (§13).

---

## 7. Controls and baselines

| Control or baseline | Alternative explanation it rules out |
|---|---|
| Per-input oracle redirection (Step 1 style) | Calibrates the ceiling; not a contribution |
| Redirection to a random earlier position (same heads, same strength) | Any attention perturbation helps |
| Redirection in non-identified heads (layer-matched) | Head identity irrelevant |
| Suppression-only (reduce attention to W and distractors, no S boost; RQ4-E9 style) | Gain is interference relief (H3-alt-b) |
| Zero-strength (hooks on) | Hooking changes outputs |
| Latent-only patch at read position (from RQ4-E2) and text fix of W | Separates routing from latent carry (H3-alt-a) |
| Harm-test items | Rule breaks legitimate old-value reads (H3-alt-f) |
| B-common prompting ("restate the current values"; written-state scaffold) | Prompting does as well |
| SC, BoN (label-free scorer) and Nguyen-style probe-guided prefix resampling at matched compute (DR-13) | Sampling does as well |
| Shuffled-label gate (Step 3) | Gate learns nothing item-specific |
| Gate on a random-init model's features (Step 3) | Gate exploits feature expressivity rather than model computation (Sutter et al. concern for learned maps) |

---

## 8. Interventions and implementation

**Redirection operator (all steps):** at selected heads h in layer set L, at the query position(s) of the read, add a bias b to the pre-softmax attention logits for key positions in the target set T (S positions) and, optionally, subtract b' for positions in the avoid set A (W positions). Post-softmax renormalisation follows automatically. Variant: post-softmax reweighting with explicit renormalisation. Strength b chosen on discovery; fixed for test.

**Head selection:** read heads from RQ2 path patching on discovery items; otherwise top-k heads by attention mass from the read position to the value's positions on discovery items, validated by activation patching. k and L recorded. Hase et al. (FULL) means a site sweep is still run on discovery, not only the RQ2 list.

**Step 1 (Guo replication, positive control):**

- Items: CICM (or D-GEN reassignment) stale-binding errors with the current value requested directly.
- Targeting: per-input oracle: T = position of the current value (known from the generator), A = position of the stale value.
- Since only Guo et al.'s abstract was read and code availability is unchecked, Step 1 is a replication "in spirit": same intervention class (training-free attention redirection), same outcome (correct stale errors, preserve correct answers). Report deviations once the full paper is read.

**Step 2 (label-free rules):**

- **R1 latest-assignment (string match):** parse the context for the last assignment to the queried variable (regex), set T to that span. External structure; reported as partial tool use.
- **R2 S-over-W on conflict (copy-type):** if the model's written value for x (W) differs from the prompt's literal value for x (S) by string comparison, set T = S, A = W. No ground truth used; the comparison is between two context spans.
- **R3 probe-gated (computed-type, model-internal):** at the read position, if the value probe's decoded latent value disagrees with W at confidence above a discovery-set threshold, set A = W and T = S operand positions. The probe is fitted on discovery; at test time it uses only the model's activations.
- **R4 unconditional W down-weighting:** always subtract b' from W positions at read heads (ablation of gating; measures cost on correct items).

**Step 3 (learned gate):** features per read event: attention mass on W and S at the selected heads; probe confidence and W/P disagreement; write-to-read distance; value type flag. Logistic regression (and a tiny MLP variant) predicting whether redirection rescues, trained on discovery events; the gate outputs whether to redirect and a strength from a small discrete set. Controls: shuffled labels; random-init model features. Learned components need a whole-state reference: compare to oracle redirection (the routing analogue of e/G*).

**W/S/P attribution (Step 2 items):** on the same items apply (a) redirection to S, (b) latent-only patch at the read position (value-subspace patch from an S-consistent counterfactual run), (c) text fix of W (oracle; labelled). Read the pattern against H3 vs H3-alt-a.

**On-manifold checks:** attention edits keep residual states closer to natural ranges than additive steering, but still report Mahalanobis distance of post-edit residuals, perplexity under the unintervened model and unparseable rate.

---

## 9. Measurements

| Measure | Definition |
|---|---|
| Accuracy, rescue, break, net | As in S-common |
| Oracle-gain retention ρ | (acc_rule − acc_base) / (acc_oracle − acc_base) |
| Attention mass shift | Σ attention from read position to S (and to W) at selected heads, before vs after |
| P probe at read position | Fraction of read events where the probe decodes the S value after redirection |
| Mediation share | (gain − gain with redirected heads ablated after edit) / gain; mean and resample ablation |
| Harm rate | Break rate on legitimate-old-value items |
| Gate metrics (Step 3) | Precision/recall of redirect decisions vs offline rescue labels; calibration |
| Pass@1 at fixed tokens | Single run with token cap T |
| Compute | Token-equivalents (probe and gate costs included; usually negligible) |
| Coherence | Perplexity under unintervened model; unparseable rate |
| Side effects | SE-common on the winning rule: IFEval, MMLU-Pro or tinyBenchmarks; KL to base on neutral text |

---

## 10. Analysis plan

- **Step 1 analysis:** rescue rate on stale errors and break rate on correct items vs random-position control; bootstrap CIs. Gate criterion PI-set (§14).
- **Primary (Step 2):** ρ for the pre-registered R* with item-clustered bootstrap CI; accuracy difference R* vs random-position (CI > 0 required). TOST of R* vs random-position at a PI-set margin for the falsification test.
- **Key secondary:** S1 (vs suppression-only); S3 (rule families); S4 (W/S/P pattern, mixed-effects logistic model with condition x value type x item class); S6 harm rate; S5 compute-matched baselines.
- **Statistical model:** mixed-effects logistic regression on item correctness with fixed effects rule x value type x query type x task, random intercepts for item and template.
- **Multiple comparisons:** Holm across the four rules and the control contrasts; FDR for exploratory interactions (distance dial, query type).
- **Robustness:** pre- vs post-softmax operator; k heads (two values); thinking on vs off; prompt format; excluding vs including items where the W span cannot be parsed.
- **Figures:** per-head attention mass on W and S before and after; ρ by rule and task; rescue/break bars with harm-test bars beside them; W/S/P attribution panel; accuracy vs compute against SC/BoN.

---

## 11. What we have to build

All paths PROPOSAL.

| Item | Path | Notes |
|---|---|---|
| Attention-logit bias hook (pre- and post-softmax) | rc/common/interventions/attn_redirect.py | Per head, per query position; nnsight or plain hooks |
| Read-head localizer (discovery) | rc/rq4/e3/heads.py | Reuse RQ2 path patching if available |
| W/S span extractor | rc/benchmarks/dgen/spans.py, rc/benchmarks/fexec/spans.py | Deterministic parsing |
| Rules R1 to R4 | rc/rq4/e3/rules.py | Each logs whether external parsing was used |
| Value probe at read position | rc/rq4/e3/probe_p.py | Reuse RQ1 probes |
| Learned gate (Step 3) | rc/rq4/e3/gate.py | Logistic / tiny MLP; shuffled-label and random-init controls |
| CICM loader and Step 1 runner | rc/rq4/e3/guo_replication/ | Depends on CICM availability |
| Harm-test item generator | rc/benchmarks/dgen/harm_items.py; F-EXEC equivalent | Old-value queries |
| Suppression-only control | rc/common/interventions/suppress.py | Shared with RQ4-E9 |
| Analysis and figures | rc/rq4/e3/analysis/ | Bootstrap, mixed models, TOST |
| Configs | rc/rq4/e3/configs/ | Per step, rule, task |

**Reused:** RQ4-E0/PROG-E0 generators and compatibility gate; RQ4-E2 latent patcher and compute accountant; RQ4-E1 site finder; RQ2 read-head maps.

---

## 12. Tools and models

| Tool | Why |
|---|---|
| nnsight | Attention suppression and redirection, path patching (DR-16) |
| Plain PyTorch hooks on HF | Ground-truth path; parity checks against nnsight |
| vLLM | Hook-free SC/BoN baselines |
| scikit-learn | Gate and probes |

**Model notes:**

- **Plain attention models (Qwen3-8B, Llama-3.1-8B-Instruct):** redirection reaches every layer. Preferred for E3.
- **Hybrid limitation (Qwen3.5-9B, Gated DeltaNet):** attention-only interventions reach only the attention layers (8 of 32 per brief). If values are carried through the recurrent layers, redirection cannot reach that carriage, and a null result would not show that routing is irrelevant, only that attention routing is insufficient in that architecture. DR-15 defers recurrent carriage, so E3 on a hybrid model is limited to attention layers and must say so in every claim (INFERENCE).
- **Grouped-query attention:** redirection is applied per query head; key/value sharing across heads means biasing logits per query head is well defined, but head-identity controls must be layer-matched (INFERENCE).
- **Olmo 3 7B (second family):** tokenization of digits and variable names differs from Qwen; W and S spans must be recomputed per tokenizer.

---

## 13. Power, feasibility and compute

**Sensitivity (INFERENCE, dossier S-common back-of-envelope; pilots replace these):**

| Discordant pairs | Paired difference (80% power, α = 0.05) | Approx. items |
|---|---|---|
| 20% | 5 points | about 630 |
| 20% | 10 points | about 160 |
| 10% | 5 points | about 310 |

- ρ is a ratio; its CI widens when the oracle gain is small. The pilot must show a non-trivial oracle gain on W-error items before ρ is a sensible primary metric (otherwise use R* vs random-position as primary; Open decision 3).
- Rescues come only from W-error items; generate enough items to reach the pilot-set N of W-error items per task (INFERENCE).
- **Pilot:** Qwen3-4B or 1.7B for the hook and rule pipeline; then about 100 to 200 8B items per task for Step 1 effect size, oracle gain, and head localization stability.

**Compute (dossier §14, estimates, not measurements):**

| Item | GPU-hours | ₹ |
|---|---|---|
| E3 core (one model) | 6 to 12 (A100-40GB) | 500 to 1,010 |
| Overhead | +30 to 100% | |
| Second family | +50 to 100% of inference cost | |

- Main cost driver: attention edits during generation (hooked, slower than vLLM).
- All 11 RQ4 experiments are estimated at ₹8,000 to ₹19,300 (dossier §14) against about ₹10,000; they do not all fit. E3 is in bundle A.
- **Storage (INFERENCE):** small; attention patterns are stored only for selected heads and read positions.

---

## 14. Falsification criteria and decision gates

**Preconditions:**

1. Compatibility gate passed (parity, identity patch, replay fidelity >99%, hooks fire during generation), including a check that a zero-bias attention hook leaves outputs unchanged.
2. Read heads localized on discovery with stable rankings across two disjoint discovery subsets.
3. W-error items exist at a usable rate (injected and natural).

**Step 1 gate (positive control):** oracle redirection rescues stale-binding errors above the random-position control with a CI excluding 0, and break rate on correct items stays below a PI-set ceiling. **If Step 1 fails, stop this line and report the replication failure** (dossier E3).

**Step 2 outcomes (margins PI-set):**

| Outcome | Criterion | Reading |
|---|---|---|
| Support H3 | R* > random-position (CI > 0), R* > suppression-only, ρ above PI-set floor, harm rate below ceiling, attention shifts to S and P probe flips | Label-free routing on own wrong W works (L2, toward L3) |
| Support L3 | Additionally mediation share substantial when redirected heads are ablated, with RQ2-independent localization | Mechanistic improvement claim |
| Falsify H3 | R* within the equivalence margin of the random-position control (TOST) (dossier E3) | Label-free routing does not work |
| H3-alt-a (latent carry) | Attention shifts but rescue low; latent-only patch rescues | Error is in P; route to RQ4-E2 |
| H3-alt-b (interference) | Suppression-only within margin of R* | Effect is interference relief; route to RQ4-E9 |
| H3-alt-d (parser) | Only R1/R2 work | Report as external structure; weaker claim |
| Step 3 trigger | Best Step 2 rule within a PI-set distance of oracle, or clearly above random but well below oracle | Train gate |
| Inconclusive | CIs span 0 and margin | Underpowered |

---

## 15. Reproducibility checklist

- [ ] Generator seeds, split checksums, harm-item generator released.
- [ ] Head lists, layer sets, strengths, operator variant released.
- [ ] Rule code with flags for external parsing released.
- [ ] Gate training data, weights and seeds released (Step 3).
- [ ] Step 1 deviations from Guo et al. documented after the full read.
- [ ] Compute ledger per arm.
- [ ] Pre-registration (R*, primary metric, margin) before test.
- [ ] Fresh-seed test regeneration; independent re-run before "confirmed".

---

## 16. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Step 1 does not replicate (code unknown, abstract-only read) | Line stops | Full read and code check before any compute; report failure as D12 result |
| Rules work only by external parsing | Weaker, tool-use claim | R3 and gate as model-internal rules; report families separately |
| Interference relief, not routing | Misattributed mechanism | Suppression-only control |
| Error in P, not W | Redirection ineffective | W/S/P attribution with latent patch |
| Harm on legitimate old values | Breaks | Harm-test items; break ceiling |
| Parallel aggregation (Tang) | No per-step read to redirect | Localize across positions; report if only final-token heads matter |
| Hybrid model | Only attention layers reachable | Prefer dense model; state limitation (DR-15) |
| Learned gate overfits | Inflated Step 3 | Shuffled-label and random-init controls; held-out templates |
| High novelty risk for staleness | Reviewers see a Guo variant | Contribution framed on own-W routing and W/S/P (DR-14) |

---

## 17. Open decisions for the PI

1. **Size of Step 1 (DR-14).** Options: (a) full replication on CICM and D-GEN; (b) minimal replication on D-GEN reassignment only; (c) skip and rely on the abstract. Trade-off: (a) strongest gate and a D12 replication result; (b) cheaper, still a harness check; (c) no evidence the operator works in our setup.
2. **Primary model for E3** (DR-05). Dense (Qwen3-8B or Llama-3.1-8B) vs hybrid Qwen3.5-9B. Trade-off: full reach of the operator vs architectural novelty with a built-in limitation.
3. **Primary metric.** ρ (oracle-gain retention) vs R* minus random-position accuracy. Trade-off: ρ speaks to deployability but is unstable when the oracle gain is small.
4. **Whether string-match rules count toward the pass mark.** Options: count them (reported as tool use); count only model-internal rules (R3, gate). Trade-off: practical gain vs mechanistic purity.
5. **Step 3 trigger threshold.** Set a priori or after Step 2 pilot. Trade-off: rigour vs flexibility.
6. **Task breadth.** D-GEN plus one of PI-LLM, entity tracking, F-EXEC, or all. Trade-off: cost vs generality across value types.
7. **Harm-test break ceiling.** Options: match the E5_fix 3% figure; set from pilot. Trade-off: strictness vs feasibility (dossier §16 item 7).
8. **Relation to DR-12.** Run E3 regardless, or only if the PROG-E2 rule selects a routing arm.

---

## 18. References used

Labels carried from the dossier and notes; links as given there.

- Guo, Fang, Gu, Spanos, Demmel, Lavaei 2026, When Context Changes: Understanding Update Failures in LLMs. [arXiv 2609.38866](https://arxiv.org/abs/2609.38866). ABSTRACT.
- Yu, Belinkov, Ananiadou 2025, back attention for multi-hop reasoning (full title not given in notes). [arXiv 2502.10835](https://arxiv.org/abs/2502.10835). ABSTRACT.
- Oh & Demberg 2026, A retrieval conditioned rebinding circuit for dynamic entity tracking in large language models. [arXiv 2606.08644](https://arxiv.org/abs/2606.08644). ABSTRACT.
- Yang, Gribovskaya, Kassner, Geva, Riedel 2024, Do Large Language Models Latently Perform Multi-Hop Reasoning? [arXiv 2402.16837](https://arxiv.org/abs/2402.16837). ABSTRACT.
- Tang et al. 2026, Do Language Models Track Entities Across State Changes? [arXiv 2605.30233](https://arxiv.org/abs/2605.30233). ABSTRACT.
- Xiong et al. 2026, Human-like Working Memory Interference in Large Language Models. [arXiv 2604.09670](https://arxiv.org/abs/2604.09670). ABSTRACT.
- Wang & Sun 2025, Unable to Forget (PI-LLM). [arXiv 2506.08184](https://arxiv.org/abs/2506.08184). ABSTRACT.
- Kim & Schuster 2023, Entity Tracking in Language Models. arXiv 2305.02363. UNVERIFIED.
- Mehrafarin, Parekh, Konstas 2026. [arXiv HTML](https://arxiv.org/html/2604.23351). FULL (numbers).
- Yuan et al. 2026, Hidden Error Awareness in Chain-of-Thought Reasoning. [arXiv 2605.09502](https://arxiv.org/abs/2605.09502). ABSTRACT.
- Hase, Bansal, Kim, Ghandeharioun 2023, Does Localization Inform Editing? [arXiv 2301.04213](https://arxiv.org/abs/2301.04213). FULL [ET]; ABSTRACT [MC].
- Sutter, Minder, Hofmann, Pimentel 2025, The Non-Linear Representation Dilemma. [arXiv 2507.08802](https://arxiv.org/abs/2507.08802v2). ABSTRACT.
- Tanyel & Ayvaz 2026, Whose Effect Is It? [arXiv PDF 2611.05033](https://arxiv.org/pdf/2611.05033). FULL partial; not peer reviewed.
- Miller, Chughtai, Saunders 2024, Transformer Circuit Faithfulness Metrics Are Not Robust. [arXiv HTML](https://arxiv.org/html/2407.08734v1). FULL.
- Huang et al. 2023, Large Language Models Cannot Self-Correct Reasoning Yet. [arXiv 2310.01798](https://arxiv.org/abs/2310.01798). FULL (numbers).
- Nguyen, Pham & Nguyen, EMNLP 2026 (probe-guided prefix resampling). Named in the brief (DR-13); not in the dossier; content UNVERIFIED here.
- CICM (Guo et al. 2609.38866 suite), CRUXEval, LiveCodeBench execution split, REval, IFEval, MMLU-Pro, tinyBenchmarks: named in the brief or dossier; details UNVERIFIED here.
- Programme decision register DR-05, DR-12, DR-13, DR-14, DR-15, DR-16 (29 Nov 2026): content from the 1 Dec brief; document not read in this session.
