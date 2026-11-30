# K. Novelty audit: RC Paper-1 candidate framings (Options A, B, C, and B+C)

Auditor: independent subagent (novelty-auditor skill invoked; paper-investigator not separately invoked). Date of search: 2026-11-19. Status: advisory only. Nothing here changes RQs, freezes hypotheses, or approves experiments. PI decides.

Scope note: I could not read the project's authoritative programme document (`RC_Research_Programme_Handoff_for_Claude.md`). No tool here reaches project docs. This audit therefore takes J_design_draft.md as the statement of the claims under audit. If the handoff doc words RQ1-RQ4 differently, re-check section 4 against it.

Verification levels used:
- **FT**: full text read through alphaxiv/arXiv HTML. Often partial, because appendices were truncated; this is flagged where it matters.
- **ABS**: abstract or summary page only.
- **SN**: search snippet only.
- **MAP**: taken from the earlier landscape maps (A-E, I) and not re-verified by me.

---

## 1. Scope: claims audited

From J_design_draft.md.

**Five components**
1. **Stage decomposition.** Decompose reasoning/state-tracking errors into formation vs maintenance vs readout (plus inheritance), with causal tests per error.
2. **Mechanistic propagation.** A circuit or path-patching account of how an injected wrong intermediate value propagates and is self-conditioned on.
3. **Mode contrast.** A mechanistic comparison of thinking vs non-thinking mode of the same weights on state tracking.
4. **Re-injection rescue.** Re-inject earlier internal state to rescue later failures; stage-targeted repair head-to-head.
5. **Benchmark.** Per-step state labels plus error-event labels (first divergence, competitor identity, error origin).

**Options**
- **A**: knowing-acting gap. Error signals are decodable but inert; policy directions are causal; factorial reconciliation.
- **B**: formation / maintenance / readout decomposition.
- **C**: mechanism of propagation / self-conditioning; thinking-mode avoidance via re-derivation.
- **B+C** (recommended): "Formed, kept, read, or inherited?"

---

## 2. Search protocol

**WebSearch (standard and extended).** Queries covered:
- state-tracking error decomposition (formation/maintenance/readout, causal)
- mechanistic error propagation with injected wrong intermediate values and path patching
- Qwen3 thinking vs non-thinking, same weights, mechanistic
- benchmarks with per-step state labels and first-divergence labels
- self-conditioning mechanism
- where multi-step errors originate internally
- re-injection / reinjection rescue
- LessWrong/AF on error propagation mechanisms
- CoT text vs residual intervention (copy vs recompute)
- "decodable but unused" stage attribution
- why reasoning models resist self-conditioning
- state probe decay over long CoT
- code-execution tracing benchmarks with per-line state labels

**WebFetch.**
- alphaxiv full-text mirrors and arXiv HTML. arXiv itself rate-limited me after one fetch, and direct curl to arxiv.org is blocked by the egress proxy.
- Date range: emphasis on 2025-11 to 2026-11, plus older anchors.

**Limitations**
- Not exhaustive. No Semantic Scholar or Google Scholar citation-graph traversal (no API access).
- No OpenReview search for workshop submissions.
- LessWrong/AF was covered only via search. No relevant post was found, which is absence of evidence, not evidence of absence.
- Several appendices were truncated. These include Brewing E.3 (re-injection controls), Tang's decay figure values, and the full Guo appendices.

---

## 3. Closest prior work (ranked by threat to B+C)

### 3.1 Chen et al., "From Brewing into Resolution: Tracing Internal Reasoning Trajectories in LLMs" (arXiv 2606.17648 v3, Oct 2026) [FT, appendix E.3 truncated]

**Setup**
- Anchor model: Qwen2.5-Coder-7B. 16 models in total: Qwen2.5-Coder 0.5-14B, Qwen2.5 base 0.5-7B, Qwen3 0.6-8B, DS-Coder-6.7B, CodeLlama-7B, Llama-2-7B. Tables are inconsistent about the exact model list.
- 24,300 generated programs in six families: Computing, Function Call, Loop, Loop-unrolled, Conditional, Value Tracking. Answers are single digits.

**Method**
- *Availability*: linear probe. Landmark FPCL (first probing-correct layer).
- *Readiness*: context-stripped decoding. Landmark FJC (first joint-correct layer).

**Four outcome classes.** These are an in-forward-pass analogue of a stage decomposition:

| Class | Rough correspondence |
|---|---|
| Unresolved | approximately never formed or never ready |
| Overprocessed | ready, then lost |
| Misresolved | wrong value resolved |
| Resolved | correct |

Anchor-model shares by family (Table 8, as Resolved / Overprocessed / Misresolved / Unresolved, %):

| Family | R | O | M | U |
|---|---|---|---|---|
| Value Tracking | 70.8 | 13.8 | 5.4 | 9.9 |
| Computing | 26.2 | 35.6 | 11.5 | 26.7 |
| Function Call | 27.7 | 28.9 | 3.8 | 39.6 |

**Knob effects**
- Computing, 2 to 4 arithmetic steps: Resolved falls 42.6 to 12.6%; Overprocessed rises 25.4 to 47.5%.
- Function Call, depth 1 to 3: Resolved falls 61.1 to 2.5%.

**Rescue**
- Alpha-blend re-injection of the FJC state downstream restores 47.8% of Overprocessed samples (average across tasks).
- FPCL re-injection into the final layers recovers 22-38% of Unresolved samples. Resolved controls keep 84-100% accuracy.
- n, alpha and layers were not visible.
- No random, shuffled or norm-matched control for re-injection was visible. The only random-donor control is for the MLP transplant (29.5% gap closed).

**What it does not cover**
- No multi-token or CoT analysis. The authors say the setting "does not capture the autoregressive dependencies of multi-token generation."
- No thinking-mode contrast.
- No injected wrong values.

**Threat.** This is the closest structural precedent for B. It already does a per-sample causal-ish stage taxonomy with rescue, but across *depth within one forward pass*. RC must differentiate on the axis of *updates/steps/tokens*, add *inheritance*, and use stronger controls.

### 3.2 Pereira & Zuidema, "Transformers Struggle to Use Their Emergent World Models: Revisiting the Tower of Hanoi..." (arXiv 2608.07077, Aug 2026) [FT via alphaxiv]

**Setup**
- Small 6-layer transformer (n=4 rings only, for mechanistic work).
- Qwen3.6-27B (64 layers) and R1-Distill-Qwen-32B.
- Behaviour-only models: DeepSeek-R1, Kimi-K2-Think, gpt-oss-120b.

**Probes**
- Distance-matching probe and per-disk probes at 17 layers.
- Three positions: A (prompt end), B (commitment point before the move list), C (move tokens).

**Decay (Qwen3.6-27B, layer 48)**
- Spearman rho: 0.935 (A) to 0.920 (B) to 0.847 (C).
- Nearest-state accuracy: 1.00 to 0.82 to 0.69.
- Per-disk accuracy at B is near chance (0.33-0.43; chance 0.33).
- R1-Distill rho at B: 0.74-0.81.

**Re-injection**
- Steering vector: h_prompt(s_t) minus the mean, where s_t is the *current board state from an external symbolic tracker* (oracle).
- Added at every generated token. Layer 28 (Qwen) / 44 (DeepSeek). alpha in {0.5, 1, 2, 5, 10}.
- Qwen results:
  - On 48 failed problems: 20-26 become optimal solves; 25/48 = 52% at alpha 0.5.
  - At alpha=2, optimal solves on all 81 configurations rise from 33 (41%) to 59 (73%).
- DeepSeek: 1-6 of 72; parse errors rise from 29 to 60 of 72 at high alpha.
- **No random or shuffled-vector control reported.**

**Interpretation and limits**
- Authors' interpretation: failure is "maintenance of the required representations, not their absence."
- No formal formation/maintenance/readout split. No thinking vs non-thinking contrast.
- Single puzzle. Both large models are Qwen-derived.

**Threat.** "Formed then not maintained, and re-injection helps" is already claimed in a reasoning model on one task. RC's maintenance stage and rescue (component 4) are not new as concepts.

**Weakness RC can exploit**
- Oracle-state steering, not re-injection of the model's own earlier representation.
- No controls.
- Decay may be a probe-shift artefact.

### 3.3 Guo et al., "When Context Changes: Understanding Update Failures in LLMs" (arXiv 2609.38866, 30 Sep 2026; UC Berkeley) [FT partial]

**CICM benchmark**
- Programmatic answer labels: current / old (same variable) / other-variable / other.
- Knobs: overwrite count k in {1, 2, 3, 4, 6} (up to 64-256 in scaling runs), and near/far distance of the old value and of other variables.
- Ledgers and operational logs (2,048 operations over 16 slots).

**Probing.** On old-value errors, a final-layer probe gives the current value mean probability 84.8% (Qwen) / 82.2% (Llama); shuffled labels give 3.2-6.4%.

**Mechanism: attention drift**
- Old-value attention share is 80% on errors vs 58% on correct answers.
- Component replacement: Qwen late-layer states recover 78.1% of the gap. Old keys recover 49.2%.
- Pythia-160M head removal corrects 38.4% of errors (random sets: 8.7%).
- One-layer RoPE theory.

**Fix: adaptive attention bias**
- Needs a rule-based parser for token positions (oracle-ish).
- Old-value errors fall substantially in five 3-9B models: accuracy rises 44.79-78.75 points, with 98-100% of correct items preserved.

**Frontier**
- Long logs: GPT-5.6 Sol 9/40, Opus 4.8 18/40. Both get 40/40 given the snapshot.

**What it does not cover**
- No explicit encoding/maintenance/retrieval split. It separates readability from selection.
- No thinking toggle. Read-mode values only; no dependent computation.

**Threat.** This is a "maintained but misread at readout" result for read-mode updates, with mechanism and fix. RC's readout stage for read-mode variable updates is largely covered. CICM's competitor-type labels also overlap RC's stale/neighbour/prior attribution.

### 3.4 Karim et al., "Attention Deficits in Language Models: Causal Explanations for Procedural Hallucinations" (arXiv 2602.19239, Feb 2026) [FT via alphaxiv]

**Decomposition.** An explicit stage decomposition:
- Stage 1: encoded (assumed and probed).
- Stage 2A: gating failure.
- Stage 2B: binding failure (wrong candidate, recency).

**Evidence**
- Stage 2B is 65-100% of COMPETING_VARS errors.
- Probe recovers the correct answer on 74% of Stage-2B errors (Qwen2.5-3B, k=256; chance about 2%).
- Activation patching localises failure to late components.
- Oracle checkpointing raises Qwen2.5-3B from 0.000 to 0.998 (k=1024).

**What it does not cover.** Synthetic long-context binding, not multi-step state updates. No thinking contrast. Sham controls are defined but not reported.

**Threat.** The "present but not used, with readout-stage taxonomy and causal patching" framing exists. RC cannot claim the *idea* of separating encoding from readout failure as new.

### 3.5 Sinha et al., "The Illusion of Diminishing Returns: Measuring Long Horizon Execution in LLMs" (arXiv 2509.09677 v3, Mar 2026) [FT]

**Behaviour**
- Running-sum task with a key-to-integer dictionary.
- Self-conditioning: history replaced at induced error rates of 0/25/50/75/100%. Turn-100 accuracy falls as the rate rises, in Gemma3-12B/27B and Qwen3-14B/32B.
- Large models stay susceptible. Exact values appear in figures only.
- Qwen3 4-32B with thinking: stable regardless of error rate.

**Explanations offered, not tested**
- RL orients the model to task success.
- Prior thinking is removed from history.
- Models "do not refer back" to prior answers.

**What it does not cover.** No probes and no patching. Flawed-CoT self-conditioning persists in Gemma3 (App. I).

**Threat to C.** The phenomenon and the thinking-mode immunity are established behaviourally. The mechanism is open.

**Confound for H2.** Sinha's own explanation (prior thinking stripped; no back-reference) predicts immunity *without* "re-derivation from source." H2 must discriminate these.

### 3.6 Jia & Mu, "From Decorative to Load-Bearing: Task Difficulty Shapes the Causal Role of CoT" (arXiv 2609.25366 v1, Sep 2026) [FT via alphaxiv]

**Protocol.** Perturb one step at 25/50/75% depth. Seven perturbation types. Truncate and force continuation. Three models: Gemma-2-9B-IT, Llama-3.1-8B-Instruct, R1-Distill-Qwen-7B.

**Outcome rates (pooled).** Bypass 45.3%, self-correction 26.9%, propagation 27.8%.

**Probes**
- Bypass AUROC 0.85 (layer 10).
- Propagation linear AUROC 0.78 (layer 22).
- Three-class MLP accuracy 75.3%.

**Steering**
- Type A: 0/726 flips. Type C: at most about 5% flips under single-direction settings.
- k=8 multi-direction: 14/57 = 24.6% (CI 15.1-37.1).

**Correction to the landscape maps.** C_error_recovery.md says "0 flips in 11,556 generations." That is inaccurate: 11,556 is the total across four experiments. Fix this before it is cited.

**What it does not cover**
- No circuit or path-patching account. The authors say they are "silent on the inverse computation to CoT direction" and list attention-circuit interventions as future work.
- The thinking contrast is cross-model and confounded (the authors say so).
- No per-step state labels.

**Threat to C.** It owns the behavioural propagation phenomenon and the "readable but not steerable" result. It explicitly leaves the mechanism open, which supports C's gap.

### 3.7 Tang et al., "Do Language Models Track Entities Across State Changes?" (arXiv 2605.30233, ICML 2026) [FT partial]

**Findings**
- No incremental world-state tracking. Query-time parallel aggregation.
- REMOVE is a global suppression tag. The box-ID tag decays roughly linearly with the number of operations (numbers in Fig. 8 only).
- Up to 12 operations in the data. Behaviour and probing reported up to 7 query-box operations (n=1-27 in the largest bins).
- Degeneration and intervention-success table: for example, No-op Remove 13B DR 0.84 / IS 0.66.

**What it does not cover**
- No CoT or reasoning models. The CoT explanation is interpretive only.
- No per-error stage classification. The re-introduction failure is a hypothesis.

**Threat (conceptual, important).** If state is reconstructed at query time, the "maintenance" stage is undefined in no-CoT box tasks. RC's H1 must define maintenance per regime.

### 3.8 Oh & Demberg, "A Retrieval Conditioned Rebinding Circuit for Dynamic Entity Tracking" (arXiv 2606.08644 v2) [FT partial]

**Findings**
- A single swap. Five-box variant with one distractor swap.
- Five-group circuit. Faithfulness 0.84-0.91 (Gemma) vs random about 0.34-0.38.
- Pointer routing. Q/K (Gemma) vs K (Llama).

**What it does not cover**
- No wrong-answer mechanistic analysis. No CoT.
- Venue not stated in the document. The "EMNLP 2026" in A-map comes from an Anthology search result and is unverified.

**Threat.** Low for stages. Medium for the "readout = rebinding at query time" mechanism.

### 3.9 Li, Guo & Andreas, "(How) Do Language Models Track State?" (arXiv 2503.02854, ICML 2025) [ABS+ via alphaxiv]

- Pythia-160M (Pile-pretrained, fine-tuned) and GPT-2 on S3/S5.
- Two mechanisms: associative scan (AA) and parity-associative (PAA), shown with probes and prefix/suffix patching.
- Failure appears past a length cutoff. PAA keeps parity while losing state.
- Trained models only.

**Threat.** Low. It is a methodological precedent for prefix/window patching to localise where state is formed.

### 3.10 Kumaran et al., "How LLMs Detect and Correct Their Own Errors: The Role of Internal Confidence Signals" (arXiv 2604.22271 v2, May 2026; GDM) [FT]

**Setup.** TriviaQA and MNLI. Gemma 3 27B and Qwen 2.5 7B. Verify-then-correct paradigm.

**Findings**
- PANL probe AUROC 0.986 for detection.
- Correctability AUROC 0.614 vs behavioural 0.475.
- Patching rescues detection: last answer token about 100% at L15, PANL about 74% at L30, final prompt token about 107%.

**What it does not cover.** No multi-step tasks, no propagation, no thinking mode.

**Threat to A.** Detection signals *are* causal for detection in single-step settings. This undercuts a blanket "error signals are inert" headline.

### 3.11 StateBench (Petty, Merrill & Sabharwal, arXiv 2611.03094, 2 Nov 2026) [FT]

**Design.** Four-level hierarchy: r-trivial, aperiodic, soluble, general-finite. Each item has one gold final state and four foils.

**Findings**
- Frontier models (Gemini 3.8 Flash, Opus 5.5, GPT-6 Sol/Luna) fall to chance on soluble and general-finite tasks at about 10K-64K tokens.
- Olmo-3 7B is at chance on general-finite.

**What it does not cover**
- No per-step labels and no error-event labels.
- No internals (theory only). No thinking contrast.
- Code is promised, not released.

**Threat to component 5.** Low. It is complementary, and a possible family source.

### 3.12 Additional competitors found in this audit (not in maps A-I)

**Mehrafarin, Parekh & Konstas, "When Chain-of-Thought Fails, the Solution Hides in the Hidden States" (arXiv 2604.23351 v3, Sep 2026) [FT]**
- Llama-3.1-8B and Qwen2.5-7B on GSM8K.
- Patching a single CoT token's residual state into a direct-answer run recovers the correct answer in 99.5% / 99.7% of examples, including wrong-CoT ones.
- Norm-matched random directions keep only 20.7% of successes.
- Threat: re-injection rescue (component 4) and "solution present in a failed trace." It also offers a control template RC should match.

**Ou, "Reasoning Models Confabulate to Defend Injected Beliefs About Their Own Requests" (arXiv 2611.17958, Nov 2026) [MAP/ABS]**
- Residual-stream injection propagates.
- Attention to the true request is causally inert. Name-mover heads write the injected content.
- This is the closest *mechanistic* account of injected-content propagation, but in a task-identity setting, not intermediate computation.

**Shalev Merin, "Copied, Mixed or Computed? Testing Latent Intermediate Values with Minimal Pairs" (arXiv 2610.28498 v3, Nov 2026) [FT partial]**
- Residual clamps test whether later steps consume intermediate values.
- In Kudo-style chains, the written b changes in 96% of pairs, but only 2% once the copy is projected out.
- The direct-answer sub-answer relay is about 0.2-0.3%.
- Threat to H2: "later steps read the written value" may be the default, near-trivial finding.

**Ye et al., "Mechanistic Evidence for Faithfulness Decay in CoT" (arXiv 2602.11201, ICLR 2026 LIT workshop) [FT]**
- Inject one wrong intermediate step plus truncation. NLDD.
- Dyck "Mapping Gap": Gemma's stack-depth probe gets 82% while task accuracy is 0%.
- No circuits, no thinking contrast. Internal inconsistencies noted.

**Kumar, "When Built-in Thinking Helps and Hurts" (arXiv 2606.09662, Jun 2026) [FT]**
- Qwen3 1.7-32B ON/OFF with the same weights. Activation patching on IFEval.
- 10-20% of prompts flip between modes.
- This is a same-weights mechanistic mode contrast, but not on state tracking.

**Cheng et al., "Thinking vs. NoThinking ... via SAEs" (arXiv 2608.08168, Aug 2026) [FT]**
- R1-Distill-Qwen-7B with an empty think box. Separate SAEs per mode at layer 13. Math problems.
- No accuracy or intermediate-state analysis.

**Ding et al., "CauTrace" (arXiv 2610.37369 v2, Oct 2026) [FT]**
- Seven probed "functional states" and failure topologies (for example, Early Commitment).
- Mostly correlational. Top-1 target accuracy is 15-17% vs 14.3% chance.
- Not a threat on rigour, but it uses stage-like vocabulary.

**Subhnil et al., "Effectiveness of Hidden-State Probes for Localizing Reasoning Failures" (arXiv 2610.22046, NeurIPS 2026 workshop) [FT]**
- Qwen3 4B/8B, thinking mode only.
- Rollout-derived "PIT step" labels (point after which the answer is unreachable).
- Mostly negative: probes do not beat a length rule. No causal tests.
- Relevant to component 5 (error-event labels) and as a cautionary result.

**Wang et al., "Progression-aware Reasoning Origin" (arXiv 2609.33297, Sep 2026) [FT]**
- Text-level first-error localisation, separating where an error originates from where it surfaces.
- Behavioural only.

**Xiao et al., "When Errors Become Memories: Causal Pathway Tracing in Multi-Turn Memory-Augmented LLMs" (arXiv 2608.30198, Aug 2026) [FT]**
- Injected error at turn 3. A system-level structural causal model, not internals.

**Chen et al., "The Self-Correction Illusion" (arXiv 2606.05976 v2) [FT]**
- Byte-identical wrong claim. Moving it from `<thought>` to an external role raises explicit correction by 23-93 points.
- Models accept a wrong claim from their own thought about 83% of the time.
- Mechanism unresolved; probe null.
- Relevant to inheritance (self-attribution gating).

**Dura, Öztürk & Tekir, "Mechanistic Interpretability of CoT via Sequential Activation Patching" (arXiv 2608.22332) [FT]**
- Qwen2.5-0.5B, 32 SVAMP items.
- Not a threat.

---

## 4. Claim-by-claim comparison

### Component 1: stage decomposition with causal tests per error

| Our proposed claim | Closest prior work | Exact overlap | Material difference | Status |
|---|---|---|---|---|
| Errors decompose into formation / maintenance / readout | Chen "Brewing" 2606.17648 (FT); Karim "Attention Deficits" 2602.19239 (FT); Guo 2609.38866 (FT); Ye 2602.11201 "Mapping Gap" (FT); Pereira 2608.07077 (FT) | Brewing assigns each sample to Unresolved / Overprocessed / Misresolved / Resolved via probe plus readiness, with rescue. Karim splits errors into encoded vs gating vs binding with probes and patching. Guo separates readability from selection on stale updates. | All of these are within one forward pass (Brewing) or single-retrieval binding (Karim, Guo). None decompose across *sequential updates/tokens*, none include *inheritance*, none do causal per-error assignment across update count. | **Substantial overlap** on the concept. **Potentially novel** only as cross-step, per-error causal attribution with inheritance. |

### Component 2: mechanistic account of error propagation and self-conditioning

| Our proposed claim | Closest prior work | Exact overlap | Material difference | Status |
|---|---|---|---|---|
| Injected wrong values are consumed through the same pathway as correct values, shown by circuit or path patching | Jia & Mu 2609.25366 (FT); Sinha 2509.09677 (FT); Ou 2611.17958 (ABS); Shalev Merin 2610.28498 (FT); Kudo 2412.01113 (MAP); Ye 2602.11201 (FT) | Propagation is established behaviourally (Jia & Mu 27.8% pooled; Sinha). Probes predict it (AUROC 0.78). Kudo: the model relies on the most recent written intermediate. Shalev Merin: written values are copied. Ou: a mechanistic propagation account for injected task-identity content. | No circuit or path-patching account of how a wrong *intermediate computation value* is carried and consumed downstream in multi-step tasks was found. Jia & Mu say this is future work. | **Potentially novel** (gap confirmed by two independent searches). The "same pathway" finding risks being near-default, given Kudo and Shalev Merin. |

### Component 3: thinking vs non-thinking, same weights, mechanistic, on state tracking

| Our proposed claim | Closest prior work | Exact overlap | Material difference | Status |
|---|---|---|---|---|
| Thinking mode changes the stage mix and reduces inheritance by re-derivation | Kumar 2606.09662 (FT); Cheng 2608.08168 (FT); Sinha (FT, behavioural); "Demystifying Hybrid Thinking" 2510.12680 (MAP) | Same-weights mode contrasts with activation patching (IFEval) or SAEs (math) exist. Thinking immunity to self-conditioning is behavioural (Sinha). | No same-weights mechanistic contrast on state tracking or propagation was found. | **Partly novel.** The general mode-contrast method is not new; the application to stage mix and propagation is new as far as searched. |

Main confound for component 3:
- Qwen3 no-think is leaky (2510.12680).
- Thinking also externalises state into tokens, so the contrast confounds "re-derivation" with "state written to text."
- Sinha's own explanation (stripped history, no back-reference) is an alternative H2/H3 must rule out.

### Component 4: re-injection of earlier state rescues later failures

| Our proposed claim | Closest prior work | Exact overlap | Material difference | Status |
|---|---|---|---|---|
| Re-injecting the formed state rescues maintenance/readout failures | Pereira 2608.07077 (FT); Chen 2606.17648 (FT); Mehrafarin 2604.23351 (FT); Karim 2602.19239 (FT); Guo 2609.38866 (FT); Tang 2605.30233 (FT) | Rescue already reported in several settings (numbers below). | Pereira's vector uses oracle current state from a symbolic tracker. Brewing is within one pass. Mehrafarin moves CoT states into a direct run. Guo and Karim use parsers or oracles. | **Likely established** for "re-injection can rescue." |

Rescue numbers already in the literature:
- Pereira (Hanoi, oracle-state steering): 41% to 73% optimal solves for Qwen3.6-27B; near-null for R1-Distill. No random control.
- Brewing (within one forward pass): 47.8% of Overprocessed and 22-38% of Unresolved recovered.
- Mehrafarin (CoT state patched into a direct run): 99.5% of items recoverable; norm-matched random keeps 20.7%.
- Karim (text-level oracle checkpointing): 0 to 0.998.
- Guo (attention bias with parser): accuracy +44.79 to +78.75 points.

Stage-targeted repair head-to-head:

| Our proposed claim | Closest prior work | Status |
|---|---|---|
| Stage-targeted repair beats generic steering, prompting or scaffolds on fix-minus-break at matched cost | No head-to-head found. Guo compares bias vs reminder prompt; Karim reports oracle checkpointing only. | **Potentially novel** as an evaluation contribution. It is incremental unless it uses no oracle and includes specificity controls. |

### Component 5: benchmark with per-step state labels and error-event labels

| Our proposed claim | Closest prior work | Exact overlap | Material difference | Status |
|---|---|---|---|---|
| Generator with exact per-step state, token spans, competitor values, first divergence, and error origin (natural / text / residual) | Guo CICM (FT); Brewing 24.3k programs (FT); StateBench (FT); CLRS-Text (MAP); Sinha (FT); MD5 first-divergence 2609.00012 (MAP); Subhnil PIT labels (FT); PRO first-error (FT) | CICM already labels competitor identity (old / other-variable) with overwrite-count and distance knobs. Brewing provides knobbed generated code. CLRS-Text provides intermediate traces. Sinha injects errors. MD5 separates a fresh error from propagation. | None found that combines per-step state, token-aligned spans, model-trace first divergence and error-origin tags, or that covers computed-mode (never-written) values. | **Partly novel (infrastructure).** Not a headline contribution by itself. |

### Options

| Option | Status | Basis |
|---|---|---|
| **A** (knowing-acting gap) | **Substantial overlap / crowded** | Four or more "decodable but inert" papers exist (Yuan, Varma & Singh, Jia & Mu, Nwadike, per C-map). Kumaran shows detection is causal in verify-then-correct. 2605.05715 reports "decodable but not corrected by linear steering." What remains is the factorial reconciliation (direction type x operation x timing x origin). A reviewer may read that as incremental. |
| **B** (stage decomposition alone) | **Substantial overlap per piece; potentially novel as integration** | Brewing (depth axis), Pereira (maintenance in CoT), Guo and Karim (readout), Tang (lazy query-time state). Remaining: per-error causal assignment across update count and regimes. |
| **C** (propagation mechanism alone) | **Potentially novel** | Behaviour is established. A circuit-level account was not found, and Jia & Mu name it as future work. Risk: the result may be near-default (copy of the written value). |
| **B+C** | **Potentially novel, conditional** | Novelty sits in (i) inheritance as a stage with a mechanism, (ii) per-error causal attribution across steps, and (iii) a same-weights mode contrast on that attribution. Each individual sub-phenomenon has a close 2026 precedent. |

---

## 5. Strongest challenge: the case that B+C is not novel

1. **"Formed but not usable, and re-injection rescues it" is a 2026 genre.**
   - Brewing (code), Pereira (Hanoi CoT), Mehrafarin (GSM8K CoT), Guo (updates), Karim (binding) each have a "present, not used, rescued" result.
   - Brewing already has a four-class per-sample taxonomy that maps closely onto Unresolved = not formed, Overprocessed = formed then lost, Misresolved = wrong formation.
   - A reviewer can say B+C relabels these and moves the axis from layers to steps.
2. **"Maintenance" may be undefined.** Tang and Oh & Demberg find pretrained models reconstruct state at query time. With CoT, state is externalised into tokens and re-read with recency (Kudo). In neither regime is there an internally maintained variable to decay. The four-stage scheme may then collapse into formation-at-write plus readout-at-query.
3. **The "same pathway" result for inheritance may be trivially expected.**
   - If later steps copy the most recent written value (Kudo; Shalev Merin's 96% copy effect), finding that wrong values flow through the same copy/readout circuit is the null expectation, not a discovery.
   - Thinking-mode immunity already has a cheaper explanation offered by Sinha (prior thinking stripped; no back-reference).
4. **Mode contrast is confounded.** Qwen3 no-think leaks reasoning (2510.12680). Thinking changes token count, externalisation and the RL policy at once. Same-weights mechanistic mode contrasts already exist (2606.09662, 2608.08168).
5. **Benchmark overlap.** CICM's current/old/other labels plus k and distance knobs already implement much of the competitor attribution.

---

## 6. Remaining defensible contribution (only where evidence supports a gap)

**D1. Inheritance as a mechanistically characterised failure stage in multi-step computation**
- What to show: a path-patching or circuit account of how an earlier wrong *computed* value is consumed by later steps, compared with how a correct value is consumed.
- Evidence of the gap: Jia & Mu (FT) explicitly defer this; C-map; my searches.
- To be defensible, RC must:
  - (a) go beyond "copies the written value" by identifying what decides copy vs recompute;
  - (b) separate text-level from residual-level injection (as J plans);
  - (c) use on-policy natural errors, not only off-policy injections (Yee: injected errors overstate recovery);
  - (d) replicate in at least two families.

**D2. Per-error causal stage attribution across the number of sequential updates**
- What to show: stage shares with CIs as a function of update count, where each label is confirmed by an intervention, not a probe alone.
- Evidence of the gap:
  - A-map Q-G ("is decay a cause of errors": not adequately addressed).
  - No paper does a dose-response of stage mix against update count with causal checks.
  - Brewing varies steps but within one pass.
- To be defensible, RC must:
  - (a) define "maintenance" operationally per regime (no-CoT query-time reconstruction vs CoT externalised state), and report where the stage is undefined rather than forcing labels;
  - (b) explicitly position against Brewing's taxonomy.

**D3. Same-weights thinking vs non-thinking contrast on stage mix and inheritance**
- To be defensible, RC must control for:
  - leakage in no-think mode;
  - whether earlier thinking is kept in context (Sinha's alternative);
  - token budget, via a length-matched no-think-with-scratchpad condition.

**D4. Repair specificity head-to-head**
- What to show: stage-matched vs stage-mismatched re-injection, generic steering, prompting, and scaffolds, on fix-minus-break at matched cost, without oracle state.
- To be defensible, RC must include the controls the precedents lack: norm-matched random (Mehrafarin is the template), shuffled-item state, and wrong-stage injection. Pereira and Brewing have no such controls (Brewing's may be in the unread App. E.3).

**D5. Instrument.** Exact per-step state plus token spans plus error-origin tags, including computed-mode values that never appear in text. This is useful, but it is infrastructure, not a headline.

**What is not defensible as novel**
- "Errors can be decomposed into encoding vs readout."
- "Formed state decays during CoT."
- "Re-injecting earlier state rescues failures."
- "Thinking models resist self-conditioning."
- "Error signals are decodable but steering is inert."

---

## 7. Unresolved questions

1. **Brewing App. E.3.** Are there random or shuffled controls and sample sizes for the 47.8% figure? Read the full arXiv HTML; it was rate-limited here.
2. **Tang Fig. 8 decay values.** Are they a usable dose-response baseline?
3. **Ou 2611.17958.** Only abstract-level. How general is the name-mover propagation mechanism? If it extends to arithmetic values, D1 shrinks.
4. **Recent workshop venues.** OpenReview / NeurIPS 2026 workshops (Interpretability as a Science, MechInterp) may hold unindexed propagation-mechanism papers. They need a direct search.
5. **Citation graph.** Forward citations of Sinha 2509.09677, Jia & Mu, and Brewing were not traversed (no Scholar API). These are the most likely places for a direct competitor.
6. **Whether "maintenance" exists at all** in the chosen task families is an empirical question. A pilot (E2) would settle definability before claiming a four-stage split.
7. **2510.12680 and 2605.05715** were not re-verified by me.

---

## 8. Recommendation to the PI

**Narrow or clarify the claim, then proceed to deeper investigation.**

- Of the three options, C has the clearest verified gap (mechanism of inheritance). B is the most crowded per component, and Brewing is a direct structural precedent that must be cited and differentiated in the abstract-level claim. A is the most crowded overall.
- If B+C is kept, the defensible headline is narrower than the working title. Suggested wording for PI consideration (not adopted):

  > "In multi-step computation, wrong intermediate values are inherited through [mechanism X]; per-error causal attribution across update counts shows [stage mix], and thinking mode changes [which stage], controlling for state externalisation."

- The decomposition should be positioned as extending Brewing's within-pass taxonomy and Karim's readout taxonomy to the sequential-update axis. It should not be presented as a new idea.
- Before freezing anything:
  - (i) read Brewing App. E and Ou in full;
  - (ii) run a definability pilot for "maintenance";
  - (iii) design H2 to discriminate re-derivation from Sinha's "no back-reference / stripped history" alternative and from the trivial-copy null.
- The C-map's Jia & Mu steering figure ("0 flips in 11,556") is wrong and should be corrected wherever it was copied.

This is advice, not a decision.
