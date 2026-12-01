# RQ2-E1: Read Policy on the Token Axis (Copy, Recompute, Shortcut, Pre-commitment)

- **Status:** design for PI review. Nothing frozen.
- **Register (29 Nov, Proposed):** MODIFY. Merge into PROG-E1 as the correct-run baseline. Do not claim "written value vs source" alone (DR-14).
- **Novelty (27 Nov):** substantial overlap behaviourally; potentially novel in the narrowed mechanistic form below.
- **Shares** items, models and code with PROG-E1 and RQ1-E1 (decision X-1).
- **Requires** RQ2-V1 to pass.

## 1. Claim
If supported, the paper-level claim is:
> "When a later step needs a value the model has already written, its dependence splits into measurable weights on:
> - (a) the written token (copy);
> - (b) the source operands (recompute);
> - (c) a shortcut that skips the intermediate;
> - (d) an answer committed before the step.
>
> The weights vary per item with write-to-read distance, step difficulty, redundancy and thinking mode. We localise the attention edge that implements the copy route."

If the main hypothesis fails, the claim becomes: "Read policy is item-level discrete (bimodal), not a mixture."

## 2. Research question and hypotheses
**Question:** On correct natural runs, how does a later dependent step obtain a value already written in the trace?

| ID | Hypothesis | Prediction |
|---|---|---|
| H1a | Copy weight rises with step difficulty and falls with write-to-read distance | Interaction of difficulty and distance on the W weight |
| H1b | Jia & Mu's "bypass" splits into recompute-from-source (easy steps) and pre-committed answer (hard steps) | When W and S are both edited, the residual dependence correlates with a pre-commitment probe on hard steps |
| H1c | Thinking-on runs rely more on copy than thinking-off runs on the same items | W weight higher in thinking-on runs |
| H1d (redundancy) | W weight rises with the number of written copies of the value | Dose-response in copy count (Kang et al.: one copy edited moves 9.4 to 21.1%, both 100%) |

**Competing explanations:** R1 copy; R2 recompute; R3 shortcut; R4 pre-commitment or backward derivation; R5 per-item mixture.

## 3. How it serves RQ2
- **RQ2 part:** *maintain and use.* This is the central read operation that links a stored intermediate to its later use.
- **Taxonomy IDs:** R1 to R5; Y1/Y2 (redundancy) via CoAx.
- **RQ1 link:** RQ1-E1 asks in what format the value sits at the read site (pointer vs payload). RQ2-E1 asks which source the read draws on.
- **RQ3 link:** PROG-E2 runs the same factorial on the model's own wrong values. RQ2-E1 is its correct-run reference.
- **RQ4 link:** the localised read edge is a candidate intervention site.

## 4. Closest prior work and novelty boundary
| Paper | What it shows | What E1 adds |
|---|---|---|
| Kudo et al. (Findings EACL 2026) | Written values drive later steps with recency; family-dependent | Source conflict; P channel; per-item weights; program traces |
| Bhupatiraju & Nyaupane 2609.27038 (ABSTRACT) | 76.9% of stated steps are load-bearing in Qwen3-4B | Splitting the non-load-bearing remainder into recompute vs pre-commitment |
| Zhu, Wang & Sui 2505.04955 (FULL) | 73.8% swaps propagate; failures are shortcut or reconstruction | Pretrained model, not a format-finetuned one; read-edge localisation |
| Jia & Mu 2609.25366 (ABSTRACT) | Bypass vs propagate tracks difficulty | Decomposing bypass |
| Cox et al. 2603.01437 (ABSTRACT) | Answers often pre-committed before CoT | Pre-commitment as a covariate per step |
| Kang et al. (submitted, COLM 2026) | Copy agreement; attention routing suppresses edited values | Redundancy dose-response on natural correct runs |

**Novelty boundary:** E1 is not new unless it delivers all three: (a) an independent source manipulation that splits "bypass"; (b) continuous per-item weights; (c) a localised read path.

## 5. Benchmarks and ground truth
- **Primary diagnostic:** D-GEN chains with controlled distance, copy count and difficulty; single-token values.
- **Flagship generality arm:** F-EXEC (CRUXEval / LiveCodeBench-exec / REval programs), parseable `line: var = value` traces; mechanistic subset limited to single-token values.
- **Ground truth:** executor values and dependency edges. Each target edge is a pair: write step w (value v, sources S) and consumer step c.
- **Collision rule:** f(v') must differ from f(v), from f(S') and from common single-slip answers. Otherwise copy and recompute make the same prediction and the item is dropped.
- **Item schema (per edge):** item id, source benchmark id, v, sources, consumer op, distance, copy count, difficulty (depth and operand size), thinking flag, token positions of write and read.

## 6. Models
- Qwen3-8B, thinking on and off (same weights).
- Second family for replication (X-5).
- Development on Qwen3-1.7B / 4B.

## 7. Design

### 7.1 Units and selection
- **Unit:** a dependency edge on a correct natural run (the model wrote v correctly and later consumed it).
- **Runs:** generated once with vLLM and stored.
- **Mode comparison:** item-matched across modes. An edge enters the mode comparison only if both modes produced it correctly.

### 7.2 Interventions (teacher-forced replay unless stated)
| Arm | Manipulation | Copy predicts | Recompute predicts | Pre-commitment predicts |
|---|---|---|---|---|
| W | Replace the written v with v' (same token length) | f(v') | f(v) | answer unchanged |
| S | Replace the source operands so they imply v'' (trace kept) | f(v) | f(v'') | answer unchanged |
| W+S | v' written, sources imply v'' | f(v') | f(v'') | unchanged |
| P | Transplant the pre-write activation state from a donor run with v' (positions before v is written) | depends on format (RQ1) | | |
| Block-W | Suppress attention from consumer to the written token | output degrades | unchanged | unchanged |
| Block-S | Suppress attention from consumer to source tokens | unchanged | degrades | unchanged |
| Copies | Insert or remove an extra written restatement of v (1, 2, 3 copies) | W weight rises | | |

- **On-policy arm:** resample from the prefix until the model itself writes v' (where reachable). This tests whether off-policy edit artefacts drive the results (Macar et al. 2025: off-policy edits give "no effect" 24.5 to 27.6% vs 11.4% on-policy).
- **Free-running arm:** continue generation after the W edit. Record whether the model repairs, follows or ignores the edit, using program checks.

### 7.3 Measurements
- **Primary:** logit difference at the consumer's value token between the copy-, recompute- and unchanged-predicted values, per arm.
- **Per-item weights:** fit a three-component model (W, S, residual) to the four factorial cells. Report each weight with a bootstrap interval.
- **Covariates:**
  - pre-commitment probe score at the consumer step: a linear probe on the final-answer value, trained on a separate split (Cox-style);
  - no-CoT solvability of the item.
- **Robustness:** CoAx co-ablation of candidate backup heads on the read edge.

### 7.4 Controls and baselines
- Random-token edit of equal length.
- Edit of a non-dependency value.
- Random-direction activation patch, norm-matched.
- Unrelated-item donor for P.
- Renaming (tests the lexical route).
- Position shift (tests the positional route).
- Perplexity of edited traces (plausibility match).
- Random-init model through the same pipeline (for any learned subspace).

## 8. Analysis plan
- **Estimands:**
  - the mean W, S and residual weights;
  - their dependence on distance, difficulty, copy count and mode.
- **Model:** mixed-effects regression of weight on moderators, with item random effects; item-clustered bootstrap.
- **Shape test:** is the per-item weight distribution unimodal (mixture) or bimodal (discrete strategies)? Use a dip test plus a two-component mixture fit. Pre-register this choice.
- **Multiple comparisons:** moderators are pre-declared. Exploratory layer and edge sweeps use FDR control.

**Falsification:**
- H1a fails if the difficulty × distance interaction is within a PI-set equivalence margin.
- H1b fails if, on hard steps, the residual is not associated with the pre-commitment probe beyond difficulty.
- H1c fails if mode differences sit within the equivalence margin.
- H1d fails if there is no monotone dose-response in copy count.

**Interpretation gates:**
- V1 passed.
- Kudo-style positive control passed.
- Replay fidelity above 99%.

## 9. Tooling
- vLLM (generation)
- nnsight (W/S/P patching, attention suppression)
- `parser/collision_rule.py`
- `interventions/coax.py`
- statsmodels
- Logit lens only to choose P sites on the discovery split.

## 10. Compute (INFERENCE)
- Generation: 2 to 4 h.
- Replay factorial: 4 cells plus 3 blocks plus copies, at about 2k tokens.
- **Total:** about 12 to 20 A100-hours (₹1,000 to 1,700). The F-EXEC arm adds the most.

## 11. Risks and alternative explanations
- **Edit detection:** the model notices an implausible edit and recomputes, which looks like recompute. Mitigations: the on-policy arm; plausibility matching; the free-running arm reports explicit corrections.
- **Format-induced copying:** a trace template may train copying. Mitigation: two prompt formats.
- **Distance confounded with position and length.** Mitigation: padding with neutral statements at fixed length.
- **Multi-token values in F-EXEC:** use the mechanistic subset only.
- **P arm null** (Dalton's internal interventions failed): pre-declared fallback to W/S plus blocking.

## 12. PI decisions
1. Merge with PROG-E1 and RQ1-E1 (X-1)?
2. Include the P arm, or keep it in RQ1-E1 only?
3. Equivalence margins and the shape-test choice.
4. Is the F-EXEC arm in the first run or a later generality run?
