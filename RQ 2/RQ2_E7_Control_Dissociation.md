# RQ2-E7: Control Components (Trajectory Influence vs Accuracy Necessity)

- **Status:** design for PI review. Nothing frozen.
- **Register (29 Nov, Proposed):** **REJECT** (replication only). Kept by PI decision (1 Dec) under the narrowed claim below (X-6).
- **Novelty (27 Nov):** localisation is likely established; the dissociation has substantial overlap.
- **Cost:** the most expensive RQ2 experiment (resampling).

## 1. Claim
If supported:
> "Components reported to control verification, backtracking and stopping in reasoning models change the reasoning trajectory far more than they change correctness. Their effect on accuracy is confined to [hard items / none]."

This is measured as two separate estimands on the same items and components.

**The contribution is the dissociation with item-level controls, replicated on components localised by others.** Localisation itself is not claimed.

## 2. Research question and hypotheses
**Question:** When a control component is removed or steered, does correctness change, or only the trajectory?

| ID | Hypothesis | Prediction |
|---|---|---|
| H7a | Control components are trajectory-dominant | Large Δtrajectory, Δaccuracy within the margin on easy and medium items |
| H7b | Accuracy necessity is difficulty-dependent | Δaccuracy is non-zero only on hard items (consistent with Jia & Mu's difficulty effect) |
| H7c (competitor) | Components are load-bearing | Δaccuracy scales with Δtrajectory |

## 3. How it serves RQ2
- **RQ2 part:** *control and routing*: what decides what is computed next.
- **Taxonomy IDs:** C4 behaviour scheduling; C8 stop/continue.
- **RQ3 link:** verification and detection versus correction.
- **RQ4 link:** whether steering control components can improve reliability (the programme's "models that catch and fix their own mistakes").

## 4. Closest prior work (components to replicate)
| Paper | Component | Model |
|---|---|---|
| Venhoff et al. 2506.18167 (FULL) | Backtracking, uncertainty and example-testing steering vectors | R1-Distill Qwen-1.5B/14B, Llama-8B |
| Venhoff, Arcuschin et al. 2510.07364 (FULL) | Behaviour timing; bias-only 76.8 vs full 84.4 on MATH500 | Qwen2.5-32B base vs QwQ-32B |
| Lee et al. 2504.14379 (ABSTRACT) | About three previous-token heads disable self-verification | CountDown R1-style model |
| Scalena et al. 2606.13603 (ABSTRACT) | Commitment boundary well before trace end | Reasoning models |
| Zhao et al. 2510.24941 (ABSTRACT) | Decorative steps (True Thinking Score) | Several |
| Koh et al. 2609.03633 (FULL) | Injected end-of-thinking regenerated up to 33.9%; attention bias reduces it | R1 distills, Qwen3-14B, QwQ-32B |
| Zulaika et al. (ICML 2026; ID unverified) | "Backtracking decorative" | **Do not cite beyond the abstract** |

## 5. Benchmarks and ground truth
- **C-SEARCH:**
  - Countdown (Stream of Search generator; solver-verified expressions);
  - ZebraLogic (SAT-solver-verified grids; logged propagation);
  - MATH-500 (named split) as the external arm, same as Venhoff and Bogdan.
- **Difficulty strata:** Countdown operand count and target distance; Zebra grid size; MATH level.
- **Ground truth:** final answers by solver or program check.
- **Trajectory annotation:** rule-based detectors for backtrack, verify and stop events (keywords plus structural checks: re-computation of an earlier expression; explicit check of a candidate). **No LLM labels** (programme rule). Detector precision is audited by the PI on a sample.

## 6. Models
- **Replication models** must match the source papers: R1-Distill-Qwen-14B and/or R1-Distill-Llama-8B (Venhoff; Bogdan).
- **Primary RC model arm:** Qwen3-8B thinking on, with components re-localised using the same published method.

## 7. Design

### 7.1 Components and interventions
1. **Replicate localisation:** reproduce each source paper's vector or heads with its method. This is the positive control: the published Δtrajectory must reproduce.
2. **Interventions per component:**
   - ablation (mean and resample, two types);
   - steering at ±α (dose-response);
   - for stop: an attention bias on the end-of-thinking token (Koh).
3. **On-policy resampling:** n rollouts per item per condition from fixed prefixes (n to be set by power simulation).
4. **Trajectory-matched comparison:** compare accuracy on rollouts with equal trace length (within ±10%) across conditions. This isolates accuracy effects not explained by length.

### 7.2 Measurements (two estimands, kept separate)
- **Δaccuracy:** pass@1 difference, item-clustered.
- **Δtrajectory:** change in backtrack / verify / stop event rates and in trace length.
- **Ratio and stratified effects** by difficulty.

### 7.3 Controls
- Random direction (norm-matched).
- Random heads (layer-matched).
- Prompt-only baseline ("double-check your work").
- Compute-matched sampling baseline (self-consistency at equal tokens).

## 8. Analysis plan
- **Model:** mixed-effects for Δaccuracy and Δtrajectory jointly, with item random effects; difficulty × condition interaction.
- **Falsification:**
  - H7a fails if Δaccuracy is outside the equivalence margin on easy and medium items.
  - H7b fails if the difficulty interaction is null.
  - H7c is supported if Δaccuracy tracks Δtrajectory across doses.
- **Replication gate:** if a source paper's Δtrajectory does not reproduce, that component is reported as a failed replication and excluded from the dissociation.

## 9. Tooling
- vLLM with steering hooks (or HF generate with nnsight for interventions).
- Rule-based event detectors.
- `interventions/steer.py`, `attn_block.py`.
- Mixed models.

## 10. Compute (INFERENCE)
- Resampling dominates: items × conditions × rollouts × long traces.
- **Total:** about 20 to 35 A100-hours (₹1,700 to 2,950), even at reduced scale (14B models, capped trace length).
- **This is the largest single cost in RQ2.**

## 11. Risks and alternative explanations
- **Event-detector validity:** keyword detectors may miss implicit verification. Audit precision and recall on a PI-annotated sample.
- **Off-manifold steering** produces generic degradation. Use random-direction controls and dose-response.
- **Pre-emption:** Scalena, Zhao and Zulaika already argue "decorative". The defence is the controlled two-estimand design on replicated components with difficulty strata.

## 12. PI decisions
1. Keep after the cheaper experiments, or defer (X-6)?
2. Replication model(s): R1-Distill-Qwen-14B, R1-Distill-Llama-8B, or both?
3. Which components: steering vectors only, or also verification heads (Lee)?
4. Rollout count (after power simulation) and trace-length cap.
