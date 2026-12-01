# RQ2-V1: Validation Testbed for Token-Axis Methods

- **Status:** design for PI review. Nothing approved beyond the 1 Dec decision to design all RQ2 experiments. No sample size, threshold or model is frozen.
- **Type:** infrastructure and positive control. **Not a standalone contribution** (novelty audit, 27 Nov).
- **Blocks:** RQ2-E1, RQ2-E3, RQ2-E8. These must not report token-axis claims until V1 passes.

## 1. Claim
- **If V1 passes:** "Our intervention designs (written-value vs source factorial, read-edge blocking, per-node causal timing) recover the true read policy and computation order in models where these are known by construction, with stated error rates."
- **If V1 fails:** "These designs cannot separate copy from recompute (or recover timing) even when the answer is known." In that case E1, E3 and E8 must be redesigned before any compute goes to them.

## 2. Question
Do the token-axis methods we plan to use (2 x 2 W x S conflict, attention-edge blocking, interchange timing, on-policy edits) recover known ground-truth pathways? With what false-positive and false-negative rates?

## 3. Why RQ2 needs this
- RQ2's "maintain and use" questions are token-axis questions: how a later position obtains a value written earlier.
- **No ground-truth benchmark exists for token-axis mechanisms** (methods audit, 27 Nov). InterpBench, Tracr and MIB validate single-pass circuits on short prompts.
- **Redundancy makes nulls uninterpretable.** Under OR-redundancy, noising finds neither route (Heimersheim & Nanda 2024). Self-repair hides necessity (McGrath 2023; Rushing & Nanda 2024).
- Readability layer and necessity layer differ (Jiang 2606.00926, ABSTRACT).
- So V1 calibrates what a "copy weight" or a "timing" estimate means before we trust it on Qwen3.

## 4. Closest prior work
- Shalev Merin 2610.28498 (ABSTRACT): validates its own clamp and minimal-pair tests on small transformers with known answers.
- InterpBench (Gupta et al. 2407.14494); Tracr (Lindner et al. 2301.05062): compiled or SIIT-trained known circuits.
- MIB (Mueller et al. 2504.13151): method benchmarking for circuit and variable localisation.

## 5. Benchmarks and testbed models

### 5.1 Known-pathway models (three constructions; choose at least two)
| Construction | How the pathway is made known | Strength | Weakness |
|---|---|---|---|
| **A. Data-forced small transformers** | Train 4 to 8 layer models from scratch on D-GEN variants where only one route can solve the task: copy-only (source removed after writing), recompute-only (written value randomised during training so it is uninformative), mixture (route chosen by a per-item marker) | Realistic training; closest to Wu, Geiger & Millière's setup | Route is known behaviourally, not weight-level |
| **B. Compiled (Tracr / RASP)** | Compile a program that reads either the written token or the operands | Exact ground truth | Weights unlike trained models |
| **C. Planted pathways in a pretrained model** | Fine-tune a small pretrained model (Qwen3-1.7B) with copy-only or recompute-only data, then verify the route with ablation of the other input | Closest to the target regime | Ground truth weaker; risk of residual mixture |

### 5.2 Tasks
D-GEN chains with single-token values: write step `a = b + c`, later read step `d = a * 2`. Dials: write-to-read distance; number of copies of `a`; presence of operands near the read.

## 6. Design

### 6.1 Methods under test
1. **W x S factorial** (E1's core): edit the written value, the source operands, both, or neither.
2. **Read-edge blocking:** attention suppression from the read position to the written token vs to the operands.
3. **Interchange timing** (E3's core): earliest (layer, position) at which a donor's value transfers.
4. **On-policy vs off-policy edits:** for construction C only.

### 6.2 Outcomes
- Estimated copy weight versus true route, per item and per model.
- Timing error in layers and positions.
- **False-positive rate:** the method claims copy in a recompute-only model.
- **False-negative rate:** the method misses copy in a copy-only model.
- Behaviour under redundancy (two copies).

### 6.3 Controls
- Random-direction patches; random-site patches.
- Random-init model of the same architecture.
- Mixture models with known mixing proportion (sweep 0, 0.25, 0.5, 0.75, 1).

## 7. Analysis and pass criteria (thresholds set by PI)
- Calibration plot: estimated vs true copy weight over the mixture sweep.
- **Proposed pass criterion:** monotone calibration, with absolute error below a PI-set margin. Both FP and FN rates below PI-set ceilings for single-copy items.
- Redundant items are reported separately (expected to fail single-route tests by design).
- **If construction A and C disagree,** report both; E1's claims are then scoped to the agreeing regime.

## 8. Tooling
- PyTorch / HF training scripts for the small models.
- Tracr for construction B.
- nnsight for interventions, with the same `interventions/` modules E1 and E3 will use. **The point is to validate the exact code, not a reimplementation.**

## 9. Compute (INFERENCE)
- Small models (about 10M to 50M parameters): minutes to an hour each on one A100.
- Construction C fine-tunes at 1.7B: 1 to 3 hours.
- **Total:** about 3 to 6 A100-hours (about ₹250 to 500).

## 10. Risks and alternative explanations
- **Toy-to-real gap:** passing V1 is necessary, not sufficient. Add the natural-model positive control from the index (Kudo-style written-value dominance on Qwen3-8B).
- **Training may not produce a pure route.** Verify purity by behavioural tests (remove the other input and check failure) before using a model as ground truth.
- **Compiled weights are atypical.** Use B only as a sanity check.

## 11. Dependencies
- Needs D-GEN and the `interventions/` modules.
- Runs right after the compatibility gate.

## 12. PI decisions
1. Which constructions (A, B, C) to build.
2. Pass criteria: calibration margin, FP and FN ceilings.
3. Whether V1 results are reported in a paper's appendix (recommended) or kept internal.
