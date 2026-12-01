# RC RQ1 E6: Representation Across Models and Training Regimes

Dec 1, 2026 · @Adya

## Status and how to read this

E6 is a proposal, deferred until E1 gives a stable measurement on one model. It is planned as inference-only first. Only RQ1-PI-01 is approved: all six experiments stay in the registry. Nothing is frozen and no compute has been spent.

- **Source:** RC\_RQ1\_Experimental\_Design\_2026-11-29 (section 5.6), the 25 Nov Model Selection Report, the synthesis (DR-05) and the literature audit.
- **Labels:** ESTABLISHED, PROPOSED, NEW RECOMMENDATION, UNRESOLVED, APPROVED (defined in the E1 doc).
- **Why E6 must wait:** it compares a measurement across models. If the measurement is not reliable on one model, differences between models cannot be interpreted.

## The claim, the question and the link to RQ1

E6 asks whether the representations found in E1 to E4 exist before post-training, change with instruction and reasoning training, and are shared across architectures.

**Question (PROPOSED):** are the representations found in E1 to E4 present before instruction tuning, changed by instruction tuning and reasoning training, made more causally important by intermediate-state supervision, and shared across architectures?

**Claim being tested:** the E1 test battery (route weights, pointer vs payload, P channel) gives the same or different answers across matched checkpoints. Any difference holds up after controlling for capability, format, tokenizer and thinking mode.

**Claims we could make:**

- "The computed-value format is already present in the base model; post-training re-weights it."
- Or: "It appears only after reasoning training."
- Or: "It differs between attention-only and hybrid architectures."

**What E6 cannot claim:** that a difference between two models is caused by training regime alone, unless the confounds below are controlled.

| RQ1 dimension | E6's contribution |
| --- | --- |
| Information, format, organisation | Generality and emergence of the E1 to E4 answers |
| Programme link | Feeds the "formation of computational abilities during training" theme in the Project description |

## What is known and what is open

Post-training mostly re-weights or repurposes existing machinery. The format of computed values across training stages has not been studied.

| Finding | Status | Source |
| --- | --- | --- |
| Fine-tuning enhances existing entity-tracking circuits | Reported | Prakash et al. 2402.14811, ICLR 2024 (abstract) |
| Reasoning fine-tuning repurposes a base-model backtracking direction | ESTABLISHED (one pair) | Ward et al. 2507.12638 (full) |
| Carry decodability is similar across Olmo-3-7B SFT and RLVR checkpoints while accuracy differs | Reported | Dalton 2611.13552 (read in full per 29 Nov; abstract per 27 Nov RQ4 dossier, so this needs reconciling) |
| Running-state supervision makes a written state causally used where pretrained and answer-only models are at chance | Reported (preprint) | Shih, Winnicki & Darve 2606.29522 (full) |
| RL updates touch a small subnetwork (68.5% to 96.0% of parameters unchanged) | Reported | Mukherjee et al. 2505.11711 (full) |
| Kudo's written-value dependence is family-dependent (strongest in Qwen) | ESTABLISHED | Kudo et al., Findings EACL 2026 (full) |

**Open (UNRESOLVED):**

- Whether computed-value format (E1), carriers (E2) or dependency codes (E4) differ by training stage or architecture.
- **Read-depth conflict on Dalton:** the 27 Nov RQ4 dossier labels it ABSTRACT; the 29 Nov design doc labels it full. This must be resolved before citing.

## Competing hypotheses

Four hypotheses differ on when the computed-value format appears and what changes it (PROPOSED).

| ID | Hypothesis | Prediction |
| --- | --- | --- |
| H6-1 Present at base | The format exists in base models; post-training re-weights it | Same route weights in base and post-trained models on matched items |
| H6-2 Created by post-training | Instruction or reasoning training creates the format | E1 test fails at base and passes after |
| H6-3 Written state becomes more used | Reasoning training increases dependence on W | W route weight rises across Olmo 3 stages |
| H6-4 Architecture-specific | Hybrid models hold computed values as content in recurrent state | Payload routes dominate in recurrent layers; pointer routes in attention layers |

**Optional supervision hypothesis (only if a training arm is approved):** running-state supervision (Shih et al. style) shifts the route toward W and makes it more causally important than answer-only training on the same data.

## Models, checkpoints and datasets

E6 reuses E1's (and optionally E4's) item battery unchanged. The new ingredient is the set of matched checkpoints. The final model choice is the PI's.

| Comparison | Checkpoints | Why | Caveats |
| --- | --- | --- | --- |
| Training stage within one recipe | Olmo 3 7B: base, SFT, DPO, RLVR (Think) | Same data lineage, open data, stage checkpoints | Weaker reasoning; digits grouped in threes |
| Base vs post-trained, same family | Qwen3-8B-Base vs Qwen3-8B (thinking on/off) | Primary candidate; thinking toggle | Post-training data closed |
| Reasoning distillation | Llama-3.1-8B base and instruct vs R1-Distill-Llama-8B | Matches the Ward et al. pair | Different data and format |
| Intermediate-state supervision (optional) | Small LoRA replication of Shih et al. on D-GEN | Only controlled test of "supervision makes state used" | Training cost |
| Architecture | Olmo 3 7B vs Olmo Hybrid 7B (same recipe, Gated DeltaNet) | Only clean architecture contrast found | Hybrid tooling prefill-only; Think model at SFT stage only (25 Nov report) |

**Datasets:**

- D-GEN items from E1, plus E4's reactive items if E4 succeeds.
- The F-EXEC subset for realism.
- Values must be single tokens in every compared tokenizer, or follow a stated multi-token rule.

**Checkpoint availability:** listed in the 25 Nov Model Selection Report. Revision hashes must be pinned and re-checked before use.

## Tools and methods

E6 adds no new interpretability method. It runs E1's validated battery per checkpoint and adds tools for comparing checkpoints.

| Method | What it measures | What it can show | What it cannot show |
| --- | --- | --- | --- |
| E1 battery per checkpoint | Route weights; pointer vs payload; P channel | Whether the format differs across checkpoints | Why, without confound control |
| Site re-localisation by relative depth | Sites per model; pre-registered relative-depth sites and re-localised sites both reported | Robustness of comparisons to layer mismatch |  |
| Cross-model activation patching (CMAP, Prakash et al. 2024) | Patch states from a later checkpoint into an earlier one at matched sites | Whether the later checkpoint's representation works in the earlier one | Applies only within one architecture and width |
| Matched-format controls | Base models get plain-text prompts; instruct models also get plain text | Separates format effects from training effects |  |
| Capability-matched item sets | Items solved by all compared checkpoints | Removes item-selection confounds | Generalisation to hard items |
| Hybrid-state hooks (if H6-4 is tested) | Recurrent-state patching | Payload in recurrent state | Needs custom tooling |

## Design, step by step

E6 runs in five steps after E1 passes, starting with the cheapest within-recipe comparison (PROPOSED).

1. **Entry gate.** E1 positive controls pass, and a route beats controls on the primary model. Without this, E6 does not start.
2. **Capability and format check per checkpoint.**
   - Measure accuracy on the battery.
   - Build the set of items solved by all compared checkpoints, and report the full set separately.
3. **Within-recipe comparison (Olmo 3 stages).**
   - Run the E1 battery at each stage with sites by relative depth and re-localised.
   - Test H6-1 to H6-3.
4. **Base vs post-trained (Qwen3-8B), and distillation pair (Llama vs R1-Distill).** The same battery, with matched-format prompts.
5. **Optional arms (PI decision).**
   - Architecture contrast (Olmo Hybrid) for H6-4.
   - Small supervision arm on D-GEN.

**Comparability rules:**

- Same items and prompts where possible; record chat templates.
- A format difference between base and instruct models is itself a confound and needs a matched-format control.
- Same tokenizer within a family. Across families, use values that are single tokens in both, or a stated multi-token rule.
- Report accuracy differences alongside mechanistic ones.

**Variables:**

| Kind | Variables |
| --- | --- |
| Independent | Checkpoint (stage); model family; architecture; thinking mode; prompt format; optional supervision type |
| Dependent | E1 route weights; pointer-swap outcomes; P-channel effect; accuracy; CMAP transfer success |

**Confounds to control:**

| Confound | Control |
| --- | --- |
| Data differences | Within-recipe Olmo comparison first |
| Prompt format | Matched-format prompts |
| Capability (weaker models fail items) | Capability-matched item sets |
| Tokenizer | Single-token values in all compared tokenizers |
| Thinking mode and length | Same mode and length-matched items |

**Statistics:** mixed-effects models with checkpoint as a fixed effect and item random effects; contrasts between adjacent stages; TOST for "no change" claims.

**Establishing emergence or change:** the E1 (or E4) test passes in the later checkpoint and fails in the earlier one, with positive controls passing in both, on capability-matched items. Differences between two models do not by themselves show a training-regime effect.

**Falsification:**

- **H6-2 rejected** if route weights at base are within the margin of the post-trained model on matched items.
- **H6-3 rejected** if W route weight does not increase across Olmo stages beyond the margin.
- **H6-4 rejected** if route patterns in the hybrid match the attention-only model.

**What results would mean:**

| Result | Meaning |
| --- | --- |
| Format present at base | Pretraining builds it; post-training only re-weights |
| Format appears at a stage | Identifies which training step creates computed-state handling |
| W dependence rises with RLVR | Reasoning training makes written state load-bearing |
| Hybrid differs | Architecture shapes where computed values live |

## What we must build, compute and cost

Inference-only E6 costs about 10 to 20 A100-40GB hours (₹840 to ₹1,680) once E1's battery exists. The optional supervision arm adds training cost, which has not been estimated.

**Engineering (needs PI approval before any starts):**

1. Checkpoint loader with pinned revisions for Olmo 3 stages, Qwen3-8B-Base/Qwen3-8B, and Llama/R1-Distill.
2. Relative-depth site mapping and per-model re-localisation.
3. Matched-format prompt templates.
4. CMAP implementation within one architecture.
5. Optional: recurrent-state hooks for Olmo Hybrid; LoRA supervision pipeline.

| Part | A100-40GB hours | ₹ |
| --- | --- | --- |
| Inference-only comparison across stages | 10 to 20 | 840 to 1,680 |
| Optional supervision arm | UNRESOLVED |  |
| Optional hybrid arm | UNRESOLVED (custom tooling) |  |

**Feasibility:** medium. Comparisons are cheap once E1's battery is stable; checkpoint storage and loading add engineering.

## Risks, novelty, links and PI decisions

E6's main risk is confounding: data, format, tokenizer, length and capability all differ between checkpoints. Its value depends entirely on E1 producing a stable measurement.

| Risk | Mitigation |
| --- | --- |
| Training-stage confounds | Within-recipe comparison; matched items, formats and tokens |
| E1 measurement unstable | Do not start (entry gate) |
| Novelty overlap with Dalton (same Olmo 3 stages) | Focus on computed-value format and pointer/payload, which Dalton's abstract does not cover |
| Hybrid tooling immature | Optional arm only |
| Training arm consumes budget | Inference-only first; training is a PI decision |

**Novelty:**

- Dalton covers decodability and behaviour across Olmo stages for carries.
- Prakash and Ward cover circuits and directions.
- The format of computed values across training stages was not found.
- Novelty is medium; pre-emption risk is medium.

**Relationship to the other experiments:**

- **E1:** supplies the battery (required).
- **E4:** supplies the dependency battery (optional).
- **E2:** carriers could be compared across stages.
- **RQ4:** if a stage creates the format, that stage's change is a candidate target for interventions.

**Open conflict:** synthesis DR-15 defers stage checkpoints to a later paper; the RQ1 design keeps E6 as a deferred Study C. These are compatible if E6 waits. The PI decides.

**Decisions for the PI:**

- [ ] Accept E6 as deferred Study C, inference-only first (RQ1-D6)
- [ ] Include a small supervision (training) arm, or stay inference-only
- [ ] Include the Olmo Hybrid architecture contrast
- [ ] Which comparisons first: Olmo stages, Qwen base vs post-trained, or Llama vs R1-Distill
- [ ] Resolve the Dalton read-depth conflict before citing
