# RQ2-E5: Internal Depth vs Externalisation Point

- **Status:** design for PI review. Nothing frozen.
- **Register (29 Nov, Proposed):** **REJECT for now** (substantial overlap). Kept by PI decision (1 Dec) under the narrowed claim below. Decision X-6 asks whether to keep it after the cheaper experiments.
- **Novelty (27 Nov):** substantial overlap. The behavioural core is covered by Kurtulush 2608.09942 and Xu et al. 2604.06427. Only the per-item mechanistic link is open.

## 1. Claim
If supported (narrowed):
> "On tasks with controlled serial depth, the deepest intermediate a model computes causally inside one forward pass (thinking off) predicts, item by item, the first intermediate the same model writes down when thinking is on. Surface difficulty cues do not explain this beyond internal depth."

**Not claimed:** "models have a latent depth ceiling" (known) or "depth does not scale with difficulty" (known: Csordás; Hu et al.).

If null: "Externalisation is driven by surface difficulty or formatting habits, not by internal capacity."

## 2. Research question and hypotheses
**Question:** Does the model write down intermediates where its single-pass computation runs out?

| ID | Hypothesis | Prediction |
|---|---|---|
| H5a | Externalisation tracks internal depth | Per-item internal depth D_int predicts the first written intermediate index beyond surface cues |
| H5b (competitor) | Surface-cue driven | Prompt length and number of mentioned quantities predict externalisation as well as D_int does |
| H5c (competitor) | Habit driven | Thinking mode writes all intermediates regardless of depth |

## 3. How it serves RQ2
- **RQ2 part:** *maintain*, and the division of labour between depth and tokens. This is the dossier's core synthesis: serial depth seems to come from the token axis.
- **Taxonomy IDs:** K4 token-serial composition; depth allocation (C-family adaptive compute).
- **RQ1 link:** RQ1 O2 (division of labour between trace and activations); X3.
- **RQ3 link:** errors should appear where internal depth is exceeded.
- **RQ4 link:** latent-depth extension by training (Ashuach et al. 2611.31015).

## 4. Closest prior work
| Paper | Covers | Gap |
|---|---|---|
| Kurtulush 2608.09942 (ABSTRACT) | Preregistered; no-CoT accuracy falls with per-item serial depth; CoT flat | No mechanism; depth estimated, not controlled |
| Xu et al. 2604.06427 (ABSTRACT) | Controlled latent steps; ceiling about 5 (Qwen3-32B fine-tuned) to 7 (frontier, few-shot) | No per-item link to externalisation |
| Csordás et al. 2505.13898 (FULL); Hu et al. 2512.14064 (ABSTRACT) | No adaptive depth | Item-level |
| Yang et al. 2505.14530 (FULL partial) | Layer-wise subtask scheduling for two-step composites | Externalisation |
| Ashuach et al. 2611.31015 (ABSTRACT) | Auxiliary loss gives at least 5x deeper latent reasoning; computation finishes before CoT | Pretrained model without the auxiliary loss |

## 5. Benchmarks and ground truth
- **P-PATH:** path-finding with controlled latent steps (Xu et al. design re-generated); serial depth 1 to 8.
- **D-GEN DAGs** with exact serial depth (longest dependency path) decoupled from surface size:
  - **long but shallow:** many independent quantities, depth 2;
  - **short but deep:** few quantities, depth 6.
- **GSM-Symbolic arm:** known template depth (external validity).
- **Ground truth:** exact depth per item; intermediate values per node.

## 6. Models
- Qwen3-8B, thinking off and thinking on, same weights.
- Item-matched. Mode-dependent item failure is handled by analysing items correct in the relevant mode.
- Second family with a thinking toggle (Olmo 3 7B Think's no-think behaviour must be verified).

## 7. Design

### 7.1 Measuring internal depth D_int (thinking off)
For each node at depth d, run an interchange from a donor that differs only in that node. D_int = the largest d at which the swap moves the final answer in the predicted way (computational-role evidence), using E3's timing machinery.

### 7.2 Measuring the externalisation point (thinking on)
- Parse the trace and align it to executor nodes.
- E_idx = depth of the first intermediate written.
- Also record which intermediates are skipped (never written).
- **Filler arm:** thinking on with filler tokens only, to separate compute positions from content.

### 7.3 Controls
- Surface covariates: prompt length; number of quantities; number of operations; lexical difficulty.
- Random-donor patches.
- Two prompt formats (to test the habit explanation).

## 8. Analysis plan
- **Estimand:** the partial association between D_int and E_idx, controlling for surface covariates.
- **Model:** mixed-effects ordinal regression with item random effects.
- **Falsification:**
  - H5a fails if adding D_int to a surface-only model does not improve held-out prediction of E_idx beyond a PI-set margin.
  - H5c is supported if E_idx is constant (always the first node).

## 9. Tooling
- P-PATH and D-GEN depth modules.
- vLLM (both modes).
- nnsight (interchange).
- `parser/value_alignment.py`.
- Mixed models.

## 10. Compute (INFERENCE)
- Item-matched generation in two modes, plus a filler arm.
- Interchange per node per item.
- **Total:** about 12 to 20 A100-hours (₹1,000 to 1,700).

## 11. Risks and alternative explanations
- **Formatting habit:** Qwen3 thinking mode may write everything. Then E_idx has no variance, the experiment is uninformative, and H5c holds trivially.
  - **Pilot gate:** check E_idx variance on 50 items before full compute.
- **D_int depends on the interchange method.** Requires V1-style validation of timing.
- **Overlap risk:** reviewers may see this as confirmatory of Kurtulush and Xu. The per-item mechanistic link must be the headline.

## 12. PI decisions
1. Keep, defer or drop after the E_idx-variance pilot (X-6).
2. Depth range and surface-decoupling design.
3. Second family with a usable thinking toggle.
