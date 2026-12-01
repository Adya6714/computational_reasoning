# RQ2-E4: Fixed-Operand Operation Swap (Per-Step Operation Selection)

- **Status:** design for PI review. Nothing frozen.
- **Register (29 Nov, Proposed):** DEFER.
- **Novelty (27 Nov):** potentially novel in the narrow form. Qu & Gomes 2609.17804 localise an "Operation Planning" stage but never swap the operation with fixed operands.
- **Cost:** one of the two cheapest RQ2 experiments.

## 1. Claim
If supported:
> "Inside multi-step computation, there is an interchangeable operation variable in mid layers. Swapping it while holding operands fixed makes the model execute the donor's operation (op'(a, b) instead of op(a, b)). The same variable transfers across steps of a trace, so it behaves like a reusable operation code rather than a token-bound operator identity."

If null: "Operation identity is fused with operands or bound to the operator token," which means no abstract operation variable exists.

## 2. Research question and hypotheses
**Question:** Is there a per-step operation variable that can be swapped independently of operands, and is it shared across steps?

| ID | Hypothesis | Prediction |
|---|---|---|
| H4a | An abstract operation variable exists in mid layers | Interchange at some site yields op'(a, b) above control |
| H4b | It is reusable across steps (task-vector-like) | Donor from step j transfers to step k of another trace |
| H4c (competitor) | Operation is token-bound | Swaps work only at the operator token position, not downstream; no cross-step transfer |
| H4d (competitor) | Operation is fused with operands (lookup) | No site yields op'(a, b); swaps produce neither answer |

## 3. How it serves RQ2
- **RQ2 part:** *transform* plus *control*. Which operation is applied, and what selects it.
- **Taxonomy IDs:**
  - C3 operation selection;
  - T1 heuristic ensembles;
  - T4 reused lookup features.
- **RQ1 link:** control state (RQ1 C1; function vectors).
- **RQ3 link:** wrong-operation errors are the "systematic" error class (programme D3).
- **RQ4 link:** an operation variable would be a steering target for systematic errors.

## 4. Closest prior work
| Paper | Covers | Gap |
|---|---|---|
| Qu & Gomes 2609.17804 (FULL partial, digest) | Operation Planning stage in a layer band; heads H+ / H-; ablating H+ drops accuracy to 0.06 vs random ≥ 0.98 | No fixed-operand swap; no cross-step reuse |
| Yang et al. 2505.14530 (FULL partial) | Subtask vectors transfer across tasks (mean strength 0.66 on Llama-3.1-8B) | Operand-fixed swap inside one trace |
| Hendel et al. 2310.15916 (FULL) | Task vectors for single-step ICL (80 to 90% retained) | Multi-step |
| Yugeswardeenoo et al. 2510.13908 (ABSTRACT) | Operator precedence linearly encoded; partial swap changes precedence | Operation identity itself |
| Lippl et al. 2510.15987 (FULL) | Primitive vectors change behaviour frequency | Computational-role swap |

## 5. Benchmarks and ground truth
- **D-GEN operator-swap pairs:** `a = 7; b = 3; c = a OP b; d = c + 2` with OP in {+, -, *, max, min, mod}.
  - Pairs differ only in OP, with the same token length.
  - Operands are chosen so that each OP gives a distinct single-token answer (collision rule).
- **Multi-step traces:** chains of 3 to 6 operations, with the swap at step k.
- **Derived arms:**
  - GSM-Symbolic templates with an operator change (Qu & Gomes's P1-style pairs as the anchor);
  - CLRS-Text steps with alternative operations where defined.
- **Ground truth:** executor.

## 6. Models
- Qwen3-8B, thinking off (core) and thinking on.
- Second family.
- **Anchor replication:** Qu & Gomes's layer band in the primary model, as a known-result positive control.

## 7. Design

### 7.1 Interventions
1. **Site search on the discovery split:**
   - residual stream at the operator token and at the result position, across layers;
   - attention-head outputs in the Qu & Gomes band.
2. **Interchange:** patch from the donor (OP') into the recipient (OP).
   - **Success** = output equals OP'(a, b).
   - **Partial** = output moves toward OP'(a, b) in logit difference.
3. **DAS (pyvene), linear and low-rank only:** learn a subspace for "operation". Evaluate on held-out operands and held-out operator pairs.
4. **Cross-step transfer:** donor operation variable from step j of trace A into step k of trace B.
5. **Cross-format transfer:** donor from D-GEN into GSM-Symbolic-derived items.

### 7.2 Measurements
- Interchange-intervention accuracy (IIA) for OP'(a, b).
- Logit difference.
- IIA versus subspace rank (capacity curve).
- Cross-step and cross-format IIA.

### 7.3 Controls
- Random-init model (Sutter et al.).
- Random subspace of equal rank.
- **Lookup-table alternative causal model** aligned to the same sites: does it fit equally well?
- **Operand-swap control:** swap operands instead of the operation. The operation site should not move it.
- Held-out operands.

## 8. Analysis plan
- **Primary estimand:** IIA at the best confirmation-split site versus random-init and random-subspace controls.
- **Model:** item-clustered bootstrap CIs.
- **Falsification:**
  - H4a fails if IIA at every preregistered site is within the margin of the random-init control.
  - H4b fails if cross-step IIA is within the margin of zero while within-step IIA succeeds.
- **Disambiguation:** H4c (token-bound) is supported if success is confined to the operator-token position.

## 9. Tooling
- D-GEN operator module.
- nnsight (patching).
- pyvene (DAS).
- `controls/random_init_model.py`.
- circuit-tracer on Qwen3 PLTs for candidate features only (hypothesis generation).

## 10. Compute (INFERENCE)
- Short prompts; DAS training is light at low rank.
- **Total:** about 6 to 10 A100-hours (₹500 to 850).

## 11. Risks and alternative explanations
- **Collision:** two operations can give the same answer on some operands. Use the collision rule.
- **Digit tokenisation:** Qwen tokenises digits individually. Restrict to single-digit answers or define a multi-digit rule (MIB skipped arithmetic on Qwen and Gemma for this reason).
- **DAS vacuity:** keep maps linear and low-rank; report the capacity curve and the random-init baseline.
- **Steering style rather than computation** (the Lippl-type concern): measure the exact OP'(a, b) answer, not behaviour frequency.

## 12. PI decisions
1. Operation set and value regime.
2. Include DAS, or residual patching only?
3. Equivalence margins.
4. Replicate the Qu & Gomes anchor in the same run?
