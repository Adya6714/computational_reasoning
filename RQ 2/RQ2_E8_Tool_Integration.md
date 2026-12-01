# RQ2-E8: Tool-Result Integration (Compute vs Delegate)

- **Status:** design for PI review. Nothing frozen.
- **Register (29 Nov, Proposed):** DEFER.
- **Novelty (27 Nov):** potentially novel for the integration mechanism. The call gate is covered (Gong 2610.09624; Cheng et al. 2605.14038); conflicts are covered only behaviourally (Cheng et al. 2601.09760).
- **Extends** RQ2-E1's design. **Requires** RQ2-V1.

## 1. Claim
If supported:
> "When a tool returns a value, the next step's dependence splits between the tool output (copy), the model's internal pre-call estimate, and recomputation from the operands. The weights shift with how strongly the tool output conflicts with an internal estimate that we can decode and causally verify."

If null: "Tool outputs are copied regardless of the internal state" (pure delegation).

## 2. Research question and hypotheses
**Question:** Does the model hold an internal estimate before calling a tool? When the tool returns, does the next step copy, reconcile or ignore the result?

| ID | Hypothesis | Prediction |
|---|---|---|
| H8a | An internal estimate exists before the call | A pre-call probe decodes the answer above control, and interchanging that state changes post-call behaviour when the tool result is ambiguous |
| H8b | Integration is conflict-sensitive | Copy weight on the tool output falls as conflict with the internal estimate grows (dose-response over the tool-error magnitude) |
| H8c (competitor) | Pure copy | The tool output is followed regardless of conflict |

## 3. How it serves RQ2
- **RQ2 part:** *use* and *control* in tool-assisted reasoning (brief category F).
- **Taxonomy IDs:**
  - C6 delegation gate;
  - R1/R2 applied to tool outputs (the tool output plays the role of the written value).
- **RQ3 link:** tool-memory conflicts as error sources.
- **RQ4 link:** tool-trust calibration as a reliability fix.

## 4. Closest prior work
| Paper | Covers | Gap |
|---|---|---|
| Gong et al. 2610.09624 (FULL) | Call gate in Qwen3-8B: a layer-24 vector flips calls on minimal pairs; removal suppresses 36.7% on τ²-Bench | Integration of the returned value |
| Cheng et al. 2605.14038 (ABSTRACT) | Tool-need belief and call action decodable, nearly orthogonal | Post-call use |
| Cheng et al. 2601.09760 (ABSTRACT) | Tool-memory conflicts, behavioural | Mechanism |
| "When to Trust Tools?" 2604.08281 (SECONDARY, not opened) | Tool trust calibration in math | **Must be read before freeze** |

## 5. Benchmarks and ground truth
- **T-TOOL:** D-GEN and F-EXEC items that need one arithmetic or evaluation step, solved with a calculator or Python tool in Qwen3's native tool-call format.
- **Tool-output manipulation:**
  - correct output;
  - output off by a small error;
  - output off by a large error;
  - output of the wrong type.
  All manipulated outputs come from a controlled tool stub.
- **Ground truth:** executor (the true value) and the injected tool value, both known.
- **Collision rule** as in E1.

## 6. Models
- Qwen3-8B (native tool calling; the same model as Gong et al., so their gate can be reused as a site anchor).
- Second family with tool calling.

## 7. Design

### 7.1 Interventions
1. **Tool-output factorial** (E1's W × S analogue):
   - tool value T edited or not;
   - operands S edited or not, so that copy, recompute and pre-call-estimate predictions differ.
2. **Pre-call state interchange:** transplant the residual state at the call position from a donor whose operands imply a different value (P-channel analogue).
3. **Read-edge blocking:** suppress attention from the post-call consumer to the tool-output tokens vs to the operand tokens.
4. **Conflict dose:** sweep the tool-error magnitude.

### 7.2 Measurements
- Per-item weights on the tool output, the pre-call estimate and the operands.
- Probability that the model explicitly flags the tool output (program-checked from the trace).
- Pre-call probe accuracy (a localiser only).

### 7.3 Controls
- Random-token tool output.
- Unrelated-donor transplant.
- Random-direction patch.
- No-tool baseline (the same item solved without a tool).
- Gong et al.'s call vector, replicated as a positive control for site access.

## 8. Analysis plan
- **Model:** mixed-effects regression of copy weight on conflict magnitude, with item random effects.
- **Falsification:**
  - H8b fails if the slope is within the margin.
  - H8a fails if the pre-call interchange has no effect above control when the tool output is ambiguous.
- **Gates:** V1 passed; E1's pipeline validated on the same model.

## 9. Tooling
- T-TOOL scaffold (tool stub, native chat template with tool calls).
- vLLM.
- nnsight.
- E1's `interventions/` and `parser/` modules reused.

## 10. Compute (INFERENCE)
- **Total:** about 8 to 12 A100-hours (₹670 to 1,000), assuming E1's code is reused.

## 11. Risks and alternative explanations
- **Tool-call format artefacts:** fixed templates may train copying. Vary the scaffold.
- **Implausible tool errors:** a wildly wrong output may trigger rejection for surface reasons. Use the dose sweep with plausibility matching.
- **Scope:** single-call tasks only. Multi-call agent trajectories are out of scope (Gong's 36.7% attenuation on τ²-Bench warns about transfer).

## 12. PI decisions
1. Run after E1 as an extension, or in parallel?
2. Tool types: calculator only, or Python execution too?
3. Read 2604.08281 before freeze (recommended).
