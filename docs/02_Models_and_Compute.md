# 02 · Models, Compatibility Gate and Compute

Status: **[OURS-P]**. Model roles below are proposals. The primary is chosen only after the feasibility measurements in [05](05_Smoke_and_Pilot_Runs.md).

Background: the 25 Nov 2026 model selection report (project doc `RC_Model_Selection_Report_2026-11-25.md`) chose models for short arithmetic/program chains. **Agentic competence on SWE-Bench Pro was not assessed there.** Treat every capability claim below as unmeasured until the feasibility stage records it.

---

## 1. Selection criteria for the agentic primary

1. **Hookable:** full residual, attention and MLP access; identity patch passes; replay fidelity passes.
2. **Competent enough:** issues meaningful tool calls on clean excerpts; produces a non-trivial rate of verified wrong diagnoses followed by diagnostic evidence (natural-event yield).
3. **Affordable:** BF16 on one GPU within the ₹10,000 envelope.
4. **Same-weights mode control:** thinking on/off toggle preferred.
5. **Pinned:** exact HF revision, tokenizer revision, chat template hash recorded.

## 2. Model roles

| Role | Proposed model | Why | Status |
|---|---|---|---|
| Debug / smoke | **Qwen3.5-0.8B or 2B** | Same `Qwen3_5` class as 9B/27B; runs on Colab/L4 | [OURS-P] |
| Agentic primary, candidate A | **Qwen3.5-9B** (thinking) + 9B-Base | One A100-40GB; `enable_thinking`; Qwen-Scope Base SAEs | [OURS-P], competence unmeasured |
| Agentic primary, candidate B | **Qwen3.5-27B or Qwen3.8-27B** | Likely stronger agent; A100-80GB; costlier | [OURS-P], use only if 9B competence fails |
| Pre-registered fallback | **Qwen3-8B** | Plain GQA transformer, best tooling | if hybrid tooling fails the gate |
| Independent family (E3B replication) | **Olmo 3 7B Think** | Different family, fully open, MHA; per-stage post-training checkpoints | [OURS-P]; may be too weak as an agent |
| Paper 2 training base | **Qwen3.5-0.8B / 2B** (LoRA or full FT) | Many paired seeds affordable | [OURS-P] |
| Behavioural frontier comparison | Closed frontier API (exact model/version/date recorded); optionally open frontier (GLM, Kimi) via API | Behavioural generalization only, same visible prefixes and tools | if affordable |

Decision rule [OPEN, to freeze after 10 Dec]: choose the smallest candidate that (a) passes the compatibility gate and (b) yields enough eligible natural events at a cost that fits the Paper 1 allocation. If none does, narrow Paper 1 to controlled replay on excerpts.

Hybrid-architecture caveats (from the 25 Nov report, documentation-based):

- Qwen3.5 uses Gated DeltaNet in 24 of 32 layers; head-level analysis only in the 8 full-attention layers.
- Silent slow-path fallback without `fla` and `causal_conv1d`; log the active kernel path in every run.
- Pin a Transformers version including the multi-token cached-forward GDN fix; replay with full-sequence no-cache forwards.
- Qwen-Scope SAEs are for the Base model; transfer to the thinking checkpoint is untested.

## 3. Compatibility gate (run on 2B first, then on the chosen primary)

| # | Test | Pass criterion |
|---|---|---|
| G1 | Environment and kernel path | Versions logged; fast GDN path confirmed or slow path logged and accepted |
| G2 | Load | No missing/unexpected keys; peak memory recorded |
| G3 | Tokenizer and template | Tool-call format parses; `<think>` boundaries located; identifiers in our variants tokenize to matched lengths |
| G4 | Numerical parity | HF forward vs raw hook run: max abs logit diff < 1e-2 (BF16); identical greedy tokens vs vLLM on 10 prefixes |
| G5 | Capture | `hidden_states[L+1]` equals hook output at layer L |
| G6 | Identity patch | Patching own cached activation leaves logits unchanged within G4 tolerance |
| G7 | Replay fidelity | Teacher-forced replay of a generated agent trajectory: top-1 agreement > 99%, no drift with position; batch 1 vs 8 with left padding agree |
| G8 | Hooks during generation | Residual patch at an earlier position changes later free generation as expected |
| G9 | Action scoring | Sum log-prob of a full tool-call string equals sum of per-token log-probs from a separate forward |
| G10 | Null patch | Null and self patches give zero effect on target-vs-rival log-odds |

Failure in G4, G6 or G7 after one documented fix attempt → switch to the fallback.

## 4. Serving architecture

```
[x86 env host: Docker, SWE-Bench Pro images]  <--tool calls-->  [agent scaffold]
                                                                      |
                                                     OpenAI-compatible HTTP
                                                                      |
                                        [GPU host: vLLM for generation]
                                        [GPU host: HF + hooks for capture/patch]
```

- **Generation** (episodes, resampled continuations): vLLM, BF16, recorded seed and sampling params.
- **Capture and interventions**: Hugging Face model with plain PyTorch hooks (ground truth). nnsight or TransformerLens only as cross-checks.
- Every generated episode is re-scored by teacher forcing in HF before any analysis (replay fidelity check, G7).
- If JarvisLabs instances cannot run Docker, run envs on a separate x86 CPU machine (local or cheap cloud) and call the GPU host over HTTP. Verify on day 1 [OPEN].

Scaffold: start with a minimal scaffold (mini-SWE-agent style: bash tool, file view, edit, run tests). Freeze the scaffold version before confirmation. Add structured "diagnosis" turns only if the PI approves, since they change the natural behaviour.

## 5. JarvisLabs setup checklist

- [ ] Check live INR price for A100-40GB and A100-80GB on launch day; record in run log.
- [ ] Choose VM product if Docker is needed on the same host.
- [ ] Provision minimal storage; paused instances still bill storage.
- [ ] Never let the wallet reach zero (everything is deleted). Keep a ₹300 floor.
- [ ] Copy artefacts off the instance after every session (rsync to local or object storage).
- [ ] Release instance immediately after each run.
- [ ] Log billable wall time including failures and idle time.

## 6. Cost model

```
Cost = (required eligible events × cost per attempted episode / conservative eligible-event rate)
       + fixed intervention cost + replication cost + storage
```

- **Eligible-event rate** = scorable decisions after a verified wrong diagnosis ÷ attempted episodes. Measured on `dev` issues in feasibility. Use the lower bound of a 90% interval, not the point estimate.
- **Cost per attempt** = GPU seconds per episode × ₹/s, plus env host time.
- **Storage:** bytes = positions × layers × hidden × bytes per value × events. Example: 1,000 events × 4 positions × 8 layers × 4,096 × 2 B ≈ 262 MB. All 2,048 positions × 32 layers ≈ 537 GB. Selective capture is required.

If the projected cost of the required event count exceeds the Paper 1 allocation, narrow the claim (fewer families, excerpt-level only) rather than lowering precision silently.

## 7. Budget envelope (proposed, PI to approve)

| Bucket | Ceiling |
|---|---|
| Feasibility (gate, yield, pilot) | ₹800 |
| Paper 1 incl. replication | ₹4,800 |
| Paper 2 pilot | ₹2,800 |
| Repair (E6) | ₹600 |
| Reserve | ₹1,000 |
| **Total** | **₹10,000** |

PI approval precedes every paid run. No H100/H200 without a measured speed-up that justifies the price.
