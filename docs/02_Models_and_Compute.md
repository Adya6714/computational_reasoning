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

| Role | Proposed checkpoint | Purpose |
|---|---|---|
| CPU smoke | `EleutherAI/pythia-70m-deduped` | Validate hooks and controls on executable excerpts |
| GPU discovery | `Qwen/Qwen3-4B` | Native hooks and matching [Qwen3-4B transcoders](https://huggingface.co/mwhanna/qwen3-4b-transcoders) for attribution graphs |
| Independent replication | `meta-llama/Llama-3.1-8B-Instruct` | Replicate the frozen contrast. Substitute `allenai/Olmo-3-7B-Think` if access, competence or cost fails |
| Conditional training | Pinned Qwen3-4B | Paired-seed LoRA if projected seed-level precision and cost fit the allocation |
| Optional API | One frontier snapshot | Behaviour only, outside the three-checkpoint core |

Pin model, tokenizer, chat template, inference settings and matching transcoder revision. [Anthropic used Llama-3.1-8B-Instruct for detailed neuron-level fact tracing](https://alignment.anthropic.com/2026/neuron-basis-theory/). Use within-model development data for replication localization. Follow the [benchmark gate](01_Benchmark_and_Data.md#realistic-benchmark-gate) if Qwen fails task feasibility.

## 3. Compatibility gate (Pythia CPU, then Qwen GPU and the replication model)

| # | Test | Pass criterion |
|---|---|---|
| G1 | Environment and kernel path | Versions, dtype, device and active attention implementation recorded |
| G2 | Load | No missing/unexpected keys; peak memory recorded |
| G3 | Tokenizer and template | Toy output parsing and exact token alignment on CPU. Verify tool format and thinking boundaries for GPU agent runs |
| G4 | Numerical parity | Native hooked and unhooked HF forwards agree within the declared dtype tolerance. If vLLM is used, verify greedy-token parity on 10 development prefixes |
| G5 | Capture | `hidden_states[L+1]` equals hook output at layer L |
| G6 | Identity patch | Patching own cached activation leaves logits unchanged within G4 tolerance |
| G7 | Replay fidelity | Teacher-forced replay of a generated agent trajectory: top-1 agreement > 99%, no drift with position; batch 1 vs 8 with left padding agree |
| G8 | Hooks during generation | Residual patch at an earlier position changes later free generation as expected |
| G9 | Action scoring | Sum log-prob of a full tool-call string equals sum of per-token log-probs from a separate forward |
| G10 | Null patch | Null and self patches give zero effect on target-vs-rival log-odds |

Resolve parity or replay failures before causal capture. Use native HF generation if the serving backend fails parity and record the affected checks.

## 4. Serving architecture

```
[x86 env host: Docker, SWE-Bench Pro images]  <--tool calls-->  [agent scaffold]
                                                                      |
                                                     OpenAI-compatible HTTP
                                                                      |
                                        [GPU host: vLLM for generation]
                                        [GPU host: HF + hooks for capture/patch]
```

- **Generation** (episodes, resampled continuations): native HF or parity-checked vLLM, with recorded dtype, seed and sampling settings.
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
