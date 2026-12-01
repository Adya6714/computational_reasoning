# RC RQ1 E1: Format of Computed Values

Dec 1, 2026 · @Adya

## Status and how to read this

E1 is a proposal. The only approved RQ1 decision is RQ1-PI-01 (30 Nov): all six experiments stay in the registry for now. No hypothesis, benchmark, model or sample size is frozen, and no compute has been spent.

- **Source material:** RC\_RQ1\_Experimental\_Design\_2026-11-29 (section 5.1), RC\_Programme\_Synthesis\_and\_Decision\_Register\_2026-11-29, RC\_RQ1\_Literature\_Audit\_2026-11-28, and the 30 Nov E1 discussion.
- **Naming:** E1 to E6 here are the RQ1 design doc's experiments. The synthesis doc's experiments are called PROG-E0 to PROG-E5.

| Label | Meaning |
| --- | --- |
| ESTABLISHED | Supported by published evidence |
| PROPOSED | In the 29 Nov design documents |
| NEW RECOMMENDATION | Added in the 30 Nov review |
| UNRESOLVED | Needs investigation or a PI decision |
| APPROVED | Explicitly approved by the PI |

## The claim, the question and the link to RQ1

E1 asks in what internal form a model holds a value it computed itself, at the moment a later step needs it.

```python
a = 7
b = 12
c = a + b   # model computes and writes c = 19
d = c * 2   # later step needs c
```

There are four candidate routes. A fifth possibility can combine with any of them.

| Route | Plain meaning | Analogy |
| --- | --- | --- |
| Pointer | Holds where `c = 19` was written and looks back to fetch it | A sticky note saying "see line 3" |
| Payload | Carries the value 19 itself forward, internally | Keeping 19 in your head |
| Reconstruction | Recomputes 7 + 12 from the inputs | Redoing the sum |
| Mixture | Several routes, weighted by conditions |  |
| Pre-write state | The internal state just before writing "19" carries the value, and the later step reads it | Knowing the answer before saying it |

**Claim being tested (PROPOSED):** computed values reach later steps through an identifiable route. Each route's share can be measured, and it changes with distance, number of written copies and whether the value was written at all.

**Claim we could make if it works:** "In model X, computed values are reused mainly via route R. Writing the value down shifts this from route A to route B." A null with passing positive controls is also reportable: computed values have no single localisable format.

**What E1 cannot claim:** which neurons carry the value (E2), whether a computed-vs-copied tag is attached (E3), or anything about errors (RQ3).

| RQ1 dimension | E1's contribution |
| --- | --- |
| Format (main) | Pointer vs payload vs reconstruction vs pre-write state |
| Information (partial) | Which values are present at the reuse point; whether the value exists before it is written |
| Organisation | Not covered |

**Measurement positions used throughout:** S = prompt inputs (`a = 7`, `b = 12`); P = the internal state just before "19" is written; W = the written token "19"; C = the consumer position where `d` is produced.

## What is known and what is open

Every published pointer/payload result concerns facts given in the prompt; none concerns values the model computed itself.

| Finding | Status | Source (read depth) |
| --- | --- | --- |
| For given facts, models copy a reference (pointer) and fetch the payload by attention | ESTABLISHED; given facts only; 70B to 405B models | Prakash et al., lookbacks, ICLR 2026 (abstract + proceedings figures) |
| Later reasoning steps read earlier written values, mostly the latest copy | ESTABLISHED; strongest in Qwen | Kudo et al., Findings EACL 2026 (full); Bhupatiraju & Nyaupane, Sep 2026 preprint, 76.9% of written steps load-bearing in Qwen3-4B (abstract) |
| Editing one of two agreeing written copies rarely moves the output (9.4 to 21.1%); editing both always does | ESTABLISHED; one preprint | Kang et al., submitted to COLM 2026 (full) |
| Probes can mistake copied inputs for computed values | ESTABLISHED; one preprint | Shalev Merin 2026 (search level) |
| No linearly decodable global state at read-out in pretrained models | ESTABLISHED for linear probes | Tang et al., ICML 2026; Wu, Geiger & Millière, ICML 2025 (full) |
| Numbers use helix / digit-circle codes in single-step arithmetic | ESTABLISHED; single step only | Kantamneni & Tegmark (full); Levy & Geva, NAACL 2025 (abstract) |

**Open (UNRESOLVED; no paper found in searches on 26, 28 and 29 Nov):**

- Pointer vs payload for computed values.
- Whether the pre-write state P matters beyond the written token W.
- Whether writing the value down changes the route.
- Whether a carried value keeps the numeric code seen in single-step arithmetic. This could be an E1 sub-question rather than a new experiment (NEW RECOMMENDATION).

**Already published, so used only as a check:** whether a later step follows W or S on correct runs (Kudo; Bhupatiraju & Nyaupane). Synthesis DR-14 rejects it as a contribution.

## Competing hypotheses

The five hypotheses are designed so that each intervention predicts a different answer at C (PROPOSED).

| ID | Hypothesis | What we would see |
| --- | --- | --- |
| H1-A Pointer | C holds a reference to where `c` was written; attention fetches the value from W | Changing the reference at C makes the model fetch another value from its own text |
| H1-B Payload | 19 is carried forward to C (or an intermediate position) and W is not needed | Blocking attention C to W barely matters; changing the carried value changes the answer |
| H1-C Reconstruction | C recomputes 7 + 12 from S | Editing S while W stays "19" changes the answer |
| H1-D Mixture | Several routes contribute, weighted by distance, copies, operation and trace condition | Partial effects from each arm that shift with the conditions |
| H1-E Pre-write | P carries the value and C reads it, in addition to or instead of W | Transplanting P from another run changes the answer with W fixed |

H1-E is not exclusive of A to D: it says where a payload might live.

**Predicted outcome per intervention:**

| Intervention | Pointer | Payload at C | Reconstruction | Pre-write | Mixture |
| --- | --- | --- | --- | --- | --- |
| Patch W internal state (S fixed) | Large | Small | Small | Small to moderate | Partial |
| Edit S, W teacher-forced | Small | Small | Large | Small | Partial |
| Transplant P, W fixed | Small | Moderate | Small | Large | Partial |
| Pointer swap at C (recipient e = 31, donor e = 29) | Output 62 | Output 58 | Neither | Neither | Split |
| Block attention C to W | Large drop | Small drop | Small drop | Small drop | Partial |
| Add written copies | Shifts to latest copy | Little effect | Little effect | Little effect | Weights change |

**NEW RECOMMENDATION:** H1-B needs a named location. A carried copy must sit somewhere before C. If it is moved there from W at C itself, the payload swap at W cannot tell pointer from payload. So add explicit candidate locations and patch them directly:

- **M:** the `c` token inside `d = c * 2`.
- **P.**

Treat the pointer swap at C as the primary discriminator.

## Benchmarks and datasets

No existing dataset supplies the four things E1 needs, so E1 runs on a custom generator (D-GEN), uses published tasks as positive controls, and checks generalisation on traced real programs (F-EXEC).

E1 needs:

1. Matched program pairs differing in exactly one value.
2. Two computed values per item, for the pointer swap.
3. Exact token positions of S, P, W, C and M.
4. Controllable distance, copies and operation.

| Dataset | Type | Ground truth | Role in E1 | Limits |
| --- | --- | --- | --- | --- |
| CausalToM (Prakash et al. lookbacks) | Existing; mechanistic positive control | By construction | Re-run published pointer/payload separation on our model (Step 0) | Given facts; shown only at 70B+ |
| Feng & Steinhardt binding tasks | Existing; positive control | By construction | Binding-ID sanity check | Given facts |
| Kudo et al. task format | Existing; needs modification | By construction | Template for D-GEN; Kudo-style W-dependence replication | No pairs, no two-value items; their code not inspected |
| **D-GEN** | Custom generator (to build) | Reference interpreter, cross-checked by a second one | Main E1 dataset | Single-digit values limit realism |
| CRUXEval | Existing; needs modification | Execution | Source programs for F-EXEC | Final output only as released (search level) |
| REval | Existing; needs modification | Execution | Closest to intermediate-state prediction | Only some statements probed (search level) |
| LiveCodeBench execution split | Existing; needs modification | Execution | Programs released after model cut-off | Final output only (search level) |
| CoRE | Existing | Python tracing; LLM-written questions | Motivation only (outputs right, intermediate states wrong) | 60 problems; too small |
| **F-EXEC** | Realistic execution traces (to build) | `sys.settrace` | Generalisation check on small-value subset | Multi-token values; long traces |

**D-GEN minimum (adapted from Kudo, not built from zero):**

- Recipient/donor pairs differing in one value.
- Two-value items (`c` and `e` both computed).
- Position logging for S, P, W, C, M.
- Settings: distance (0, 1, 3, 6 lines), written copies (1, 2, 3), operation (copy, add, multiply, compare).
- Single-digit values: Qwen3 tokenises each digit separately.
- Fresh random names and values per item.
- A trace conditions field: no trace, self-written, provided, filler.

**F-EXEC ground truth:**

- Python's `sys.settrace` calls our hook on every executed line.
- Each hook call records every local variable after that line, which gives exact intermediate states with no model in the loop.
- A second tracer verifies a sample.
- For E1, keep only programs whose traced values are small integers or booleans.

## Tools and methods

E1 relies on causal interventions; probes are never used as evidence.

| Method | What it does | What it can show | What it cannot show |
| --- | --- | --- | --- |
| Activation patching | Copy the internal state at one position and layer from a donor run into the recipient | Whether that state, there, causes the answer | Why; can create unnatural states |
| Interchange intervention (pointer swap, payload swap) | Targeted patch where each hypothesis predicts a different answer | Pointer vs payload | Neuron-level carriers |
| Resample-based attention blocking | Stop C attending to W (or S) using values from another run, not zeros | Whether the look-back route is needed | Hidden backup routes (self-repair) |
| Teacher forcing | Feed a fixed trace instead of letting the model write | Hold W fixed while S changes, or the reverse | Natural behaviour; trace may contradict the prompt |
| Query vs key/value patching of candidate heads | Patch only one input of an attention head | Which side carries reference vs content | Behaviour outside those heads |
| Logit difference, interchange accuracy (IIA), per-item route weights | Score the answer each hypothesis predicts | Size of each route; mixture shape across items |  |
| Probes | Read a value from activations | Localisation hints only | That the model uses the value |

**Libraries (PROPOSED):**

- Plain PyTorch hooks as the reference.
- nnsight for patching and attention edits. An nnsight lookback tutorial exists (search level).
- pyvene only if a constrained DAS subspace is needed.
- vLLM for hook-free generation.
- Python `sys.settrace` for F-EXEC.

## Design, step by step

E1 runs in seven steps. Step 0 is a go/no-go gate: if the published lookback result does not replicate on our model, E1 stops (PROPOSED).

1. **Step 0: tool and model check.**
   - Run the compatibility gate: identity patch, replay fidelity, and hooks during generation.
   - Replicate the lookback pointer/payload separation on CausalToM.
   - Replicate Kudo-style dependence on the latest written value on D-GEN.
2. **Step 1: behavioural check across trace conditions.**
   - Trace conditions: no trace (thinking off); self-written trace; the same trace provided in the prompt; a filler trace of equal length.
   - Keep for mechanistic analysis only the items solved in every compared condition.
   - Analyse all items separately to check for selection bias.
3. **Step 2: W / S / P factorial on correct runs.**
   - Patch W from a donor where c = 23, with S fixed.
   - Edit S (b = 16) while teacher-forcing "19".
   - Transplant P from a donor run, then force "19".
   - Choose values so every route implies a different answer.
   - The plain W vs S comparison here is a check only, not a claim (DR-14).
4. **Step 3: pointer vs payload (the core novel test).**
   - Recipient: `c = 19`, `e = 31`, query `d = c * 2` (answer 38).
   - Pointer swap: patch C at early-to-mid layers from a donor whose query is `d = e * 2` and whose e = 29. Pointer predicts 62 (fetches the recipient's own e); payload predicts 58 (the donor's carried value); no change gives 38.
   - Payload swap: patch late layers at W\_c from a donor with c = 23. Pointer predicts 46.
   - Patch location M directly (NEW RECOMMENDATION).
   - Attention check: patch query inputs at C separately from key/value inputs at W.
5. **Step 4: does writing change the route?** Repeat Steps 2 and 3 in every trace condition on the same items.
6. **Step 5: conditions and mixtures.**
   - Vary distance, copies and operation.
   - Fit per-item route weights over {original, f(W'), f(S'), f(P'), other}.
   - Report the distribution across items, not only the mean. Bimodal (items pick one route) and unimodal (every item blends) mean different things.
7. **Step 6: generalisation.**
   - Rerun the strongest Step 2 and 3 tests on the F-EXEC small-value subset.
   - Rerun them on a second model family.

**Variables:**

| Kind | Variables |
| --- | --- |
| Independent | Trace condition; intervention arm (W, S, P, pointer, payload, M, combinations); distance (0, 1, 3, 6 lines); written copies (1, 2, 3); operation (copy, add, multiply, compare); value regime |
| Dependent | Logit difference at C between program-implied answers; IIA; per-item route weights; unexplained probability mass |

**Controls:**

| Control | Purpose |
| --- | --- |
| Step 0 positive controls | Prove the tools detect a route when one exists |
| Constructed edges: pure copy (`d = c`); value never written | Known correct route by construction |
| Patch at a non-dependency variable's W | Should change nothing |
| Norm-matched random-direction patch per site | Rules out "any disturbance moves the answer" |
| Unrelated-program donor; wrong-variable donor | Same purpose |
| Random-initialised model through any learned-subspace pipeline | Rules out vacuous subspaces (Sutter et al.) |
| Filler-trace arm and position shifts | Separate trace content from length and position |

**Statistics:**

- The unit is the item.
- Use mixed-effects logistic or multinomial models with item random effects and cluster-bootstrap CIs.
- Select sites on a discovery split and run confirmation on a held-out split, with sites fixed in advance.
- Use max-statistic permutation for layer × position maps.
- Pre-register a few confirmatory contrasts.
- Use TOST against an equivalence margin for nulls.

**Falsification (thresholds set by the PI after pilots):**

- **H1-A rejected** if the pointer swap never beats the random-direction control at a pre-registered site **and** blocking C to W stays within the equivalence margin.
- **H1-B rejected** if blocking C to W drops accuracy to the no-information baseline while payload swaps at C and M do nothing.
- **H1-C rejected** if S edits with W fixed stay within the margin in every trace condition.
- **H1-E rejected** if P transplants stay within the margin of the unrelated-donor control.

**What results would mean:**

| Result | Meaning |
| --- | --- |
| Clear pointer or payload | First format result for computed values; tells E2, RQ2 and RQ3 where to intervene |
| No route beats controls, positive controls pass | No single localisable format; a finding, and E2 moves to group-level analysis |
| Positive controls fail | Tools do not transfer to this model; report as a methods finding and do not run E2 |

## What we must build, compute and cost

E1 needs about 24 to 48 A100-40GB hours (about ₹2,000 to ₹4,000, roughly 20 to 40% of the ₹10,000 budget), and none of the engineering has started.

**Engineering (needs PI approval before any starts):**

1. D-GEN generator: pairs, two-value items, position logging, settings, trace-condition field.
2. Reference interpreter, plus a second implementation that cross-checks a sample.
3. Intervention library: patching, pointer/payload swaps, resample-based attention blocking, teacher forcing, query vs key/value head patching. Checked against plain PyTorch hooks.
4. Positive-control replications: CausalToM lookbacks; Kudo-style recency.
5. F-EXEC subset: program selection, `sys.settrace` tracer, small-value filter, input re-sampling.
6. Analysis code: route weights, mixed models, permutation maps, TOST.

**Compute (estimates from the 29 Nov doc at ₹84/h; pilots will replace them):**

| Part | A100-40GB hours | ₹ |
| --- | --- | --- |
| Step 0 gate and positive controls | 4 to 8 | 340 to 670 |
| Steps 1 to 5, one model | 10 to 20 | 840 to 1,680 |
| Step 6, second model | 10 to 20 | 840 to 1,680 |
| Total | 24 to 48 | about 2,000 to 4,000 |

**Feasibility:** high. Prompts are under 300 tokens, the work is inference only, and sites are targeted.

## Risks, novelty, links and PI decisions

E1's main risk is that the lookback mechanism, shown only in 70B+ models on given facts, does not exist in an 8B model doing arithmetic. Step 0 tests this first.

| Risk | Mitigation |
| --- | --- |
| Lookback methods do not transfer to 8B | Step 0 gate; fall back to the W/S/P factorial |
| Multi-digit values split across tokens in Qwen | Single-digit core; fixed rule for any multi-digit arm |
| Edited text detected by the model (Kang et al.) | Prefer activation-level edits; report text edits as a separate arm |
| Off-manifold patches | Natural-range values; report off-manifold distance |
| Self-written vs provided traces barely differ, since both are replayed for fixed positions | State this honestly; the only difference is who generated the text |
| "Mixture" with no structure | Report per-item route-weight distributions and moderators |
| Pre-emption (Bau/Geiger and Pavlick groups; four related 2026 papers) | Dated re-search before any freeze |

**Novelty:**

- Closest work: Prakash et al. (given facts), Kudo and Bhupatiraju & Nyaupane (written values are read), Shalev Merin (copy vs compute probes).
- No paper found on pointer vs payload, the P channel, or the effect of trace condition for computed values.
- Pre-emption risk: medium to high.
- A dedicated Novelty Auditor pass is still pending.

**Relationship to the other experiments:**

- **E2** needs E1's sites.
- **E3**'s provenance arm reuses E1's items and interventions.
- **E4**'s binding arm shares E1's positive controls.
- **E5**'s distance and copies settings are built into E1.
- **E6** needs a stable E1 measurement.

**Open conflict:** synthesis DR-04 treats E1 as an instrument only; RQ1-D1 makes it the primary RQ1 experiment. The PI decides.

**Decisions for the PI:**

- [ ] Primary model: Qwen3-8B, Llama-3.1-8B or Olmo 3 7B
- [ ] Value regime: single digits only, or add a multi-digit arm with a fixed rule
- [ ] Include text-edit arms, or activation-level only
- [ ] Accept the M location and the pointer swap as the primary test
- [ ] DR-04 vs RQ1-D1: primary experiment or instrument
- [ ] Before building: Novelty Auditor on E1; full reads of Prakash et al. and Bhupatiraju & Nyaupane
