# RC RQ1 E2: Neuron-Level and Circuit-Level Mapping

Dec 1, 2026 · @Adya

## Status and how to read this

E2 is a proposal that depends on E1. Only RQ1-PI-01 is approved: all six experiments stay in the registry for now. Nothing is frozen and no compute has been spent.

- **Source material:**
  - RC\_RQ1\_Experimental\_Design\_2026-11-29 (sections 5.2 and 7).
  - Shone & Dunlap, "Returning to the Neuron Basis for Interpretability, Part 1" (Anthropic Fellows, Nov 2026), read in full.
  - Gurnee et al. 2026, J-lens / J-space, about 30% read.
- **Labels:** ESTABLISHED, PROPOSED, NEW RECOMMENDATION, UNRESOLVED, APPROVED. These are defined in the E1 document.
- **Terms used:**

| Term | Meaning |
| --- | --- |
| Neuron output vector | In a SwiGLU MLP, what neuron i adds to the residual stream: its activation a times its fixed output weight w\_i. Positive and negative a are treated as separate directions |
| J-lens | A weight-based readout of a direction: project it through the input-averaged Jacobian from layer L to the final layer, then the unembedding, to see which tokens it promotes |
| J-share | How much of a neuron's output vector a sparse nonnegative mix of at most 25 token directions explains (1 minus the squared residual) |
| J-space | The workspace of verbalisable concepts J-lens reads; it carries at most about 10% of activation variance |
| Resample ablation | Replace an activation with its value on another item from the same distribution |
| Output-vector injection | Add α · w\_i at a chosen layer and position, with α in the neuron's natural range |

## The claim, the question and the link to RQ1

E2 asks which components carry or route a computed value at the sites E1 finds, and whether that carrier is a small neuron set or is spread out.

**Question (PROPOSED):** for a value such as `c = 19`, which neurons, neuron groups, residual directions and attention heads carry or route it? What does each contribute, and is that contribution necessary or sufficient for the later step's answer?

**Claim being tested:** at the sites where E1 locates a computed value, a set of components can be identified that (a) beats size-matched random neuron sets under ablation, (b) moves the consumer's answer in the predicted direction when its output vectors are injected, and (c) has a characterisable role: value writer, identity writer, binding carrier, or router.

**Claim we could make if it works:** "Computed values in model X are carried by \[a small neuron set / a distributed subspace\], and routed by \[specific heads / low J-share neurons\]." Showing that no small set is necessary, with passing controls, is also a finding.

**What E2 cannot claim:** that J-lens readouts show use. A readout says what a neuron writes, not that the computation needs it.

| RQ1 dimension | E2's contribution |
| --- | --- |
| Format (main) | Localised vs distributed; neurons, heads, residual directions |
| Organisation (partial) | Whether carriers and routers form a circuit |
| Information | Indirect: what kind of content each carrier writes (value, identity, binding) |

**Why it is stage 2 of E1, not standalone (PROPOSED):** without E1's site, layer and position, E2 becomes a search over every neuron for anything correlated with values. That drifts into correlation-hunting with weak controls.

## What is known and what is open

Neuron output-vector analysis works for facts and concepts. It has never been applied to values computed during multi-step reasoning.

| Finding | Status | Source |
| --- | --- | --- |
| Neuron output vectors are readable through J-lens; type-3 polysemanticity (two unrelated concepts in one signed direction) is rare, about 0.4 to 1.1% | ESTABLISHED (facts and concepts) | Shone & Dunlap (full) |
| Removing a fact took 44 to 273 neurons for 15 of 18 facts; random same-layer, same-size sets never changed the answer | ESTABLISHED (facts) | Shone & Dunlap (full) |
| Low J-share neurons (1 to 21% of neurons) often align with queries of later attention heads; function left open | ESTABLISHED as observation; role UNRESOLVED | Shone & Dunlap (full) |
| J-space carries intermediates of silent reasoning; covers single-token concepts only; small number words load weakly; automatic tasks (continuation, anomaly detection) do not route through it | ESTABLISHED in Claude models | Gurnee et al. 2026 (partial read) |
| Neuron-basis circuits are as sparse as SAE circuits | Reported | Arora et al. 2601.22594 (abstract; venue unconfirmed) |
| Single-step arithmetic uses small neuron sets (e.g., 28 neurons in one layer with base-10 Fourier structure; bag-of-heuristics neurons) | Reported | Feucht et al. 2605.01148 (abstract via review); Nikankin et al., ICLR 2025 (abstract) |
| No arithmetic or multi-step reasoning experiments in the neuron-basis paper | ESTABLISHED (absence in the paper) | Shone & Dunlap (full) |

**Open (UNRESOLVED):**

- Whether computed intermediate values have neuron-level carriers.
- Whether neurons carry variable identity, the variable-value binding, or routing for computed values.
- Whether J-lens adds anything over activation-based candidate selection for numbers, given its single-token restriction and weak loading on small numbers.
- Whether low J-share neurons route values by shaping attention queries.

## Competing hypotheses

Six hypotheses make different predictions about readouts, ablation, injection and overlap with a DAS subspace (PROPOSED).

| ID | Hypothesis | Signature |
| --- | --- | --- |
| H2-1 Value writers | A neuron set writes the value's direction near W or C | Readouts are number tokens matching the value; ablation removes the value at C; injection substitutes another value |
| H2-2 Identity writers | Neurons write which variable (`c`), not its value | Readouts are variable names or nothing; ablation makes C fetch another variable's value |
| H2-3 Binding carriers | Neurons or directions carry the link between `c` and 19 | Ablation swaps values between variables more than it adds noise |
| H2-4 Routers | Low J-share neurons shape the attention queries that fetch the value | Ablation changes attention from C to W; uninterpretable readouts; effect runs through a specific head |
| H2-5 Distributed only | No small set is necessary; the value is spread over many neurons and directions | Ablation needs large sets (as for facts); small neuron sets span little of a DAS subspace |
| H2-6 Context-dependent | The same neuron does different jobs in different tasks | Readout fixed (weights) but causal effect changes across tasks |

**Predicted outcomes:**

| Test | Value writers | Identity | Binding | Routers | Distributed |
| --- | --- | --- | --- | --- | --- |
| J-lens readout | Number tokens | Variable names | Mixed or none | None (low J-share) | Scattered |
| Ablate small set | Value lost or noisy | Wrong variable fetched | Values swapped | Attention to W drops | Little effect until large sets |
| Inject output vectors | Consumer follows injected value | Fetches another variable | Swaps | Changes which position is read | Weak |
| Overlap with DAS subspace | High | Low | Partial | Low | Low |

**NEW RECOMMENDATION:** E1's pointer/payload result should decide which hypotheses get the most effort. If E1 finds pointers, prioritise H2-2 and H2-4. If it finds payloads, prioritise H2-1.

## Benchmarks and datasets

E2 reuses E1's data at E1's confirmed sites. The only new data is a held-out value set, plus a generic text sample for computing J-lens.

| Dataset | Type | Role in E2 | Limits |
| --- | --- | --- | --- |
| D-GEN (shared with E1) | Custom generator | Candidate selection on a discovery split; confirmation on a held-out split with unseen values | Single-digit values |
| D-GEN identity pairs | Custom generator | Pairs differing only in which variable is queried (for identity-writer contrast) | Needs E1's two-value items |
| F-EXEC small-value subset | Realistic traces | Generalisation of the candidate set to real programs | Multi-token values excluded |
| Shone & Dunlap fact-recall prompts | Existing; positive control | Reproduce the paper's "random sets never change answers" control on our model | Facts, not computation |
| Generic text sample (e.g., a pretraining-like corpus slice) | Existing | Input averaging for the J-lens Jacobian | Choice of sample affects the average |

**Value-token issue (UNRESOLVED):**

- J-lens reads single tokens.
- Qwen3 writes "19" as "1" and "9", so J-lens can only see digit tokens.
- Llama 3 may keep multi-digit numbers as single tokens. This is unverified and must be checked before relying on it.
- Olmo 3 groups digits in threes (25 Nov model report).
- The model choice therefore directly affects how useful J-lens is for E2.

## Tools and methods

J-lens only nominates candidates. Every claim needs ablation, injection and a consumer-level test against size-matched random sets.

| Method | What it measures | What it can show | What it cannot show |
| --- | --- | --- | --- |
| Attribution (activation × gradient, checked by patching) | Each neuron's estimated contribution to the logit difference at C | Ranked candidates | Exact effects; nonlinear interactions |
| Contrast selection | Neurons whose activation tracks value or identity across matched pairs | Value-sensitive and identity-sensitive candidates | Use |
| J-lens readout and J-share | What a neuron's output vector promotes, from weights alone | What a neuron writes; candidate routers (low J-share) | Use; context-specific roles; multi-token values |
| Resample and mean ablation | Effect of removing a set's contribution | Necessity under that ablation | Necessity when backups exist (self-repair) |
| Output-vector injection | Effect of adding α · w\_i | Sufficiency of a direction | Native use; may be off-manifold |
| Neuron-level interchange | Set candidate activations to their donor-run values | Whether the set carries the value (the neuron version of E1's payload swap) | Distributed contributions outside the set |
| Direct vs total effect; conditional co-ablation | Effect with and without downstream compensation | How much self-repair hides |  |
| Constrained low-rank DAS (pyvene) | A subspace that supports interchange | Reference for how much a neuron set spans | Vacuity without constraints (Sutter et al.) |
| Head query vs key/value patching | Which side of an attention head a router affects | Router mechanism (H2-4) |  |

**Rule (PROPOSED):** a neuron claim needs the downstream program-implied answer to move, not only a local readout. Zero ablation is not primary, because SwiGLU activations can be negative and zero is not neutral.

## Design, step by step

E2 runs in seven steps at a target value and site taken from E1. Candidates come from three independent routes and are tested on held-out values (PROPOSED).

1. **Prerequisite gate.**
   - E1 has a confirmed site: positive controls passed and a route beats controls.
   - Reproduce the Shone & Dunlap random-set control on a fact-recall prompt in our model.
2. **Candidate identification (three routes, then intersect).**
   - Attribution for every MLP neuron in layers before C, checked by real patching on a subsample.
   - Contrast selection from value pairs and identity pairs at matched positions.
   - J-lens readout of output vectors, classified as number token, variable name, operator or none; J-share compared with random directions at the same layer.
3. **Classification.** Tag each candidate by readout type and by attribution site (near S, W, P or C).
4. **Necessity.**
   - Ablate candidate sets with resample ablation (primary) and mean ablation.
   - Measure the value at C and the final program-implied answer.
   - Plot ablation curves by set size: attribution-ranked vs random.
5. **Sufficiency.**
   - Output-vector injection at matched α.
   - Neuron-level interchange from a donor with a different `c`.
   - Success means the consumer's answer equals the injected or donor value's implied answer.
6. **Group structure.**
   - Fit a constrained low-rank DAS subspace on the same data.
   - Measure how much of it the best neuron set's output vectors span.
   - Test low J-share candidates for effects on attention from C to W (H2-4).
7. **Generalisation.** Test on held-out values, held-out programs, the F-EXEC subset and a second model.

**Variables:**

| Kind | Variables |
| --- | --- |
| Independent | Value; variable identity; operation; site (S, W, P, C); layer; selection route (attribution, contrast, J-lens, random); intervention type; model |
| Dependent | Change in logit difference at C; neuron-level IIA; ablation-curve area; injection success rate; off-target KL on unrelated text; attention change C to W |

**Controls:**

| Control | Purpose |
| --- | --- |
| Random same-layer, same-size neuron sets | The neuron-basis paper's key control |
| Norm-matched random directions for injection | Rules out "any push moves the answer" |
| Injection at a non-consumer position | Position specificity |
| Held-out values never used in selection | Prevents overfitting to the discovery set |
| Wrong-variable control (select for `c`, test on `e`) | Variable specificity |
| Two ablation types | Ablation-choice sensitivity (Miller et al.) |
| Direct vs total effect; co-ablation of top backups | Self-repair accounting |
| Random-init model for DAS | Vacuity check |

**Statistics:** item-clustered bootstrap; permutation tests against random-set distributions (e.g., candidate effect above the 95th percentile of 100 random sets); discovery/confirmation split; Holm correction across layers.

**Falsification:**

- **H2-1 rejected** if no attributed set below a pre-set size beats size-matched random sets in both ablation and injection on held-out values.
- **H2-4 rejected** if ablating low J-share candidates changes attention from C to W no more than random sets.
- **"J-lens adds information" rejected** if J-lens-selected sets never beat attribution- or contrast-selected sets of equal size.

**What results would mean:**

| Result | Meaning |
| --- | --- |
| Small set beats random in ablation and injection | Localised carriers for computed values; first such result |
| Only large sets matter; DAS subspace not spanned by small sets | Distributed format, matching the facts result |
| Routers found | Mechanism for pointer-style access |
| Readouts move but answers do not | Neurons write the value but the computation does not need them |

## What we must build, compute and cost

E2 needs about 18 to 45 A100-40GB hours (about ₹1,500 to ₹3,800). Computing J-lens for an 8B model is the largest single cost.

**Engineering (needs PI approval before any starts):**

1. Neuron-level hooks for SwiGLU MLPs: read and set activations; positive and negative signs handled separately.
2. Attribution with patching verification.
3. J-lens computation: input-averaged Jacobian per layer on a generic text sample; readouts and J-share; random-direction baselines.
4. Ablation and injection library with random-set sampling.
5. Constrained DAS (pyvene) plus span measurement.
6. Head query vs key/value patching (shared with E1).

| Part | A100-40GB hours | ₹ |
| --- | --- | --- |
| Attribution, ablation, injection | 8 to 15 | 670 to 1,260 |
| J-lens rows (task-domain and generic) | 10 to 30 | 840 to 2,520 |

**Saving option (UNRESOLVED):** Gurnee et al. report J-lens readouts for some open models on Neuronpedia. Whether Qwen3-8B or Llama-3.1-8B is covered is unverified. If either is covered, the J-lens cost could drop sharply.

**Feasibility:** medium.

## Risks, novelty, links and PI decisions

E2's main risk is that J-lens is weakest exactly where E2 works, on small numbers split into digit tokens. So J-lens is one candidate route among three, never evidence.

| Risk | Mitigation |
| --- | --- |
| J-lens blind to small numbers and multi-token values | Three candidate routes; model choice (tokeniser) |
| Averaged Jacobian misrepresents context-specific use | Always confirm causally on task prompts |
| Program execution may be an "automatic" computation that bypasses J-space (Gurnee et al.) | Treat a J-lens null as uninformative; rely on attribution and contrast |
| Self-repair hides necessity | Direct vs total effects; co-ablation |
| Injection off-manifold | α within natural activation range; report off-manifold distance |
| Selection overfits to the discovery set | Held-out values and programs |
| E1 finds no localisable site | E2 shifts to group-level and DAS-span analyses, or is deferred |

**Novelty:**

- Output-vector analysis has been applied to facts, concepts and safety applications. It has not been applied to computed values in multi-step reasoning, since the neuron-basis paper has no arithmetic or multi-step experiments.
- Neuron-level arithmetic circuits exist for single-step addition.
- Novelty is medium and depends on E1.
- Pre-emption risk is medium: a Part 2 of the neuron-basis series could extend to reasoning, though none was announced in what I read.

**Relationship to the other experiments:**

- **E1** supplies the site and the route.
- **E3** could test whether provenance is written by separate neurons.
- **E4**'s binding arm could reuse H2-3 tests.
- **E6** could compare carriers across checkpoints.

**Decisions for the PI:**

- [ ] Accept E2 as stage 2 of E1 (RQ1-D2)
- [ ] Model choice given tokenisation (Qwen3-8B vs Llama-3.1-8B vs Olmo 3 7B)
- [ ] Compute our own J-lens, or first check Neuronpedia coverage
- [ ] Maximum set size for the H2-1 falsification threshold (set after pilots)
- [ ] Read the remaining \~70% of Gurnee et al. and the neuron-basis applications post before freezing
