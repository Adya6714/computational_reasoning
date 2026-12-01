# RC RQ1 E4: Organisation and Dependency Representations

Dec 1, 2026 · @Adya

## Status and how to read this

E4 is a proposal with three arms. The binding arm is planned to share infrastructure with E1, the dependency arm runs as an independent secondary study, and the graph/hierarchy arm is deferred. Only RQ1-PI-01 is approved: all six experiments stay in the registry. Nothing is frozen and no compute has been spent.

- **Source:** RC\_RQ1\_Experimental\_Design\_2026-11-29 (section 5.4), the literature audit, and the 30 Nov review.
- **Labels:** ESTABLISHED, PROPOSED, NEW RECOMMENDATION, UNRESOLVED, APPROVED (defined in the E1 doc).
- **Three objects, kept separate:**

| Object | Meaning | Example |
| --- | --- | --- |
| Value | What number a variable has now | c is 19 |
| Binding | Which variable a value belongs to | 19 belongs to c, not e |
| Dependency | A variable's value is determined by others through an operation | c depends on a and b |

A "structured state" claim needs bindings and dependencies each to be represented, and each to be changeable by intervention **without** changing the values.

## The claim, the question and the link to RQ1

E4 asks how computed values are linked to each other. Is "c depends on a" held as its own representation, separate from c's value, and do such links compose into a structure?

**Research questions (PROPOSED):**

- **Q4.1:** are bindings of computed values coded in the same subspace as bindings of given values (binding IDs)?
- **Q4.2:** is a dependency represented separately from values at the formula line, so that swapping it changes which updates propagate?
- **Q4.3:** do dependency codes compose along chains and transfer across names and positions (graph-like), or is the formula text re-read at query time?

**The core problem:**

- In ordinary Python, `c = a + b` stores a copy. Changing `a` later does not change `c`, so a model never needs to keep the dependency.
- Probing whether a dependency is decodable cannot show it is used.

**Proposed fix: reactive cells (PROPOSED).** Spreadsheet-like semantics are stated in the prompt: `c := a + b` means c always equals a + b. A later update to `a` then requires the dependency to answer correctly.

```
a = 7
b = 12
c := a + b      # formula
d := c * 2      # formula
a = 9           # update
What is d?      # 2 × (9 + 12) = 42
```

**Claim being tested:** a dependency code at the formula line can be swapped from a donor (`c := e + b`, with e equal to a at definition time, so c's value is identical). After the swap, updates to e, not a, propagate to c.

**Claims we could make:**

- **If it works:** "Dependencies between computed values are represented separately from the values, and \[do / do not\] compose into chains."
- **If the model re-reads the formula text instead (H4-1):** this is a clean negative.

| RQ1 dimension | E4's contribution |
| --- | --- |
| Organisation (main) | Bindings, dependencies, composition |
| Information (partial) | Dependencies as information |
| Format | Not the focus |

## What is known and what is open

Bindings of given facts are well understood, and dependency structure is decodable. No study separates a dependency from a value causally.

| Finding | Status | Source |
| --- | --- | --- |
| Binding IDs: compact, additive, mostly order-based codes; swapping them swaps bindings (0.97 / 0.99 in LLaMA-30b) | ESTABLISHED (given facts) | Feng & Steinhardt, ICLR 2024 (full) |
| Positional, lexical and reflexive retrieval mechanisms mix | ESTABLISHED | Gur-Arieh, Geva & Geiger, ICLR 2026 (full) |
| Entity × relation "cell" codes in 2 to 5 dimensions | Moderate | Dai et al., ACL 2026 (full) |
| DAG depth, distance and adjacency are decodable, peaking mid-layer; steering toward the true DAG fixes some errors | Weak to moderate (probes + steering) | Zhong et al. 2601.17593 (abstract) |
| Dependency flags decodable in a toy model | Weak (toy, probes) | Ye et al., Physics of LMs 2.1 |
| State assembled at query time, not carried as a running state | Moderate | Tang et al., ICML 2026 (full); Oh & Demberg (full) |
| Single swap operations resolved lazily at readout | Moderate (one swap) | Oh & Demberg 2606.08644 (full) |

**Open (UNRESOLVED):**

- Whether bindings of computed values use the binding-ID subspace.
- Whether a dependency is represented separately from values.
- Whether dependencies compose.
- Whether a full graph object exists. No ground truth exists for this today, so it is not measurable now.

## Competing hypotheses

Four hypotheses separate re-reading the formula text from holding a dependency code (PROPOSED).

| ID | Hypothesis | Prediction |
| --- | --- | --- |
| H4-1 Text re-reading | Dependencies are not held; the model re-reads the formula line at query time | Patching the formula line's internal state has no effect beyond text edits; renaming variables after the formula breaks performance |
| H4-2 Dependency code at the formula | A compact code at the formula line says "depends on a" | Swapping it from a `c := e + b` donor (equal values) makes updates to e, not a, propagate, while values are unchanged |
| H4-3 Graph organisation | Dependency codes compose along chains and transfer across names and positions | Swapping c's dependency changes d's answer predictably; codes fitted in one program transfer to another |
| H4-4 Shared binding subspace | Computed-value bindings use the same binding-ID subspace as given values | Feng-style binding-ID swaps exchange computed values between variables |

**Alternatives to rule out:**

- Positional cues: the formula's position predicts the dependency.
- Lexical matching of variable names.
- Query-time aggregation from the text (Tang-style).

**NEW RECOMMENDATION:** run the dependency swap on ordinary Python assignments too, where the dependency is not needed for the answer.

- If a dependency code is present there, the model represents dependencies even when it does not need to. That would be informative in itself.
- If it is present only in reactive programs, representation tracks task demand.

## Benchmarks and datasets

E4 needs a reactive-cell mode in D-GEN; nothing existing makes dependencies behaviourally necessary. Binding tasks and DAG-probing settings serve as anchors.

| Dataset | Type | Role in E4 | Limits |
| --- | --- | --- | --- |
| D-GEN reactive mode | Custom (to build) | Formulas (`:=`), updates, queries; chain, fan-in and fan-out structures; value-identical donor pairs | 8B models may not follow reactive semantics |
| D-GEN plain-assignment mode | Custom (shared with E1) | Same programs with `=`: does a dependency code exist when it is not needed? (NEW RECOMMENDATION) |  |
| Feng & Steinhardt binding tasks | Existing; positive control | Replicate binding-ID swaps on our model before applying them to computed values | Given facts only |
| CausalToM / lookback tasks | Existing; positive control | Shared with E1 | Given facts |
| Zhong et al. DAG-probing setting | Existing; correlational baseline | DAG-depth probes as the probe-only comparison | Probes cannot show use |
| Spreadsheet-style real data (e.g., formulas in public spreadsheets) | Not audited | Possible realism check later | No audited source in our notes; do not assume |

**Reactive-mode generator needs:**

- An executor that implements reactive semantics.
- Pairs where two variables share a value at definition time, so dependency swaps cannot be explained by value changes.
- Logged positions of formula lines, updates and queries.
- Settings:
  - number of variables;
  - chain length (2 to 3 feasible);
  - number and position of updates;
  - renaming after the formula;
  - line order.

**Pre-test with a stop rule:** measure 8B accuracy on post-update queries. If it falls below a PI-set threshold, the dependency arm cannot be analysed on correct items and pauses.

## Tools and methods

The decisive tool is a dependency interchange from value-identical donors. Probes of DAG properties are a baseline only.

| Method | What it measures | What it can show | What it cannot show |
| --- | --- | --- | --- |
| Feng-style binding-ID mean interventions | Effect of adding binding-ID difference vectors | Whether computed-value bindings share the given-value binding subspace (H4-4) | Dependency structure |
| Dependency interchange at the formula line (value-identical donor) | Which updates propagate after the swap | A dependency code separate from values (H4-2) | Whether it composes |
| Chain swaps | Effect of swapping c's dependency on d | Composition (H4-3, partial) | A full graph object |
| Subspace transfer across programs, names and positions | Whether a fitted dependency subspace works elsewhere | Abstract vs position-bound codes |  |
| Text edits and post-formula renaming | Whether performance depends on re-reading the formula text | Text re-reading (H4-1) | Internal mechanism |
| DAG-property probes | Decodability of depth and adjacency | Correlational baseline | Use |
| Constrained low-rank DAS (if needed) | A distributed dependency subspace | Location of the code | Vacuity without constraints |

**Libraries:** the same as E1 (PyTorch hooks, nnsight; pyvene only for constrained DAS).

## Design, step by step

E4 runs in six steps. The reactive-semantics pre-test is a go/no-go gate for the dependency arm (PROPOSED).

1. **Positive controls.** Replicate Feng-style binding-ID swaps on given values in our model.
2. **Binding arm (Q4.1, shared with E1).** Apply binding-ID swaps to computed values in D-GEN and compare their success with given values.
3. **Reactive pre-test.** Measure accuracy on post-update queries by chain length and number of variables. Stop the dependency arm if accuracy is below the PI-set threshold.
4. **Dependency arm (Q4.2).**
   - Donor `c := e + b`, recipient `c := a + b`, with a = e at definition time.
   - Patch the formula line's positions over a layer range.
   - Present an update to a or to e, then query c or d.
   - H4-2 predicts the recipient now tracks updates to e.
   - Run the same swap on plain assignments (NEW RECOMMENDATION).
5. **Graph arm, partial (Q4.3).**
   - Chains of 2 to 3: does a swap at c's formula change d's propagation?
   - Transfer a fitted dependency subspace to new programs, names and positions.
6. **Text re-reading tests (H4-1).** Rename variables after the formula; edit the formula text versus patching the formula's internal state.

**Variables:**

| Kind | Variables |
| --- | --- |
| Independent | Formula vs assignment; dependency structure (chain, fan-in, fan-out); number of variables; number and position of updates; line order; renaming; whether two variables share a value at definition |
| Dependent | Post-update accuracy; dependency-swap IIA (output follows the donor's dependency); binding-swap success; transfer IIA across programs |

**Controls:**

| Control | Purpose |
| --- | --- |
| Value-identical donors | Value patches cannot explain dependency effects |
| Random-direction and unrelated-line patches | Rule out generic disturbance |
| Post-formula renaming | Tests text re-reading |
| Position shifts | Rule out positional cues |
| Random-init model for any learned subspace | Vacuity check |

**Statistics:** mixed-effects models with item random effects; discovery/confirmation split; TOST for nulls.

**Falsification:**

- **H4-2 rejected** if dependency swaps from value-identical donors move propagation by less than the margin while binding swaps (the positive control) work.
- **H4-3 rejected** if chain swaps do not change downstream propagation, or if subspaces fail to transfer across names and positions.
- **H4-1 supported** if internal-state patches do nothing and renaming after the formula breaks performance.

**What results would mean:**

| Result | Meaning |
| --- | --- |
| H4-2 + H4-3 | Dependencies are held separately from values and compose: first causal evidence for structured computational state |
| H4-2 only | Dependency codes exist but are local (no composition) |
| H4-1 | No held dependencies; structure is re-derived from text at query time, consistent with query-time aggregation |
| Codes present in plain Python too | Models represent dependencies even when not required |
| Pre-test fails | Reactive semantics too hard for 8B; the dependency arm pauses |

**What is not measurable now:** a full graph object and hierarchical organisation. There is no ground truth for "the model's graph", and DAG probes cannot establish an object.

## What we must build, compute and cost

E4 needs about 8 to 15 A100-40GB hours (₹670 to ₹1,260). The main engineering item is a reactive-semantics executor in D-GEN.

**Engineering (needs PI approval before any starts):**

1. Reactive-mode executor and generator: formulas, updates, value-identical donor pairs, position logging.
2. Binding-ID swap code (Feng-style) for given and computed values.
3. Formula-line interchange and chain-swap code (extends E1's library).
4. Subspace transfer evaluation across programs, names and positions.
5. Pre-test harness with the stop rule.

| Part | A100-40GB hours | ₹ |
| --- | --- | --- |
| Pre-test, binding arm, dependency arm, partial graph arm | 8 to 15 | 670 to 1,260 |

**Feasibility:** medium. Everything depends on the reactive pre-test. E4 is the most independent experiment: it needs only the shared generator and the positive controls, not E1's results.

## Risks, novelty, links and PI decisions

E4's main risk is that an 8B model cannot follow reactive semantics reliably. That would leave no correct items to analyse.

| Risk | Mitigation |
| --- | --- |
| Reactive semantics too hard for 8B | Pre-test with stop rule; short chains |
| Model re-reads formula text (H4-1) | A clean negative; report it |
| Positional or lexical shortcuts | Position shifts; renaming controls |
| Results specific to reactive tasks | Plain-assignment comparison (NEW RECOMMENDATION) |
| Graph claims overreach | Defer graph and hierarchy; no full-graph claim |

**Novelty:**

- DAG probing and steering exist (Zhong et al.).
- No paper found on causal separation of dependency from value with reactive semantics.
- Novelty is medium-high. The main risk is a negative result if the model re-reads the text.

**Relationship to the other experiments:**

- **E1:** shares the generator and positive controls; the binding arm reuses E1's computed values.
- **E2:** could map dependency carriers at the neuron level.
- **E3:** provenance could be a node attribute.
- **E5:** width and dependency-count settings come from E5.
- **E6:** whether dependency codes appear only after reasoning training.

**Open conflict:** synthesis DR-15 defers "dependent updates"; the RQ1 design brings them back as E4. The PI decides.

**Decisions for the PI:**

- [ ] Reactive-cell semantics as the dependency task (RQ1-D6)
- [ ] E4 dependency arm as an independent secondary study (RQ1-D4)
- [ ] Add the plain-assignment comparison arm
- [ ] Stop-rule threshold for the reactive pre-test
- [ ] DR-15 vs RQ1-D4
- [ ] Novelty Auditor pass on E4 before freezing
