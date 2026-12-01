# RC RQ1 E3: Provenance and Correctness Representations

Dec 1, 2026 · @Adya

## Status and how to read this

E3 is a proposal. Its provenance arm is designed to share items with E1, and its correctness arm is a supporting measurement. Only RQ1-PI-01 is approved: all six experiments stay in the registry. Nothing is frozen and no compute has been spent.

- **Source:** RC\_RQ1\_Experimental\_Design\_2026-11-29 (section 5.3), the synthesis and the literature audit.
- **Labels:** ESTABLISHED, PROPOSED, NEW RECOMMENDATION, UNRESOLVED, APPROVED (defined in the E1 doc).
- **Four concepts, kept separate throughout:**

| Concept | Definition | Example |
| --- | --- | --- |
| Provenance | Where a value came from in the context | Copied (`c = 19`), computed (`c = 7 + 12`), retrieved from memory (`c = players on a soccer team`), or reported by a source of stated reliability ("a note that is often wrong says c = 19") |
| Correctness | Whether the value equals the executor's ground truth | 19 is correct; 18 is not |
| Confidence | The model's own uncertainty over the value | Output probability or sampling agreement |
| Source reliability | A property of a stated source, not of the value | "often wrong" |

## The claim, the question and the link to RQ1

E3 asks whether a value's internal code also records where the value came from and whether it is right, and whether later steps use that record.

**Question (PROPOSED):** does the model hold a value together with information about its provenance and correctness, in a way later computation uses?

**Claim being tested:** at the consumer C, with the value held fixed, the internal state differs by provenance in a separable direction. Swapping that direction changes provenance-sensitive behaviour, such as which of two conflicting values the model trusts, without changing the value itself.

**Claims we could make:**

- **If H3-2 holds:** "Computed values carry a provenance tag that later steps use."
- **If H3-1 holds:** "The value code is the same whatever its origin; provenance is not carried with the value." This is a clean, useful negative.

**What E3 cannot claim:** anything about why errors arise or how they are recovered. That is RQ3. The correctness arm stays a representational measurement: is a correctness signal attached to the value, and is it read with it?

| RQ1 dimension | E3's contribution |
| --- | --- |
| Information (main) | Provenance and correctness as information attached to values |
| Format (partial) | Whether that information is fused with the value code or kept separate |
| Organisation | Not covered |

**Why provenance matters for RQ1:** if values carry origin tags, the internal state is richer than a list of variable-value pairs. That would change what RQ2 and RQ3 must track.

## What is known and what is open

Two things have been studied, but not inside a computation: whether a model answers from context or from memory, and copy vs compute in small models.

| Finding | Status | Source |
| --- | --- | --- |
| Mid-layer activations predict whether the model answers from context or from parametric memory | ESTABLISHED (probes; answer level) | Tighidet et al., BlackboxNLP 2024 (abstract); arXiv 2602.22787 (abstract) |
| Copied vs computed intermediate values can be separated with minimal-pair tests; single-prompt probes can read copied inputs | Reported (small models) | Shalev Merin 2610.28498 (abstract) |
| Error and correctness are decodable at step and answer tokens | ESTABLISHED (decodable) | Orgad et al., ICLR 2025 (full); Sun et al., EMNLP 2025 (full); Nguyen et al., EMNLP 2026 (full) |
| Correctness signals rarely work as levers | ESTABLISHED (mostly abstract-level) | Yuan et al. 2605.09502; Jia & Mu 2609.25366; Dalton 2611.13552 |
| Editing one of two agreeing copies rarely moves the output | ESTABLISHED (one preprint) | Kang et al., submitted COLM 2026 (full) |

**Open (UNRESOLVED):**

- Whether provenance is part of an intermediate value's code at the consumer.
- Whether it changes how the value is used.
- Whether correctness is attached to the value code or is a separate monitor read elsewhere.
- No paper found on provenance attached to an intermediate value and its causal use.

## Competing hypotheses

Four hypotheses differ on whether provenance and correctness travel with the value and whether intervening on them changes behaviour (PROPOSED).

| ID | Hypothesis | Prediction |
| --- | --- | --- |
| H3-1 Shared untagged code | The value code is the same whatever the origin; provenance is not carried | A value subspace fitted on computed values transfers to copied and retrieved ones at near within-origin accuracy; no provenance information at C beyond position cues |
| H3-2 Provenance-tagged code | Provenance sits in a separate direction attached to the value | Provenance decodable at C with value fixed; swapping it changes provenance-sensitive behaviour without changing the value |
| H3-3 Correctness-tagged code | A correctness signal is attached to and read with the value | Manipulating it changes reliance on the value (e.g., the consumer shifts from W toward recomputing from S) |
| H3-4 Separate monitor | Provenance and correctness are decodable elsewhere (e.g., end of step) but not attached to the value read at C | Decodable, but interventions at C do nothing to value use |

**Expected outcomes:**

| Test | H3-1 | H3-2 | H3-3 | H3-4 |
| --- | --- | --- | --- | --- |
| Cross-origin transfer of value subspace | Near within-origin | Lower | Near within-origin | Near within-origin |
| Provenance swap, value fixed | No effect | Changes conflict choices | No effect | No effect |
| Correctness steering at C | No effect | No effect | Changes reliance on W | No effect |
| Conflict choices | Follow recency only | Follow provenance | Follow correctness signal | Follow recency only |

## Benchmarks and datasets

No existing benchmark varies a value's provenance with the value held fixed, so E3 needs new D-GEN item families. Existing knowledge-source benchmarks serve only as positive controls.

| Dataset | Type | Role in E3 | Limits |
| --- | --- | --- | --- |
| D-GEN provenance quartets | Custom (to build) | For each value v, four matched items: copied, computed, retrieved, unreliable report; positions matched by padding | Surface form differs by origin |
| D-GEN conflict items | Custom (to build) | Two values for one variable from different provenances ("computed c = 19", later "the log records c = 23"), with order counterbalanced to separate provenance from recency | Needs a model that resolves conflicts above chance |
| D-GEN value-varied within origin | Custom (to build) | Fit the value code per origin |  |
| Natural-error pairs | Harvested from model runs (yield unknown) | Correct vs incorrect at a fixed value v' | Confounded with item difficulty |
| Accidentally-correct items | Harvested (rare) | A wrong operation yields the right value (e.g., 2 + 2 computed as 2 × 2) | Needs a written trace to label; small n |
| Retrieved-quantity pre-test set | Custom | Restrict "retrieved" items to quantities the model answers correctly | Restricts the value set |
| Context-vs-memory tasks (Tighidet et al. setting) | Existing; positive control | Replicate knowledge-source decodability on our model | Answer level only |
| F-EXEC subset | Realistic traces | Natural mix of copied (literals) and computed (expressions) values for generalisation | No retrieved or unreliable origins |

**NEW RECOMMENDATION:**

- Build the copied and computed origins first. They share E1's items directly.
- Treat "retrieved" and "unreliable report" as a second wave. They bring the strongest surface-form confounds.
- This is a PI decision (RQ1-D7).

## Tools and methods

E3 uses probes only to localise provenance. The evidence comes from swaps and steering at C with the value held fixed.

| Method | What it measures | What it can show | What it cannot show |
| --- | --- | --- | --- |
| Constrained DAS or difference-of-means value subspace per origin | Value code at C for each origin | Whether the value code is shared (cross-origin transfer accuracy) | That the code is used, without interventions |
| Selective probes with shuffled-label control tasks | Provenance decodability at C, value and position matched | Where provenance information sits | Use; may read surface form |
| Principal angles between subspaces | Overlap of value, provenance and correctness directions | Fused vs separate format | Causal role |
| Provenance swap (value fixed) | Patch the provenance subspace, or the defining line's residual, from a same-value donor with different provenance | Whether provenance changes behaviour (H3-2) | Fine-grained mechanism |
| Value swap (provenance fixed) | The converse | That the two subspaces separate |  |
| Correctness steering at C | Add a correctness direction fitted on natural correct vs incorrect at fixed value | Whether correctness changes reliance on W (H3-3) | Native use; may be off-manifold |
| Conflict-choice readout | Which of two values the consumer uses | Behavioural measure of provenance use | Mechanism alone |

**Libraries:** the same as E1 (PyTorch hooks, nnsight, pyvene for constrained DAS).

## Design, step by step

E3 runs in six steps. The provenance swap with the value held fixed is the decisive test; the correctness arm runs only if natural errors are frequent enough (PROPOSED).

1. **Prerequisites.**
   - E1 confirms a value site at C.
   - The model resolves conflict items above chance; this is a behavioural pre-test.
   - Replicate a context-vs-memory decodability result as a positive control.
2. **Behavioural readout.**
   - Run conflict items in both orders.
   - If choices follow provenance beyond recency, provenance is used behaviourally.
   - If they follow recency only, the mechanistic arm still runs but is expected to support H3-1 or H3-4.
3. **Value code per origin.**
   - Fit constrained value subspaces at C per origin.
   - Measure cross-origin transfer accuracy relative to within-origin accuracy.
4. **Provenance localisation.**
   - Selective probes at C with value and position matched, against a shuffled-label control.
   - Principal angles between the value and provenance subspaces.
5. **Causal tests.**
   - Provenance swap with the value fixed: does the conflict choice change?
   - Value swap with provenance fixed: positive control showing the subspaces separate.
6. **Correctness arm (supporting).**
   - Fit a correctness direction on natural correct vs incorrect items at a fixed value, matched for difficulty within items.
   - Steer at C and measure attention to W and reliance on reconstruction from S.

**Variables:**

| Kind | Variables |
| --- | --- |
| Independent | Provenance (copied, computed, retrieved, unreliable); value; correctness (natural); order in conflict items; padding/position |
| Dependent | Cross-origin transfer accuracy; provenance decodability (selectivity-controlled); conflict-choice shift under swaps; change in reliance on W under correctness steering |

**Controls:**

| Control | Purpose |
| --- | --- |
| Value-matched and position-matched items; padding | Separate provenance from value and position |
| Frequency-matched values | Avoid common-number effects |
| Shuffled-label probe control tasks | Probe selectivity |
| Norm-matched random directions | Rule out generic disturbance |
| Random-init model through DAS | Vacuity check |
| Within-item difficulty matching for correctness | Natural errors cluster on hard items |
| Order counterbalancing in conflicts | Separate provenance from recency |

**Statistics:**

- Mixed-effects models with item random effects.
- TOST for "no effect" claims against a PI-set margin.
- Discovery/confirmation split.

**Falsification:**

- **H3-2 rejected** if provenance swaps move conflict choices by less than the margin while value swaps (the positive control) work.
- **H3-3 rejected** if correctness steering at C changes reliance on W no more than norm-matched random directions.

**What results would mean:**

| Result | Meaning |
| --- | --- |
| H3-2 supported | Values carry a usable origin tag; RQ1 state is richer than variable-value pairs |
| H3-1 supported | Origin is not part of the value code: clean negative |
| H3-4 supported | Provenance and correctness are monitored separately and not used at the read site; matches the "decodable but not a lever" literature |
| Behavioural pre-test fails | Provenance has no behavioural role in this model; the mechanistic arm is low priority |

## What we must build, compute and cost

The provenance arm is cheap because it reuses E1's infrastructure: about 4 to 8 A100-40GB hours (₹340 to ₹670). The correctness arm's cost depends on how often the model makes natural errors, which has not been measured.

**Engineering (needs PI approval before any starts):**

1. D-GEN extensions: provenance quartets, conflict items with counterbalanced order, padding and position matching.
2. Retrieved-quantity pre-test (second wave).
3. Natural-error harvesting and difficulty matching (shared with RQ3 infrastructure).
4. Selective probe pipeline with shuffled-label controls.
5. Subspace swap and steering code (extends E1's library).

| Part | A100-40GB hours | ₹ |
| --- | --- | --- |
| Provenance arm | 4 to 8 | 340 to 670 |
| Correctness arm (incl. natural-error harvesting) | UNRESOLVED; depends on error yield |  |

**Feasibility:**

- Medium for the provenance arm.
- Lower for the correctness arm: within-item designs limit sample size, and accidentally-correct items are rare.

## Risks, novelty, links and PI decisions

E3 has the weakest construct validity of the six experiments: provenance is easily confused with surface form, such as line length, wording and position.

| Risk | Mitigation |
| --- | --- |
| Provenance confounded with surface form | Padding, position matching, value matching; copied/computed first |
| Retrieved values restrict the value set and add knowledge confounds | Second wave; pre-test |
| Correctness confounded with difficulty | Within-item designs; difficulty covariates |
| Correctness arm drifts into RQ3 (errors) | Keep it representational: attachment and reading, not error dynamics |
| No stable value code from E1 | Nothing to attach provenance to; defer E3's mechanistic arm |

**Novelty:**

- Context-vs-memory provenance at the answer level exists (Tighidet et al.; 2602.22787).
- Copy-vs-compute probing exists in small models (Shalev Merin).
- No paper found on provenance attached to an intermediate value and its causal use in conflict resolution.
- Novelty is medium; construct-validity risk is high.

**Relationship to the other experiments:**

- **E1:** copied vs computed items are E1's items, and E1's value subspaces are reused.
- **E2:** could test whether provenance has separate neuron carriers.
- **E4:** provenance could be a node attribute in a structured state.
- **E6:** whether reasoning training changes provenance use.

**Decisions for the PI:**

- [ ] Accept: provenance arm integrated with E1; correctness as supporting (RQ1-D3)
- [ ] Provenance definitions, and whether "retrieved" and "unreliable" are included (RQ1-D7)
- [ ] Equivalence margin for H3-2 and H3-3
- [ ] Promote E3 to an independent experiment only if E1 finds a stable value code
