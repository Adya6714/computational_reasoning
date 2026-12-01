# RC RQ1 E5: Capacity, Interference, Distance and Redundancy

Dec 1, 2026 · @Adya

## Status and how to read this

E5 is a proposal with two parts:

- a cheap standalone behavioural map;
- settings (width, depth, distance, redundancy, competitors) that are also built into E1 and E4.

Candidate coexistence (several values held at once) is deferred because no decisive test exists yet. Only RQ1-PI-01 is approved: all six experiments stay in the registry. Nothing is frozen and no compute has been spent.

- **Source:** RC\_RQ1\_Experimental\_Design\_2026-11-29 (section 5.5) and the literature audit.
- **Labels:** ESTABLISHED, PROPOSED, NEW RECOMMENDATION, UNRESOLVED, APPROVED (defined in the E1 doc).

| Term | Meaning |
| --- | --- |
| Width | Number of live variables at the query |
| Depth | Number of operations on the path to the queried value |
| Distance | Tokens between a value's creation and its use |
| Redundancy | Number of written copies of a value |
| Competitors | Stale or distractor values for the same or similarly named variables |
| K50 | Width at which accuracy falls to 50% |

## The claim, the question and the link to RQ1

E5 asks how the representation of computational state changes as load grows, which pieces interfere, and whether redundant copies are held and used interchangeably.

**Question (PROPOSED):** as the information the model must hold grows, how does its representation change, which pieces interfere, and can several candidate values coexist?

**Claim being tested:** width, depth, distance, redundancy and competitor similarity have separable effects on accuracy and on per-variable representational quality. Their pattern tells apart three accounts: width-limited (entangled codes), distance-limited (positional noise) and selection-limited (stale competitors).

**Claim we could make:** "In model X, computed-state failures are mainly \[width / distance / selection\]-limited, and redundant copies are \[used interchangeably / ignored / used only when recent\]."

| RQ1 dimension | E5's contribution |
| --- | --- |
| Organisation (main, via redundancy) | Whether a value is held in several places and used interchangeably |
| Information (partial) | How many items are held, and with what quality |
| Format (partial) | Whether the format (E1's route weights) shifts with distance and load |

**NEW RECOMMENDATION:** treat E5 mostly as a modifier of E1 to E4 rather than a standalone question. Its own novel contribution is redundancy, which is a real organisation question; the rest is largely known behaviourally.

## What is known and what is open

Capacity limits are well mapped behaviourally. Mechanisms that link those limits to representational format in multi-step computation are not.

| Finding | Status | Source |
| --- | --- | --- |
| Retrieval of the latest value declines roughly log-linearly with interference; prompt mitigations had limited success | ESTABLISHED (behavioural) | PI-LLM, Wang & Sun 2506.08184 (abstract) |
| Entangled multi-item codes; suppressing stimulus content improves performance | Reported | Xiong et al. 2604.09670 (abstract) |
| Binding-capacity law K50 = cN^α with α = 0.820 | Reported (preprint) | Ravulapalli & Chadha (preprint) |
| Positional retrieval becomes noisy in the middle of longer lists | ESTABLISHED | Gur-Arieh, Geva & Geiger, ICLR 2026 (full) |
| First-value recall far better than latest-value recall across 39 models | Reported (preprint) | Chattaraj & Raj (full) |
| Editing one of two agreeing copies rarely moves the output | ESTABLISHED (one preprint) | Kang et al., submitted COLM 2026 (full) |
| J-space holds tens of concepts | Reported (Claude models) | Gurnee et al. 2026 (partial read) |

**Open (UNRESOLVED):**

- Mechanisms linking capacity to format in computed-value tasks.
- Separating the effects of width, depth and distance.
- Whether redundant copies are used interchangeably.
- Whether competing candidate values are held simultaneously in standard models. There is no decisive test yet.

## Competing accounts

Three accounts of capacity failure predict different effects of width, distance, similarity and redundancy (PROPOSED).

| Account | Width | Distance | Similarity | Redundancy |
| --- | --- | --- | --- | --- |
| Width-limited (entangled codes) | Strong | Weak | Strong | Weak |
| Distance-limited (positional noise) | Weak | Strong, worst mid-context | Weak | Helps if copies are recent |
| Selection-limited (stale competitors) | Weak | Weak | Strong for same-name competitors | Helps if copies agree |

**Redundancy hypotheses (NEW RECOMMENDATION, to make the organisation question explicit):**

- **R-1 Interchangeable copies.** Patching any one copy has a partial effect; patching all copies has the full effect.
- **R-2 Latest copy only.** Only the most recent copy matters. This would be consistent with Kudo-style recency.
- **R-3 Agreement check.** Copies are compared, and disagreement changes behaviour (Kang et al.). This links to RQ3's consistency-gating hypothesis.

**Candidate coexistence (deferred):** an interchange on each of two plausible values could test whether both are held. This test is confounded with general uncertainty features and with selection at query time, so it is not yet decisive.

## Benchmarks and datasets

D-GEN covers all of E5's settings, which vary independently. PI-LLM and binding-capacity tasks serve as external anchors.

| Dataset | Type | Role in E5 | Limits |
| --- | --- | --- | --- |
| D-GEN load settings | Custom (shared generator) | Width 2/4/8/12; depth 1 to 4; distance via neutral filler lines; fan-out 1/2/4; copies 1/2/3; competitors 0/1/3; similar vs distinct names and values | Synthetic |
| PI-LLM (Wang & Sun) | Existing; anchor | Replicate the log-linear interference curve on our model | Key-value streams, not computation (abstract-level read) |
| Feng & Steinhardt / Gur-Arieh binding lists | Existing; anchor | Positional-retrieval degradation with list length | Given facts |
| Chattaraj & Raj first-vs-latest recall setup | Existing; anchor | First-value vs latest-value recall | Preprint |
| F-EXEC subset | Realistic traces | Natural variation in live variables and distance | Width and distance correlated in real code |

**Design rule (PROPOSED):**

- Filler lines hold width constant while distance varies.
- Padding holds total length constant while width varies.
- Operations are matched across widths.
- Value frequencies are balanced.

## Tools and methods

The behavioural map needs only generation and scoring. The representational part reuses E1's interchange tools per variable.

| Method | What it measures | What it can show | What it cannot show |
| --- | --- | --- | --- |
| Accuracy and error-type classification | Which competitor was output: stale, neighbour position, similar value, unrelated | Behavioural account (width / distance / selection) | Mechanism |
| Per-variable IIA at the query | Quality of each variable's value code under load | How representations degrade | Cause of degradation alone |
| Cross-talk test | Whether patching variable i changes variable j's output | Interference between codes |  |
| Participation ratio | Effective dimensionality of activations at the query as width grows | Compression under load | Use |
| Copy-wise patching (one, some, all copies) | Contribution of each written copy | Redundancy structure (R-1 to R-3) |  |
| K50 nonlinear fits | Capacity per depth and distance level | Capacity curves |  |

**Libraries:** vLLM for the behavioural map; PyTorch hooks and nnsight for the per-variable interchange (shared with E1).

## Design, step by step

E5 runs in four steps. The behavioural map comes first, because it also sets the value and load ranges E1 and E4 should use (PROPOSED).

1. **Behavioural capacity map (standalone, cheap).**
   - Grid over width × depth × distance, with competitors and similarity as further factors.
   - Measure accuracy, error types and K50 per depth and distance level.
   - Replicate the PI-LLM interference curve as an anchor.
2. **Settings inside E1.** Distance (0, 1, 3, 6 lines) and copies (1, 2, 3) are E1 independent variables. Test whether E1's route weights shift with them.
3. **Settings inside E4.** Width and number of dependency edges are E4 independent variables.
4. **Redundancy test.**
   - On items with 1 to 3 written copies, patch one copy, some copies or all copies.
   - Compare R-1 (interchangeable), R-2 (latest only) and R-3 (agreement check).

**Variables:**

| Kind | Variables |
| --- | --- |
| Independent | Width; depth; distance; fan-out; copies; competitors; competitor similarity (value ±1 vs far; names `c1`/`c2` vs distinct); number of dependency edges |
| Dependent | Accuracy; error type; per-variable IIA; cross-talk; participation ratio; K50; interference index (drop in variable i's IIA caused by adding variable j, by similarity) |

**Controls:**

- Filler lines that add no variables, for distance.
- Padding, for total length.
- Matched operations across widths.
- Balanced value frequencies.
- Random-direction patches for the redundancy test.

**Statistics:**

- Mixed-effects logistic regression on accuracy with all independent variables and key interactions; item and template random effects.
- K50 from nonlinear fits with bootstrap CIs.
- Multinomial models of error types.

**Falsification:**

- **Width-limited account rejected** if width has no effect beyond length once distance is held fixed by filler.
- **Distance-limited account rejected** if filler-only distance increases leave accuracy within the margin.
- **R-1 rejected** if patching one copy has no effect while patching all copies does.

**What results would mean:**

| Result | Meaning |
| --- | --- |
| Width dominates | Entangled codes are the limit; E2 should look for shared carriers |
| Distance dominates | Positional retrieval is the limit; links to E1's pointer route |
| Same-name competitors dominate | Selection is the limit; links to staleness work (Guo et al.) and RQ3 |
| Copies used interchangeably | Redundant, distributed organisation of state |

## What we must build, compute and cost

The behavioural map is the cheapest item in the registry: about 2 to 5 A100-40GB hours (₹170 to ₹420). The per-variable representational analysis costs more at large widths.

**Engineering (needs PI approval before any starts):**

1. D-GEN load settings: width, depth, filler-based distance, fan-out, copies, competitors, similarity.
2. Error-type classifier based on the executor (no AI judge).
3. K50 fitting and mixed-model analysis scripts.
4. Copy-wise patching (extends E1's library).

| Part | A100-40GB hours | ₹ |
| --- | --- | --- |
| Behavioural capacity map | 2 to 5 | 170 to 420 |
| Per-variable IIA at large widths and the redundancy test | UNRESOLVED; scales with width (many patches) |  |

**Feasibility:** high for the behavioural map; medium for per-variable IIA at large widths.

## Risks, novelty, links and PI decisions

E5's main risk is low novelty: capacity laws already exist behaviourally. Its value rests on redundancy and on serving as conditions inside E1 and E4.

| Risk | Mitigation |
| --- | --- |
| Behavioural capacity results already published | Focus the contribution on redundancy and on mechanism-linked settings |
| Width, depth and distance confounded | Filler and padding design rules |
| Per-variable IIA expensive at large widths | Subsample variables; cap width for the mechanistic part |
| Candidate-coexistence test confounded | Defer |
| Pre-emption (several 2026 capacity preprints) | Dated re-search before any freeze |

**Novelty:**

- Behavioural capacity laws exist (PI-LLM; binding-capacity law; Chattaraj & Raj).
- Mechanism-level separation of width, depth and distance in computed-value tasks was not found.
- The causal redundancy test on computed values was not found as such, but it is close to Kang et al.'s copy-agreement result.
- Novelty is medium to low; pre-emption risk is medium-high.

**Relationship to the other experiments:**

- **E1:** distance and copies settings.
- **E4:** width and dependency-count settings.
- **E2:** a width-limited finding points E2 to shared carriers.
- **E3:** competitor items overlap with E3's conflict items.
- **RQ3:** R-3 overlaps the consistency-gating hypothesis, so the boundary needs watching.

**Open conflict:** synthesis DR-15 defers a "capacity grid"; the RQ1 design keeps a cheap behavioural map. The PI decides.

**Decisions for the PI:**

- [ ] Accept E5 as supporting settings plus a cheap behavioural map (RQ1-D5)
- [ ] Include the explicit redundancy test (R-1 to R-3) as E5's own contribution
- [ ] Defer candidate coexistence
- [ ] DR-15 vs RQ1-D5
