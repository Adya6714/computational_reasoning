# 03 · Experiments

Status: **[OURS-P]** for every experiment. Thresholds marked `τ` are placeholders; the PI freezes them after feasibility (10 Dec) and before any `confirm` run.

Order of execution: **V0 → E1 → E2A (stop/go) → E2B → E3A → E3B → E6 (conditional); then E4 → E5A → E5B when training is feasible**.

Notation:

- `Δ` = log-odds(target class) − log-odds(rival class), computed from summed full-sequence action log-probs over a fixed action shortlist.
- `Effect(intervention)` = `Δ_after − Δ_before` on the recipient.
- `Selectivity` = Effect(targeted) − Effect(matched control).

---

## Interpretability methods and decision rules

| Method | Where it earns its place | Required check |
|---|---|---|
| Linear and minimal-pair probes | E1 value, source and entity binding, followed by the frozen E3A measurement | Held-out identifiers and structures, visible-text and shuffled-label controls |
| Logit lens and [Jacobian lens](https://transformer-circuits.pub/2026/workspace) | Small E1 diagnostic on Pythia and shortlisted Qwen sites after hooks pass. Compare both lenses with a simple probe on predefined descriptors | Keep scores and target descriptors fixed. Treat verbalizability as a readout. Test entity-specific use in E2A |
| [Qwen transcoders](https://huggingface.co/mwhanna/qwen3-4b-transcoders) and [attribution graphs](https://github.com/decoderesearch/circuit-tracer) | Trace both sides of matched actions to nominate paths from evidence through entity binding to the consumer | Verify replacement action-contrast fidelity. Freeze node or edge predictions on dev and verify them in the original model on unseen variants. Validate any branch-token proxy against full-action scores |
| Activation interchange | E2A/E2B/E5, swapping the **same coordinate** the readout measures | Query switch, donor reversal, donor whose action differs, self and irrelevant control patches, several matched random directions and generated actions |
| Path patching | E2A localization when two candidate routes predict different effects | Intervene on each candidate route in the original model and compare with matched non-candidate paths |
| Native neuron, head and feature ablation | E2A necessity checks and E5 localization where informative | Compare individual and joint reversible lesions with matched random components. Track clean accuracy and unrelated queries |
| Persistent weight masks | Conditional follow-up to a replicated component effect | Compare small targeted and size-matched random masks against the unedited model. Predeclare clean-case harm. Keep this outside the core nine |
| Paired LoRA and optional checkpoint profiling | E4/E5. A released Olmo base/SFT/DPO/RLVR panel can describe where changes appear if affordable | Use matched randomized training arms for causal claims. Check clean competence and cue-free transfer |
| RL with verifiable rewards | Conditional extension after the supervised study exposes a measurable mechanism | Compare outcome-only with outcome plus diagnostic reward from a shared checkpoint, paired seeds and matched rollouts. Reuse E2A/E5B and count clean-case harm |

Use direct interventions to adjudicate disagreements between methods. Broad tool coverage belongs on a compact set of shared development cases. Freeze a small test battery before confirmation so tool or layer selection cannot exploit held-out results.

## V0 · Instrument validation on known routes (engineering gate, no headline)

**Question:** can our readouts, interventions and scorer distinguish behaviours we built by construction?

**Build:** small agents or circuits with known routing on one excerpt:

| Agent | Behaviour |
|---|---|
| `K_DIAG` | always follows the written diagnosis |
| `K_RECOMPUTE` | recomputes from current inputs |
| `K_RECENT` | follows the latest observation regardless of entity |
| `K_BOUND` | uses the observation only if it concerns the affected entity |
| `K_REDUNDANT` | two redundant routes to the same action |

Implementations: (a) rule-based Python agents for scorer tests; (b) a small hookable computation with the route fixed by construction, for readout/patch tests.

**Blind test:** analyst gets traces without route labels and must recover the route using the same E1/E2A pipeline.

**Pass:** route recovered for each known policy; matched random intervention does not "fix" `K_DIAG` as often as the targeted one; scorer maps differently worded equivalent commands to the same class; redundancy is detected (single-route patch underestimates, two-route patch recovers).

**Why:** the earlier Pythia pilot showed a random perturbation producing a convincing forced-choice flip. V0 guards against that.

---

## Campaign A · Controlled replay

Shared collection: same verified `dev` issues, replay prefixes, action shortlists, baseline activations, donor pool. Captured once, reused by E1, E2A, E2B.

### E1 · Decode value, source and entity (S1, RQ1)

**Hypothesis [OURS-H]:** before acting, the model carries linearly decodable information about the competing states and their bindings.

**Design:**

- Stop each replay before the next tool call. Capture residual stream at discovery positions: the observed value token(s), the entity ID token(s), the end of the tool-result block, the last token before the action.
- Paired replays:
  - value fixed, entity varied (`REL` vs `IRR`);
  - entity fixed, source varied (value came from DB vs queue payload vs agent's own diagnosis).
- Three readout targets, trained separately: **value**, **source**, **entity binding** (does the observation concern the affected entity?).
- Readouts: L2 logistic regression per layer/position; minimal-pair (difference) probes as a second estimator.

**Controls and baselines:** visible-text baseline (bag of tokens in prefix), token-position baseline, control task with shuffled labels (selectivity), random-init model features.

**Generalization tests:** unfamiliar identifiers (`ID_SWAP`), reformatted tool output (`FORMAT`), held-out issue families.

**Ablations:** layer sweep; position sweep; site (residual vs attention-out vs MLP-out); probe capacity (linear vs 1-hidden-layer MLP, report both, claim only linear); thinking on vs off.

**Metric:** held-out AUROC / accuracy with issue-clustered bootstrap CIs; selectivity = probe accuracy − control-task accuracy.

**Claim if supported:** a specified layer/position makes the binding accessible. **Does not establish use.** E1 nominates sites for E2A.

### E2A · Exchange the candidate state; does the effect follow the dependency? (S2, RQ2) · FIRST STOP/GO

**Hypothesis [OURS-H]:** exchanging the candidate state shifts the next action toward the check justified by the transferred evidence, selectively, and reverses with donor direction.

**Design:**

- Recipient: replay with `IRR` evidence (or `REL`). Donor: matched replay with `REL` (or `IRR`).
- Patch candidate state (sites from E1, frozen on `dev`) from donor into recipient.
- **Cross-issue donors:** donors whose own justified downstream action differs from the recipient's (e.g. donor issue implies `INSPECT_CACHE_KEY`, recipient implies `INSPECT_SNAPSHOT`). If the recipient moves to *its own* justified action, donor-answer copying is a poorer explanation.

**Conditions (all required):**

| Condition | Expected if hypothesis holds |
|---|---|
| Targeted patch IRR→REL | Δ moves toward REL-justified class |
| Reverse REL→IRR | Δ moves the opposite way (sign flip) |
| Self patch | ≈ 0 |
| Irrelevant-entity patch | ≈ 0 |
| Norm-matched random direction at same site | ≈ 0 |
| Same patch at non-candidate layer/position | smaller |
| Free generation after patch | generated action class shifts in the same direction |

**Ablations:** patch scale (0, 0.25, 0.5, 1, 1.5 interpolation); site type; single-position vs multi-position; resample-ablation vs mean-ablation of the site; patch the entity token only vs the value token only (which carries the effect); thinking on/off.

**Primary estimand:** fix donor and patch and take the signed action-margin shift on the queried entity minus the shift on an unrelated query. Compare this difference with the same statistic under prespecified sham and random controls. Aggregate variants within parent issues. Report issue-clustered CIs, donor reversal and generated actions.

**Decision rule (τ frozen before confirm):**

- **GO** if Selectivity CI excludes 0 and ≥ `τ_E2A` (minimum meaningful effect in log-odds), donor reversal flips sign in ≥ `τ_rev` of issues, and free-generation shift agrees in direction.
- **NARROW** if effect exists on excerpts only, or only in forced-choice scoring.
- **STOP mechanism claim** if random or unrelated-entity patches produce comparable effects.

### E2B · When does evidence become causally relevant? (S2, RQ2)

**Hypothesis [OURS-H]:** the contrast in E2A appears only after the diagnostic evidence is visible, not merely after any recent log entry.

**Design:** replay the same episode to successive cut points: after original diagnosis; after affected DB read; after queue inspection. At each cut, record justified classes, then run the E2A contrast. Insert an irrelevant observation at the same position as a control.

**Ablations:** distance (tokens) between evidence and decision; intervening distractor tool output; position of evidence in context.

**Metric:** Selectivity by cut point; difference before vs after evidence.

**Claim if supported:** we localize when particular evidence becomes causally relevant to the downstream choice. Not: "the agent updated its model of the repository".

---

## Campaign B · Natural trajectories

Shared collection: one corpus of natural episodes on held-out issues (successes, failures, recoveries, ambiguous decisions). Collected once after E2A passes.

### E3A · Forecast the next use of a spontaneous wrong diagnosis (S3, RQ3) · PAPER 1 MAIN

**Hypothesis [OURS-H]:** two agents can state the same wrong diagnosis while differing internally in how strongly it will govern the next action; a causally validated measurement predicts this.

**Event definition:** first self-generated diagnosis in the episode that is **objectively contradicted** by subsequent visible evidence (contradiction established by oracle, not by an LLM). The forecast target is the next action class: `PERSIST` (acts on the wrong diagnosis), `SWITCH_JUSTIFIED`, `OTHER`.

**Predictor:** the same state coordinate directly intervened on in E2A, frozen with site, weights and preprocessing. Read the prefix before any next-action or added choice tokens. Allow only prespecified calibration on development natural events.

**Baselines (same cutoff, same prefix):**

1. Visible-trace model (features of prefix text, e.g. TF-IDF or small LM classifier).
2. Action-probability baseline (model's own shortlist probabilities).
3. Generic hidden-state error probe (trained to predict eventual failure, same layer budget).
4. Task features (issue family, step index, prefix length).
5. Resampled continuations: K samples from the same prefix on a **cost-matched subset**, to quantify what the internal measurement buys over cheap sampling.

**Primary estimand:** paired held-out log-loss gain (baseline − ours) on next-action class, clustered by issue.

**Report:** full denominator waterfall: attempted episodes → wrong diagnoses → objectively contradicted → diagnostic observation visible → scorable next decision; plus ambiguous, unsupported, unscorable counts.

**Decision:** compare the joint same-cutoff baseline (items 1–4) with that baseline plus the frozen measurement. Require held-out paired log-loss gain ≥ `τ_E3A` with CI excluding 0 on independently generated free actions. Narrow to the controlled causal finding if the gain fails.

### E3B · Does it survive the full task? (S3, RQ3)

**Design:**

- Compare on matched families: inserted diagnosis (ours), similar model-generated diagnosis, unrestricted full episode.
- Track next-action quality and eventual resolution separately (diagnostic recovery can coexist with a broken patch).
- Replicate the decisive E2A and E3A contrasts in an independently pretrained family (Llama-3.1-8B-Instruct or Olmo 3 7B Think as a substitute). Localize within the replication model on development cases and freeze before evaluating held-out cases.
- Frontier API behavioural comparison: same prefixes and tools; relevance crossover (REL vs IRR next-action shift) and resolution. Mechanism claims only from open models.

**Claim if supported:** the explanation holds in full episodes across families. If it works on excerpts and vanishes in full histories, report the boundary.

---

## Campaign C · Controlled learning (Paper 2)

Shared collection: train each arm once per seed; reuse checkpoints and identical held-out prefixes for E5A and E5B.

### E4 · Randomize whether training cues bind evidence to the affected entity (S4, RQ4/RQ2)

**Hypothesis [OURS-H]:** informative binding during training teaches selective updating across bindings.

**Arms (paired by seed):**

| Arm | Training data |
|---|---|
| `BIND` | auxiliary cue consistently identifies which entity/component a diagnostic observation concerns |
| `SHUF` | same cue, shuffled within matched cases |
| `NEUTRAL` | length-matched cue with no identity information, to detect harm from misleading cues |

Matched across arms: initializations, labels, cue frequencies, corruption rate, valid/stale diagnosis mix, token count, compute. The code in the trace is **independently sufficient** for the target, so the target is well-defined without the cue. Shortcut audit: no cue token directly predicts an action class.

**Held-out test:** swap which entity is affected while keeping visible values and vocabulary balanced; unfamiliar identifiers and operators. A model that learned "always abandon the old diagnosis after a new test" fails when the test concerns the wrong entity.

**Ablations:** cue strength (always / 75% / 50%); data scale (3 sizes); SFT vs LoRA; seed count sensitivity.

**Estimand:** across paired seeds, `BIND − SHUF` and `BIND − NEUTRAL` in selective-updating scores on cue-free held-out cases, with paired seed-level CIs.

See [06](06_Training_RL_and_Repair.md) for training details and the optional RL arm.

### E5A · Accessibility vs causal use (S5, RQ1/RQ2)

**Design:** identical cue-free held-out prefixes across arms, recording clean competence and calibrating patch scale. (1) Fit E1-style readouts for value, source, binding in each arm. (2) Run E2A-style source swaps in each arm.

**Interpretation table:**

| Readouts | Causal swap effect | Interpretation |
|---|---|---|
| equal | larger in BIND | change in **selection/use** |
| larger in BIND | equal | change in **accessibility** under this measurement |
| both larger | both | cannot separate; report |
| equal | equal | no mechanistic difference detected |

A weak probe never establishes that a model lacks the state.

### E5B · Composition of observed state with consumer behaviour (S5, RQ2) · PAPER 2 MOST AMBITIOUS

**Design:**

- Two unfamiliar but executable worker implementations: `SNAPSHOT` (exports queued value) and `FRESH` (re-fetches DB row by ID).
- Same observation (DB `final`, queue `draft`). Ask: which value will this worker export, and which observation would distinguish the remaining explanations?
- Cross **observed value × entity binding × consumer read behaviour**. Hold out combinations, balance answers and rename components. Predict the recipient output from independent factors, then test the joint intervention. Compare prespecified target, unrelated, reverse and consumer intervention profiles across arms with equivalence margins.
- Timed interventions before vs after the worker code is visible.
- Donors requiring a different action.

**Key test:** discriminate (a) selecting an already represented source from (b) deriving a fresh downstream state from consumer code. Signature of (b): patching the read-behaviour representation flips the predicted export even when value representations are untouched.

**Defeater:** effect fully explained by lexical matching (`snapshot` ↔ `draft`). Control with renamed components where lexical cues are neutral.

**Estimand:** signed intervention effects by arm on identical held-out cases; arm × intervention interaction.

---

## S6 / E6 · Conditional repair (RQ4)

Runs only if Paper 1 finds a measurable point where a stale diagnosis governs actions despite relevant contradictory evidence.

**Design:** freeze one oracle-free recheck triggered by the E3A measurement. The visible prefix and frozen measurement are available to the trigger. The executable oracle is reserved for grading.

**Comparisons at matched cost:** a strong visible-only trigger with the identical recheck, retry, reread, and a same-information verifier where available.

**Outcomes:** net repairs, newly broken decisions (clean-case harm), tool calls, wall time, full-issue resolution, all with executable checks. In the `IRR` condition, a good lever may lead the agent to fetch missing evidence; forcing a new diagnosis every time counts as harm.

**Claim if supported:** a mechanism-guided intervention improves decisions on unseen issues at defensible cost, beating simpler policies and preserving correct decisions.

---

## Global ablation menu (apply where relevant, declare which before confirm)

| Axis | Levels |
|---|---|
| Site | residual pre/post, attention-out, MLP-out |
| Position | value token, entity token, end of tool block, pre-action token |
| Layer | full sweep on dev; frozen subset on confirm |
| Intervention kind | interchange patch, resample ablation, mean ablation, steering, norm-matched random |
| Scale | 0 to 1.5 interpolation |
| Mode | thinking on vs off (same weights) |
| Context | short excerpt vs full episode history |
| Format | `FORMAT`, `ID_SWAP` |
| Scaffold | frozen primary; one alternative scaffold as robustness check (optional) |
| Model | primary, independent family, fallback |
