import type { Experiment, TableRow } from "./types";

export const experimentOrder =
  "V0 → E1 → E2A (stop/go) → E2B → E3A → E3B → E4 → E5A → E5B → E6 (conditional).";

export const notationNotes = [
  "Δ = log-odds(target class) − log-odds(rival class), computed from summed full-sequence action log-probs over a fixed action shortlist.",
  "Effect(intervention) = Δ_after − Δ_before on the recipient.",
  "Selectivity = Effect(targeted) − Effect(matched control).",
  "Thresholds marked τ are placeholders; the PI freezes them after feasibility (10 Dec) and before any confirm run.",
];

export const experiments: Experiment[] = [
  {
    id: "V0",
    study: "V0",
    campaign: "Gate",
    rqs: [],
    title: "Instrument validation on known routes",
    question:
      "Can our readouts, interventions and scorer distinguish behaviours we built by construction?",
    hypothesis:
      "Engineering gate: recover known routes with the E1/E2A pipeline; no headline claim.",
    design: [
      "Small agents or circuits with known routing on one excerpt: K_DIAG (always follows written diagnosis), K_RECENT (latest observation regardless of entity), K_BOUND (observation only if it concerns the affected entity), K_REDUNDANT (two redundant routes to the same action).",
      "Implementations: (a) rule-based Python agents for scorer tests; (b) tiny transformers (2 to 4 layers) trained on excerpt traces with the route enforced, for readout/patch tests.",
      "Blind test: analyst gets traces without route labels and must recover the route using the same E1/E2A pipeline.",
    ],
    controls: [
      "Matched random intervention must not confirm K_DIAG as often as the targeted one.",
      "Scorer maps differently worded equivalent commands to the same class.",
      "Redundancy detected: single-route patch underestimates, two-route patch recovers.",
    ],
    ablations: [],
    estimand: "Route recovered for all four known agents under blind evaluation.",
    decisionRule: [
      "Pass if route recovered for all four; matched random does not falsely confirm K_DIAG as often as targeted; scorer equivalence holds; redundancy is detected.",
    ],
    claimIfSupported:
      "Instruments distinguish constructed behaviours. Guards against the earlier Pythia pilot where a random perturbation produced a convincing forced-choice flip.",
    status: "Proposed",
  },
  {
    id: "E1",
    study: "S1",
    campaign: "A",
    rqs: ["RQ1"],
    title: "Decode value, source and entity",
    question:
      "Before acting, does the model carry linearly decodable information about competing states and their bindings?",
    hypothesis:
      "Before acting, the model carries linearly decodable information about the competing states and their bindings.",
    design: [
      "Stop each replay before the next tool call. Capture residual stream at discovery positions: observed value token(s), entity ID token(s), end of tool-result block, last token before the action.",
      "Paired replays: value fixed, entity varied (REL vs IRR); entity fixed, source varied (DB vs queue payload vs agent's own diagnosis).",
      "Three readout targets, trained separately: value, source, entity binding.",
      "Readouts: L2 logistic regression per layer/position; minimal-pair (difference) probes as a second estimator.",
    ],
    controls: [
      "Visible-text baseline (bag of tokens in prefix).",
      "Token-position baseline.",
      "Control task with shuffled labels (selectivity).",
      "Random-init model features.",
      "Generalization: unfamiliar identifiers (ID_SWAP), reformatted tool output (FORMAT), held-out issue families.",
    ],
    ablations: [
      "Layer sweep; position sweep; site (residual vs attention-out vs MLP-out vs GDN state).",
      "Probe capacity (linear vs 1-hidden-layer MLP; report both, claim only linear).",
      "Thinking on vs off.",
    ],
    estimand:
      "Held-out AUROC / accuracy with issue-clustered bootstrap CIs; selectivity = probe accuracy − control-task accuracy.",
    decisionRule: [
      "Nominate sites for E2A where binding is accessible with selectivity above control.",
    ],
    claimIfSupported:
      "A specified layer/position makes the binding accessible.",
    doesNotEstablish: "Does not establish use. E1 nominates sites for E2A.",
    status: "Proposed",
  },
  {
    id: "E2A",
    study: "S2",
    campaign: "A",
    rqs: ["RQ2"],
    title: "Exchange the candidate state; does the effect follow the dependency?",
    question:
      "Does exchanging the candidate state shift the next action toward the check justified by the transferred evidence, selectively, and reverse with donor direction?",
    hypothesis:
      "Exchanging the candidate state shifts the next action toward the check justified by the transferred evidence, selectively, and reverses with donor direction.",
    design: [
      "Recipient: replay with IRR evidence (or REL). Donor: matched replay with REL (or IRR).",
      "Patch candidate state (sites from E1, frozen on dev) from donor into recipient.",
      "Cross-issue donors whose own justified downstream action differs from the recipient's. If the recipient moves to its own justified action, donor-answer copying is a poorer explanation.",
      "Required conditions: targeted IRR→REL; reverse REL→IRR; self patch; irrelevant-entity patch; norm-matched random; same patch at non-candidate site; free generation after patch.",
    ],
    controls: [
      "Self patch ≈ 0.",
      "Irrelevant-entity patch ≈ 0.",
      "Norm-matched random direction at same site ≈ 0.",
      "Same patch at non-candidate layer/position: smaller effect.",
      "Donor reversal flips sign.",
    ],
    ablations: [
      "Patch scale (0, 0.25, 0.5, 1, 1.5 interpolation).",
      "Site type; single-position vs multi-position.",
      "Resample-ablation vs mean-ablation of the site.",
      "Patch the entity token only vs the value token only.",
      "Thinking on/off.",
    ],
    estimand:
      "Mean Selectivity = Effect(targeted) − Effect(best control), clustered by issue, with 95% CI on confirm issues.",
    decisionRule: [
      "GO if Selectivity CI excludes 0 and ≥ τ_E2A, donor reversal flips sign in ≥ τ_rev of issues, and free-generation shift agrees in direction.",
      "NARROW if effect exists on excerpts only, or only in forced-choice scoring.",
      "STOP mechanism claim if random or unrelated-entity patches produce comparable effects.",
    ],
    claimIfSupported:
      "First scientific stop/go: dependency-specific causal effect of the candidate state on the next action.",
    status: "Proposed",
    stopGo: true,
  },
  {
    id: "E2B",
    study: "S2",
    campaign: "A",
    rqs: ["RQ2"],
    title: "When does evidence become causally relevant?",
    question:
      "Does the contrast in E2A appear only after the diagnostic evidence is visible, not merely after any recent log entry?",
    hypothesis:
      "The contrast in E2A appears only after the diagnostic evidence is visible, not merely after any recent log entry.",
    design: [
      "Replay the same episode to successive cut points: after original diagnosis; after affected DB read; after queue inspection.",
      "At each cut, record justified classes, then run the E2A contrast.",
      "Insert an irrelevant observation at the same position as a control.",
    ],
    controls: [
      "Irrelevant observation inserted at the same position.",
    ],
    ablations: [
      "Distance (tokens) between evidence and decision.",
      "Intervening distractor tool output.",
      "Position of evidence in context.",
    ],
    estimand: "Selectivity by cut point; difference before vs after evidence.",
    decisionRule: [
      "Support if selectivity rises after diagnostic evidence and not after irrelevant control at the same position.",
    ],
    claimIfSupported:
      "We localize when particular evidence becomes causally relevant to the downstream choice.",
    doesNotEstablish:
      'Not: "the agent updated its model of the repository".',
    status: "Proposed",
  },
  {
    id: "E3A",
    study: "S3",
    campaign: "B",
    rqs: ["RQ3"],
    title: "Forecast the next use of a spontaneous wrong diagnosis",
    question:
      "Can a causally validated measurement predict which spontaneous wrong diagnoses will govern the next action?",
    hypothesis:
      "Two agents can state the same wrong diagnosis while differing internally in how strongly it will govern the next action; a causally validated measurement predicts this.",
    design: [
      "Event: first self-generated diagnosis objectively contradicted by subsequent visible evidence (oracle, not LLM). Forecast target: PERSIST, SWITCH_JUSTIFIED, or OTHER.",
      "Predictor: readout from Campaign A, frozen, applied to the prefix ending before the next action. No refitting on natural events except pre-declared calibration on dev.",
      "Baselines at same cutoff: visible-trace model; action-probability baseline; generic hidden-state error probe; task features; resampled continuations on a cost-matched subset.",
    ],
    controls: [
      "Same-cutoff baselines including generic hidden-state probe.",
      "Full denominator waterfall reported.",
    ],
    ablations: [],
    estimand:
      "Paired held-out log-loss gain (baseline − ours) on next-action class, clustered by issue.",
    decisionRule: [
      "Headline requires gain ≥ τ_E3A with CI excluding 0 vs the strongest baseline.",
      "If the generic probe matches, narrow Paper 1 to the controlled causal finding.",
    ],
    claimIfSupported:
      "Paper 1 main: a causally validated measurement forecasts next use of a spontaneous wrong diagnosis beyond same-cutoff baselines.",
    status: "Proposed",
  },
  {
    id: "E3B",
    study: "S3",
    campaign: "B",
    rqs: ["RQ3"],
    title: "Does it survive the full task?",
    question:
      "Does the explanation hold in full episodes and across model families?",
    hypothesis:
      "The explanation holds in full episodes across families.",
    design: [
      "Compare on matched families: inserted diagnosis, similar model-generated diagnosis, unrestricted full episode.",
      "Track next-action quality and eventual resolution separately.",
      "Replicate decisive E2A and E3A contrasts in an independently pretrained family (Olmo 3 7B Think, or fallback; decision [OPEN]).",
      "Frontier API behavioural comparison: same prefixes and tools; relevance crossover and resolution. Mechanism claims only from open models.",
    ],
    controls: [
      "Matched family comparisons.",
      "Boundary: if it works on excerpts and vanishes in full histories, report the boundary.",
    ],
    ablations: [],
    estimand:
      "E3A gain in full episodes and in independent family; relevance crossover in frontier model.",
    decisionRule: [
      "Support if contrasts replicate in full episodes and/or independent family as planned.",
    ],
    claimIfSupported:
      "The explanation holds in full episodes across families.",
    status: "Proposed",
  },
  {
    id: "E4",
    study: "S4",
    campaign: "C",
    rqs: ["RQ4", "RQ2"],
    title: "Randomize whether training cues bind evidence to the affected entity",
    question:
      "Does informative binding during training teach selective updating across bindings?",
    hypothesis:
      "Informative binding during training teaches selective updating across bindings.",
    design: [
      "Arms paired by seed: BIND (auxiliary cue correctly identifies which entity a diagnostic observation concerns) vs SHUF (same cue, shuffled within matched cases).",
      "Matched across arms: initializations, labels, cue frequencies, corruption rate, valid/stale diagnosis mix, token count, compute.",
      "Code in the trace is independently sufficient for the target. Shortcut audit: no cue token directly predicts an action class.",
      "Held-out test: swap which entity is affected while keeping visible values and vocabulary balanced; unfamiliar identifiers and operators.",
    ],
    controls: [
      "SHUF arm as matched control.",
      "Shortcut audit before training.",
    ],
    ablations: [
      "Cue strength (always / 75% / 50%).",
      "Data scale (3 sizes).",
      "SFT vs LoRA.",
      "Seed count sensitivity.",
    ],
    estimand:
      "Across paired seeds, BIND − SHUF in selective-updating score (REL-vs-IRR action shift), seed-level paired CI.",
    decisionRule: [
      "Support if seed-level BIND − SHUF excludes zero at meaningful effect within budget.",
    ],
    claimIfSupported:
      "Training-arm difference in selective updating attributable to cue binding.",
    status: "Proposed",
  },
  {
    id: "E5A",
    study: "S5",
    campaign: "C",
    rqs: ["RQ1", "RQ2"],
    title: "Accessibility vs causal use",
    question:
      "Did training change accessibility of the state, its causal use, both, or neither?",
    hypothesis:
      "Training arms can be dissociated into accessibility vs selection/use via identical held-out prefixes.",
    design: [
      "Identical held-out prefixes in both arms.",
      "Fit E1-style readouts for value, source, binding in each arm.",
      "Run E2A-style source swaps in each arm.",
      "Interpretation: equal readouts + larger BIND causal effect → selection/use; larger BIND readouts + equal causal → accessibility; both larger → cannot separate; equal/equal → no mechanistic difference.",
    ],
    controls: [
      "Identical prefixes across arms.",
      "A weak probe never establishes that a model lacks the state.",
    ],
    ablations: [],
    estimand:
      "Arm difference in readout accuracy and in causal swap effect.",
    decisionRule: [
      "Report the interpretation cell that matches the readout vs causal-swap pattern.",
    ],
    claimIfSupported:
      "Dissociates accessibility from causal use under this measurement.",
    status: "Proposed",
  },
  {
    id: "E5B",
    study: "S5",
    campaign: "C",
    rqs: ["RQ2"],
    title: "Composition of observed state with consumer behaviour",
    question:
      "Can we discriminate selecting an already represented source from deriving a fresh downstream state from consumer code?",
    hypothesis:
      "Paper 2 most ambitious: models can compose observed state with consumer read behaviour, beyond lexical matching.",
    design: [
      "Two unfamiliar but executable worker implementations: SNAPSHOT (exports queued value) and FRESH (re-fetches DB row by ID).",
      "Same observation (DB final, queue draft). Ask which value the worker will export, and which observation would distinguish remaining explanations.",
      "Fully cross observed values × read behaviour; balance answers; renamed components; unseen operator/binding combinations.",
      "Timed interventions before vs after the worker code is visible. Donors requiring a different action.",
      "Signature of fresh derivation: patching the read-behaviour representation flips the predicted export even when value representations are untouched.",
    ],
    controls: [
      "Defeater: effect fully explained by lexical matching (snapshot ↔ draft). Control with renamed components where lexical cues are neutral.",
    ],
    ablations: [
      "Timed interventions before vs after worker code is visible.",
    ],
    estimand:
      "Signed intervention effects by arm on identical held-out cases; arm × intervention interaction.",
    decisionRule: [
      "Support if arm × intervention interaction shows composition beyond lexical matching.",
    ],
    claimIfSupported:
      "Training changes how a model combines an observed value with the code that consumes it.",
    status: "Proposed",
  },
  {
    id: "E6",
    study: "S6",
    campaign: "Repair",
    rqs: ["RQ4"],
    title: "Conditional repair",
    question:
      "Does one frozen, oracle-free mechanism-guided lever improve decisions at defensible cost?",
    hypothesis:
      "A mechanism-guided intervention improves decisions on unseen issues at defensible cost, beating simpler policies and preserving correct decisions.",
    design: [
      "Runs only if Paper 1 finds a measurable point where a stale diagnosis governs actions despite relevant contradictory evidence.",
      "Freeze one oracle-free lever before running: readout-triggered recheck, or readout-triggered activation steering along the validated direction.",
      "Comparisons at matched cost: generic perturbation, matched retry, reread of history, same-information verifier.",
    ],
    controls: [
      "Matched-cost comparisons.",
      "In IRR, a good lever may fetch missing evidence; forcing a new diagnosis every time counts as harm.",
    ],
    ablations: [],
    estimand:
      "Net improvement (repairs − harms) vs best matched comparison; harm rate; cost; full-issue resolution with executable checks.",
    decisionRule: [
      "Earns a practical claim only if net improvement beats the best matched comparison and harm stays within pre-declared tolerance.",
    ],
    claimIfSupported:
      "A mechanism-guided intervention improves decisions on unseen issues at defensible cost.",
    status: "Proposed",
  },
];

export const experimentsByCampaign: {
  id: "Gate" | "A" | "B" | "C" | "Repair";
  title: string;
  blurb: string;
  ids: string[];
}[] = [
  {
    id: "Gate",
    title: "Gate · Instrument validation",
    blurb: "Engineering gate before scientific claims.",
    ids: ["V0"],
  },
  {
    id: "A",
    title: "Campaign A · Controlled replay",
    blurb:
      "Shared collection of verified dev issues, replay prefixes and donors. E2A is the first scientific stop/go.",
    ids: ["E1", "E2A", "E2B"],
  },
  {
    id: "B",
    title: "Campaign B · Natural trajectories",
    blurb: "Collected once after E2A passes. Paper 1 main path.",
    ids: ["E3A", "E3B"],
  },
  {
    id: "C",
    title: "Campaign C · Controlled learning",
    blurb: "Paper 2: paired training arms and mechanism tests.",
    ids: ["E4", "E5A", "E5B"],
  },
  {
    id: "Repair",
    title: "Conditional repair",
    blurb: "Only if Paper 1 identifies a measurable lever.",
    ids: ["E6"],
  },
];

export const e2aConditions: TableRow = {
  headers: ["Condition", "Expected if hypothesis holds"],
  rows: [
    ["Targeted patch IRR→REL", "Δ moves toward REL-justified class"],
    ["Reverse REL→IRR", "Δ moves the opposite way (sign flip)"],
    ["Self patch", "≈ 0"],
    ["Irrelevant-entity patch", "≈ 0"],
    ["Norm-matched random direction at same site", "≈ 0"],
    ["Same patch at non-candidate layer/position", "smaller"],
    [
      "Free generation after patch",
      "generated action class shifts in the same direction",
    ],
  ],
};
