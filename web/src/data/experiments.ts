import type { Experiment, TableData } from "./types";

export const experimentOrder =
  "E0 → E1 → E2 (G1 stop/go) → E2B → E3 → E4 → E5 · parallel: P1 CPU · lanes A–D · repr I1–I3 · toy T.";

export const notationNotes = [
  "StaleState-Py: every rival hypothesis predicts a distinct integer under the interpreter; labels never come from an LLM.",
  "Donor triad separates value, instruction and binding transfer by pattern across three donors.",
  "G0 = competence gate (E0). G1 = interchange gate on sealed test families (E2).",
  "P1 is a CPU confirmatory campaign on checkpoint-history predictors; it does not replace G0/G1.",
];

export const experiments: Experiment[] = [
  {
    id: "E0",
    study: "Competence",
    campaign: "Gate",
    rqs: ["RQ3"],
    title: "Clean competence and stale-error band",
    question:
      "On StaleState-Py, does the model show both justified updates and identifiable stale-note errors in a calibratable band?",
    hypothesis:
      "Difficulty can be set on dev so clean accuracy and PERSIST / justified-update rates support later probes and patches.",
    design: [
      "Score clean accuracy, PERSIST, and justified-update rates on balanced E0 items.",
      "Calibrate distractors and note mix so errors occur without collapsing into format failure.",
      "Freeze difficulty before site selection or sealed test spend.",
    ],
    controls: ["Format-failure rate reported separately from rival categories."],
    ablations: ["Split every rate by value form (written vs computed)."],
    estimand: "Clean accuracy and error-band rates with family-clustered intervals.",
    decisionRule: ["G0 pass required before E1/E2 spend."],
    claimIfSupported: "The model is competent enough for mechanistic measurement on this generator.",
    status: "Built",
    statusNote: "Built; GPU not run",
  },
  {
    id: "E1",
    study: "S1",
    campaign: "Paper1",
    rqs: ["RQ1"],
    title: "Decode current state on PERSIST trials",
    question:
      "Before acting, is the current (and rival) state linearly decodable at candidate sites?",
    hypothesis:
      "On PERSIST trials, probes recover current state including the stale-plus-update rival, with selectivity over control tasks.",
    design: [
      "Capture residual stream at pos_read and related discovery positions.",
      "Train linear probes for current value and rival states; report MLP probes but claim only linear.",
      "Nominate sites for E2 where binding/state is accessible with selectivity.",
    ],
    controls: [
      "Shuffled-label control task.",
      "Visible-text baseline.",
      "Random-init features.",
    ],
    ablations: ["Layer/position/site sweep; thinking on vs off if applicable."],
    estimand: "Held-out AUROC / accuracy with family-clustered CIs; selectivity vs control.",
    decisionRule: ["Nominate frozen sites for E2; no causal claim from probes alone."],
    claimIfSupported: "A specified layer/position makes current state accessible.",
    doesNotEstablish: "Does not establish use. E1 nominates sites for E2.",
    status: "Built",
    statusNote: "Built; not run",
  },
  {
    id: "E2",
    study: "S2",
    campaign: "Paper1",
    rqs: ["RQ2"],
    title: "Interchange: what does the patch carry?",
    question:
      "When a natural activation is patched from donor into recipient, which rival explanation wins: value, instruction, binding, or none?",
    hypothesis:
      "On held-out operators and families, one pre-registered triad pattern wins with absolute advantage over the strongest control.",
    design: [
      "Donor triad with same-value different-update pair required for every scored item.",
      "Patch candidate sites frozen on dev; score by execution-predicted rival integers.",
      "Required controls: self, irrelevant, norm-matched random, non-candidate site, free generation after patch.",
    ],
    controls: [
      "Absolute advantage over strongest control with family-level intervals (not '5× random').",
      "Effect must disappear when downstream computation does not depend on the state.",
    ],
    ablations: ["CMAP cross-model activation patch base ↔ trained (built; not run)."],
    estimand: "Which triad pattern wins on sealed test families (gate G1).",
    decisionRule: [
      "G1 is the first scientific stop/go for Paper 1 mechanistic claims.",
    ],
    claimIfSupported:
      "The site carries a separable transfer type predicted before the run.",
    doesNotEstablish:
      "Does not show the model uses this route to recover from its own mistakes (needs E3).",
    status: "Built",
    statusNote: "Built; not run · G1 stop/go",
    stopGo: true,
  },
  {
    id: "E3",
    study: "S3",
    campaign: "Paper1",
    rqs: ["RQ3"],
    title: "Natural-error forecast from the frozen site",
    question:
      "Does disagreement between the decoded value and the value about to be emitted predict persist vs justified switch beyond visible baselines?",
    hypothesis:
      "The frozen E2 site forecasts the model's own persist-or-recover outcomes beyond trace, probability, and generic hidden-state probes.",
    design: [
      "Freeze site and scoring from E2 before natural-error evaluation.",
      "Compare against visible-trace baselines, answer-token probabilities, generic hidden-state probe, candidate-logit decoder.",
    ],
    controls: ["Same-cutoff baselines; mode-matched subset."],
    ablations: [],
    estimand: "Held-out log-loss / AUROC gain on persist vs recover.",
    decisionRule: ["E3 validates the instrument; it is not the Paper 1 headline alone."],
    claimIfSupported: "The causal site also forecasts natural persist/recover outcomes.",
    status: "Not built",
    statusNote: "Stub modules only",
  },
  {
    id: "E4",
    study: "S4",
    campaign: "Paper2",
    rqs: ["RQ4"],
    title: "Cue-LoRA recovery grid",
    question:
      "Does informative-cue training improve cue-free recovery from a competing wrong intermediate?",
    hypothesis:
      "BIND (informative cue) improves recovery relative to SHUF and other arms while preserving clean competence.",
    design: [
      "33-run cue-LoRA grid: FULL / QK / OV / MLP × data arms.",
      "Every arm gets its own format and clean-competence gate (Pythia lesson).",
      "Paired seeds; held-out operators never trained on.",
    ],
    controls: ["SHUF and matched ablations; clean competence retained."],
    ablations: ["Module-restricted LoRA arms."],
    estimand: "Cue-free recovery gain with seed-level reproducibility.",
    decisionRule: ["E5 mechanism claims only after E4 shows a reproducible recovery gain."],
    claimIfSupported: "Training changes selective recovery behaviour.",
    status: "Built",
    statusNote: "Built; not run · needs PI spend",
  },
  {
    id: "E5",
    study: "S5",
    campaign: "Paper2",
    rqs: ["RQ1", "RQ4"],
    title: "Attribute the recovery gain",
    question:
      "Which component carries the training-induced recovery gain: routing, payload, OV gain, or MLP consumer?",
    hypothesis:
      "Removal and rescue inside the trained model, plus arm-level contrasts, agree on a component.",
    design: [
      "Removal/rescue and Shapley-style attribution of E4 gain by component.",
      "Claim a component only when at least two of three independent methods agree.",
    ],
    controls: ["Toy planted-fix track must recover known ground truth first."],
    ablations: [],
    estimand: "Fraction of gain removed/restored by component X.",
    decisionRule: ["Headline of Paper 2 only if methods agree."],
    claimIfSupported:
      "The recovery gain decomposes into a specific part of the read path.",
    status: "Built",
    statusNote: "Built; not run",
  },
  {
    id: "P1",
    study: "Replication",
    campaign: "P1",
    rqs: ["RQ3"],
    title: "Independent checkpoint-history replication",
    question:
      "Among genuinely correct DPO DEAD outputs, does previous SFT assignment-following improve prediction of final assigned-value regression beyond DPO confidence and structural features?",
    hypothesis:
      "Positive Brier(M3) − Brier(M4) with 95% family-clustered CI excluding zero.",
    design: [
      "Panel A: family-disjoint production (1000 pairs) with distractors ∈ {0,1}.",
      "Frozen predictors M0–M4 fitted only on the original eligible cohort; no refit on production.",
      "Prediction lock before finals; ≥10,000 family-clustered bootstrap replicates, seed 141228.",
    ],
    controls: [
      "Report all frozen predictors even if M1 alone wins.",
      "LIVE preservation; integrity checksums; family-disjointness audits.",
    ],
    ablations: [
      "Panel B harder distractor shift (separate).",
      "Persistence, stale-transfer, relapse-timing CPU companions.",
    ],
    estimand: "Brier(M3) − Brier(M4) on DPO-correct DEAD; event = assigned-value regression.",
    decisionRule: [
      "SUPPORT if CI excludes zero; null reported as null with no post-hoc threshold changes.",
    ],
    claimIfSupported:
      "Checkpoint history adds predictive value for assigned-value relapse beyond margin and structure.",
    doesNotEstablish:
      "Not a layer/circuit causal claim; not an E0–E5 GPU result.",
    status: "Support",
    statusNote: "SUPPORT · Panel A confirmatory",
    resultSummary:
      "M3−M4 = 0.055 [0.025, 0.086]; behavioural RD replicates at 57.6pp (historical 81.8pp). M1 alone beats M4 on production Brier.",
  },
  {
    id: "LaneA",
    study: "Post-training",
    campaign: "Lanes",
    rqs: ["RQ4"],
    title: "Post-training arm labels",
    question: "Do H-PT1 / H-PT2 / H-PT3 patterns hold across post-training stages?",
    hypothesis: "Offline labels separate stronger / switch / no-change hypotheses.",
    design: ["Offline analysis over post-training checkpoints (Prakash et al. framing)."],
    controls: [],
    ablations: [],
    estimand: "Arm-level hypothesis support.",
    decisionRule: ["Proposed; not run."],
    claimIfSupported: "Post-training changes selective use in a predicted pattern.",
    status: "Built",
    statusNote: "Built; proposed; not run",
  },
  {
    id: "LaneB",
    study: "RvC bridge",
    campaign: "Lanes",
    rqs: ["RQ2"],
    title: "Value vs instruction by value form",
    question: "Does written vs computed value form separate value from instruction transfer?",
    hypothesis: "Results split cleanly by value_form factor.",
    design: ["CPU analysis over value_form factor cells."],
    controls: [],
    ablations: [],
    estimand: "Pattern by value form.",
    decisionRule: ["Proposed; not run."],
    claimIfSupported: "Value form is a necessary split for transfer claims.",
    status: "Built",
    statusNote: "Built; proposed; not run",
  },
  {
    id: "LaneD",
    study: "Developmental",
    campaign: "Lanes",
    rqs: ["RQ1", "RQ2"],
    title: "Olmo readability before use",
    question: "Across SFT→DPO→RLVR, does readability precede causal use?",
    hypothesis: "Probe accessibility rises before interchange success (baseline C2 instance).",
    design: ["Olmo 3 stage checkpoints as a natural training experiment."],
    controls: [],
    ablations: [],
    estimand: "Lag between readability and causal use.",
    decisionRule: ["Proposed; not run."],
    claimIfSupported: "A falsifiable instance of lagged coupling on this instrument.",
    status: "Built",
    statusNote: "Built; proposed; not run",
  },
  {
    id: "I1",
    study: "Repr",
    campaign: "Repr",
    rqs: ["RQ1"],
    title: "Helical number geometry",
    question: "Do number representations show helical geometry usable under patch?",
    hypothesis: "Helix vs ortho patches differ in predicted directions.",
    design: ["Fit helix; compare helix vs orthogonal patches."],
    controls: ["Orthogonal control direction."],
    ablations: [],
    estimand: "Patch effect difference helix vs ortho.",
    decisionRule: ["Proposed; not run."],
    claimIfSupported: "Number geometry is interventionally usable.",
    status: "Built",
    statusNote: "Built; proposed; not run",
  },
  {
    id: "I2",
    study: "Repr",
    campaign: "Repr",
    rqs: ["RQ1", "RQ2"],
    title: "J-lens true-vs-stale race",
    question: "Does a Jacobian lens show a true-vs-stale number race?",
    hypothesis: "Race metrics separate true and stale competitors.",
    design: ["Fit J-lens; run race protocol."],
    controls: [],
    ablations: [],
    estimand: "Race winner vs execution rivals.",
    decisionRule: ["Proposed; not run."],
    claimIfSupported: "True and stale compete in a measurable race.",
    status: "Built",
    statusNote: "Built; proposed; not run",
  },
  {
    id: "I3",
    study: "Repr",
    campaign: "Repr",
    rqs: ["RQ2"],
    title: "Stale-writing MLP neurons",
    question: "Do ranked MLP neurons write the stale note, and does ablation beat random?",
    hypothesis: "Ablating top stale-writing neurons reduces stale errors more than random.",
    design: ["Rank neurons; ablate vs random matched sets."],
    controls: ["Random ablation matched for norm/count."],
    ablations: [],
    estimand: "Stale-error reduction vs random.",
    decisionRule: ["Proposed; not run."],
    claimIfSupported: "Identifiable stale-writing units exist.",
    status: "Built",
    statusNote: "Built; proposed; not run",
  },
  {
    id: "Toy",
    study: "T",
    campaign: "Toy",
    rqs: [],
    title: "Planted-fix recovery",
    question: "Does the E5 pipeline recover a planted ground-truth component on a toy model?",
    hypothesis: "Known planted fix is recovered before any real E5 claim.",
    design: ["Train toy; plant fix; run attribution pipeline."],
    controls: ["Random components must not match planted recovery rate."],
    ablations: [],
    estimand: "Recovery of planted ground truth.",
    decisionRule: ["Must pass before E5 scientific claims."],
    claimIfSupported: "Attribution instruments distinguish constructed mechanisms.",
    status: "Built",
    statusNote: "Built; not run",
  },
  {
    id: "E6",
    study: "S6",
    campaign: "Repair",
    rqs: ["RQ4"],
    title: "Mechanism-guided recheck (conditional)",
    question:
      "Does an internal disagreement signal spend a fixed recheck budget better than the strongest visible-evidence policy?",
    hypothesis: "Oracle-free internal trigger beats matched retry/reread/verifier at equal cost.",
    design: ["Frozen lever vs perturbation, retry, reread, verifier on held-out issues."],
    controls: ["Equal-budget visible policies; clean-case harm tolerance."],
    ablations: [],
    estimand: "Net improvement, harm, cost.",
    decisionRule: ["Written only if independent positive result supports it."],
    claimIfSupported: "Internal-signal recheck beats visible triggering at equal budget.",
    status: "Not built",
    statusNote: "Conditional · stub only",
  },
];

export const experimentsByCampaign: {
  id: string;
  title: string;
  blurb: string;
  ids: string[];
}[] = [
  {
    id: "Gate",
    title: "Competence gate",
    blurb: "E0 calibrates difficulty and clean competence before mechanistic spend.",
    ids: ["E0"],
  },
  {
    id: "Paper1",
    title: "Paper 1 · inference",
    blurb: "Decode, interchange triad, then natural-error forecast. G1 is the stop/go.",
    ids: ["E1", "E2", "E3"],
  },
  {
    id: "Paper2",
    title: "Paper 2 · learning",
    blurb: "Cue-LoRA recovery, then in-model attribution of the gain.",
    ids: ["E4", "E5"],
  },
  {
    id: "P1",
    title: "P1 · checkpoint history",
    blurb: "CPU confirmatory replication. Primary verdict: SUPPORT.",
    ids: ["P1"],
  },
  {
    id: "Lanes",
    title: "Analysis lanes",
    blurb: "Post-training, value-form bridge, Olmo developmental — built, not run.",
    ids: ["LaneA", "LaneB", "LaneD"],
  },
  {
    id: "Repr",
    title: "Representation probes",
    blurb: "Helix, J-lens race, stale-writing neurons.",
    ids: ["I1", "I2", "I3"],
  },
  {
    id: "Toy",
    title: "Toy track",
    blurb: "Planted ground truth before real E5 claims.",
    ids: ["Toy"],
  },
  {
    id: "Repair",
    title: "Conditional repair",
    blurb: "E6 only if an independent positive result supports a product paper.",
    ids: ["E6"],
  },
];

export const e2Conditions: TableData = {
  headers: ["Condition", "Expected if site carries state"],
  rows: [
    ["Targeted donor → recipient", "Moves toward triad-predicted rival"],
    ["Donor reversal", "Sign flips"],
    ["Self patch", "≈ 0"],
    ["Irrelevant / non-candidate site", "≈ 0"],
    ["Norm-matched random", "≈ 0 (strongest control)"],
    ["Downstream independence", "Effect disappears"],
  ],
};

/** @deprecated alias for older imports */
export const e2aConditions = e2Conditions;
