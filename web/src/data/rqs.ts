import type { Status, TableData } from "./types";

export const designStatusLine =
  "Design v1.1 + addendum. P1 Panel A confirmatory: SUPPORT (CPU). Mechanistic E0–E5 GPU campaign not yet run.";

export const programmeSummary =
  "When a Python program holds both a variable's current value and a stale one, how does a language model represent the two, and which one drives its answer? Computational Reasoning (RC) studies that question on StaleState-Py — a generator whose every rival hypothesis predicts a distinct, execution-computed integer. Paper 1 tests which of value, instruction or binding an activation patch carries. Paper 2 attributes training-induced recovery gains to a specific component. A repair paper exists only if an independent positive result supports it.";

export const ILLUSTRATIVE_LABEL =
  "Illustrative example from the design worked example; numbers are execution-computed, not model results.";

export interface ResearchQuestion {
  id: "RQ1" | "RQ2" | "RQ3" | "RQ4";
  short: string;
  wording: string;
  servedBy: string;
  contributes: string;
  status: Status;
  statusNote: string;
}

export const researchQuestions: ResearchQuestion[] = [
  {
    id: "RQ1",
    short: "Representation",
    wording:
      "What computational information and state do language models internally represent, and how are these representations organized?",
    servedBy: "E1, repr I1–I3, E5A",
    contributes:
      "Whether current and rival states are linearly accessible, and how number / stale geometry is organized",
    status: "Fixed",
    statusNote: "Fixed (PI, 29 Nov 2026)",
  },
  {
    id: "RQ2",
    short: "Computation",
    wording:
      "How do language models transform, update, maintain, and use computational information during multi-step reasoning?",
    servedBy: "E2, E2B, Lane B (RvC)",
    contributes:
      "Whether a patched site carries value, instruction or binding, and when that state becomes causally relevant",
    status: "Fixed",
    statusNote: "Fixed (PI, 29 Nov 2026)",
  },
  {
    id: "RQ3",
    short: "Computational failure and recovery",
    wording:
      "How do computational errors arise, persist, and propagate, and under what conditions are they detected, corrected, bypassed, or recovered from?",
    servedBy: "E0, E3, P1",
    contributes:
      "Whether a frozen site forecasts natural persist/recover, and whether checkpoint history predicts assigned-value relapse",
    status: "Fixed",
    statusNote: "Fixed (PI, 29 Nov 2026) · P1 SUPPORT",
  },
  {
    id: "RQ4",
    short: "Causal improvement",
    wording:
      "Can interventions on the underlying computational mechanisms improve reasoning reliability, and do these improvements generalize?",
    servedBy: "E4, E5, E6 (conditional)",
    contributes:
      "Whether cue training changes selective recovery, which component carries the gain, and whether a recheck lever helps",
    status: "Fixed",
    statusNote: "Fixed (PI, 29 Nov 2026)",
  },
];

export const unitOfStudy =
  "One StaleState-Py program: competing current vs stale state, with execution-computed rival answers.";

export const exportExample = {
  label: ILLUSTRATIVE_LABEL,
  setup: [
    "Recipient R updates record B and later queries record A.",
    'A scratch note says inv["A"] is 32 — stale and wrong.',
    "An activation patch from a donor can carry value, instruction, binding, or nothing usable.",
  ],
  rel: {
    title: "Value transfer",
    evidence:
      "Donor ends with the same queried value through a different update path. If the recipient emits the donor's final value for A, the patch carried the value.",
    nextAction: "Answer equals donor's queried value.",
  },
  irr: {
    title: "Instruction / binding",
    evidence:
      "Same-value different-update donors separate instruction transfer (apply donor's update) from binding transfer (which record changed, with the recipient's own increment).",
    nextAction: "Answer matches the triad cell for instruction or binding — not the donor's answer copy.",
  },
  takeaway:
    "The donor triad is the instrument: four rival explanations make four different integer predictions under the interpreter.",
};

export const threeFactors: TableData = {
  headers: ["Factor", "Example values", "Why it matters"],
  rows: [
    ["Start value / increment k", "2-digit, independent per donor/recipient", "Separates value from instruction transfer"],
    ["Update target U", "A or B, direct or via alias", "Separates which record changed from what it became"],
    ["Scratch note", "absent / stale-wrong / stale-correct", "Competing intermediate; ignore-every-note fails half the time"],
  ],
};

export const consumerTruthTable: TableData = {
  headers: ["Consumer", "Reads", "Executable output logic"],
  rows: [
    ["FRESH", "After update", "Current post-update value"],
    ["SNAPSHOT", "Value captured before update", "Stale captured value"],
  ],
};

export const candidateDiscoveries = [
  {
    paper: "Paper 1",
    text: "Before intervening we predicted four different answers from four rival explanations. On unseen program families and unseen operators, one pre-registered pattern won (value, instruction or binding transfer, or a reproducible difference across families), and the effect disappeared when the downstream computation did not depend on that state.",
  },
  {
    paper: "Paper 2",
    text: "When informative-cue training improves cue-free recovery, the gain is carried by component X. Reverting X alone removes most of the gain; adding X alone to the base restores most of it; the change transfers to operators never trained on.",
  },
  {
    paper: "P1 (CPU, confirmed)",
    text: "Among genuinely DPO-correct DEAD outputs, previous SFT assignment-following improves prediction of final assigned-value regression beyond DPO confidence and structural features (SUPPORT on Panel A).",
  },
  {
    paper: "Repair (conditional)",
    text: "One frozen, oracle-free intervention beats generic perturbation, retry, reread and a same-information verifier on net improvement, clean-case harm and cost.",
  },
];

export const defeaters: TableData = {
  headers: ["Claim", "Defeater we test for"],
  rows: [
    [
      "Site carries state",
      "Strongest control (norm-matched random / non-candidate) matches targeted effect",
    ],
    [
      "Pattern is value / instruction / binding",
      "Triad cells do not match the predicted pattern; recipient copies donor answer",
    ],
    [
      "Forecast reflects mechanism",
      "Visible-trace or generic hidden-state probe matches the frozen site at the same cutoff",
    ],
    [
      "Training changed recovery",
      "Clean competence collapses in the comparison arm; SHUF damage masquerades as BIND gain",
    ],
    [
      "History predicts relapse",
      "Family-clustered CI for M3−M4 includes zero; or integrity / lock fails",
    ],
  ],
};

export const paperMap: TableData = {
  headers: ["Paper", "Experiments", "Headline condition", "Fallback if headline fails"],
  rows: [
    [
      "Paper 1",
      "E1, E2, E2B, E3",
      "G1 triad pattern wins over strongest control; E3 validates natural-error forecast",
      "Narrow to controlled causal finding (E1/E2) with honest boundary report",
    ],
    [
      "Paper 2",
      "E4, E5",
      "Reproducible cue-free recovery gain AND component agreement across methods",
      "Report behavioural training effect only, or null with precision",
    ],
    [
      "P1 note",
      "P1 CPU",
      "SUPPORT on Panel A primary estimand (done)",
      "Nuance retained: M1 can beat M4 on production Brier",
    ],
    [
      "Repair",
      "E6",
      "Beats best matched comparison with tolerable harm",
      "Not written",
    ],
  ],
};

export const nonGoals = [
  'No claim of priority for "readable-but-unused state" or "first to patch across checkpoints".',
  "No claim that the programme resolves Learning Mechanics Directions 4 or 10 — only falsifiable instances.",
  "No coding-agent or product claim from StaleState-Py alone; SWE is an external anchor.",
  "P1 SUPPORT is predictive, not a circuit-level causal claim.",
];

export const campaignOverview: TableData = {
  headers: ["Track", "Experiments", "Decisive comparison", "Primary output"],
  rows: [
    [
      "Gate",
      "E0",
      "Clean competence + calibratable stale-error band",
      "G0 packet before mechanistic spend",
    ],
    [
      "Paper 1",
      "E1, E2, E3",
      "Triad pattern vs strongest control on sealed families",
      "Which of value / instruction / binding / none the site carries",
    ],
    [
      "Paper 2",
      "E4, E5",
      "BIND vs SHUF recovery; removal/rescue agreement",
      "Component that carries the training-induced gain",
    ],
    [
      "P1 (CPU)",
      "P1",
      "Brier(M3) − Brier(M4) CI excludes zero",
      "SUPPORT — history improves relapse prediction",
    ],
    [
      "Conditional repair",
      "E6",
      "Internal trigger vs equal-budget visible policies",
      "Net improvement, harm, cost",
    ],
  ],
};
