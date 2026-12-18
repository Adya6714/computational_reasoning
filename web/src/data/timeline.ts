import type { TableData } from "./types";

export const timelineTable: TableData = {
  headers: ["Dates (IST)", "Milestone", "Deliverable", "Spend"],
  rows: [
    [
      "Early Dec",
      "Design freeze",
      "v1.1 design + addendum; StaleState-Py as primary; SWE as anchor only",
      "₹0",
    ],
    [
      "Through mid Dec",
      "Instrument build",
      "Generator, oracle, triad, E0–E5 pipeline, rehearsal scripts — built on rc-v1.1",
      "₹0 GPU scientific",
    ],
    [
      "14 Dec",
      "P1 CPU confirmatory",
      "Panel A production: SUPPORT on Brier(M3)−Brier(M4); integrity lock; behavioural RD replicates",
      "CPU only",
    ],
    [
      "18 Dec · Demo Day",
      "Furthest honest gate",
      "Show furthest gate passed, labelled honestly — P1 SUPPORT is the confirmed CPU result; mechanistic G0/G1 not yet GPU-run",
      "none",
    ],
    [
      "Next",
      "GPU E0 → G1",
      "Rehearse → Qwen3-4B E0 → probes → triad G1 on sealed families",
      "PI spend gate",
    ],
    [
      "After G1 GO",
      "Paper 1 complete",
      "E2B timing + E3 natural-error forecast",
      "design budget",
    ],
    [
      "After E4 calibration",
      "Paper 2",
      "Cue-LoRA grid + E5 attribution (toy planted-fix first)",
      "design budget",
    ],
    [
      "Conditional",
      "E6",
      "One frozen lever vs best matched comparison",
      "₹600 class",
    ],
  ],
};

export const budgetGates: TableData = {
  headers: ["Gate", "Ceiling / note", "Unlocks"],
  rows: [
    ["Rehearsal", "Local / Colab", "Plumbing confidence"],
    ["G0", "E0 competence packet", "E1/E2 spend"],
    ["G1", "Triad on sealed test", "Paper 1 mechanistic claim"],
    ["E4 spend", "PI sign-off", "33-run cue-LoRA"],
    ["P1 pilot", "₹65 max", "Panel A production decision"],
    ["P1 production", "₹430 provisional", "Independent replication (done on archive)"],
  ],
};

export const riskRegister: TableData = {
  headers: ["Risk", "Mitigation"],
  rows: [
    [
      "SHUF damages format (seen on Pythia)",
      "Every arm gets its own format + clean-competence gate",
    ],
    [
      "Fake positive from random patch (Pythia E2A)",
      "Absolute advantage over strongest control; family intervals",
    ],
    [
      "Rival integer collisions",
      "Reject item; log rejection rate per template",
    ],
    [
      "P1 family overlap on transfer analyses",
      "Do not claim independent replication while overlap remains",
    ],
    [
      "M1 beats M4 on production",
      "Prespecified: report all predictors; nuance retained",
    ],
  ],
};

export const openPiDecisions: TableData = {
  headers: ["ID", "Decision", "Status"],
  rows: [
    ["S1", "SWE issue as external anchor only", "Design locked"],
    ["S4", "Frozen pool sizes", "Proposed in design"],
    ["P1 ledger", "Freeze after readiness audit", "Confirmatory run complete on production archive"],
    ["G0/G1", "First competent-model GPU session", "Open — scripts ready"],
  ],
};

export const waterfallStages = [
  "generated items",
  "oracle-distinct items",
  "token-aligned donor/recipient pairs",
  "family-split train / dev / test",
  "attempted generations",
  "parseable integer answers",
  "rival category assigned",
  "scorable margin / triad cell",
];

export const waterfallLeaves = [
  "value / instruction / binding / none / other",
  "format failure (reported separately)",
];
