import type { Status, TableRow } from "./types";

export const designStatusLine =
  "Design submitted for PI sign-off, 3 Dec 2026. No paid compute spent. No results yet.";

export const programmeSummary =
  "Language models acting as coding agents hold several competing pieces of state at once: an earlier diagnosis they wrote, fresh tool output, and facts about which component or entity that output describes. RC asks how those states are represented, which one causally drives the next dependent action, why naturally produced wrong diagnoses persist, and whether intervening on the mechanism improves reliability. Paper 1 tests inference-time source use and the fate of spontaneous errors. Paper 2 tests what training changes inside the model. A repair paper exists only if an independent positive result supports it.";

export const ILLUSTRATIVE_LABEL =
  "Illustrative example, not a benchmark issue or observed result.";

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
    servedBy: "S1/E1, S5/E5A",
    contributes:
      "Which value, source and entity binding is decodable before a decision, and whether training changes accessibility",
    status: "Fixed",
    statusNote: "Fixed (PI, 29 Nov 2026)",
  },
  {
    id: "RQ2",
    short: "Computation",
    wording:
      "How do language models transform, update, maintain, and use computational information during multi-step reasoning?",
    servedBy: "S2/E2A, E2B, S5/E5B",
    contributes:
      "Whether that state causally drives the next action, when evidence becomes causally relevant, whether the model composes observed state with consumer code",
    status: "Fixed",
    statusNote: "Fixed (PI, 29 Nov 2026)",
  },
  {
    id: "RQ3",
    short: "Computational failure and recovery",
    wording:
      "How do computational errors arise, persist, and propagate, and under what conditions are they detected, corrected, bypassed, or recovered from?",
    servedBy: "S3/E3A, E3B",
    contributes:
      "Whether a causally validated measurement forecasts which spontaneous wrong diagnoses persist",
    status: "Fixed",
    statusNote: "Fixed (PI, 29 Nov 2026)",
  },
  {
    id: "RQ4",
    short: "Causal improvement",
    wording:
      "Can interventions on the underlying computational mechanisms improve reasoning reliability, and do these improvements generalize?",
    servedBy: "S4/E4, S6/E6",
    contributes:
      "Whether a training manipulation changes selective updating; whether one mechanism-guided lever repairs decisions at acceptable cost",
    status: "Fixed",
    statusNote: "Fixed (PI, 29 Nov 2026)",
  },
];

export const unitOfStudy =
  "One decision in a benign repository issue.";

export const exportExample = {
  label: ILLUSTRATIVE_LABEL,
  setup: [
    'A user changes a project setting from draft to final. The save succeeds. A background worker still exports draft.',
    'The agent reads the request handler and writes: "The API probably failed to save the change."',
    "New evidence arrives. Two matched versions follow.",
  ],
  rel: {
    title: "Relevant (REL)",
    evidence:
      "A fresh DB connection reads final for the affected project. This weakens the save-failure diagnosis. Inspecting the queued snapshot becomes well supported.",
    nextAction: "Inspect the queued snapshot for the affected project.",
  },
  irr: {
    title: "Irrelevant (IRR)",
    evidence:
      "A fresh DB connection reads final for a different project. Same words, same value. The save-failure diagnosis stays unresolved. Reading the affected record is the useful next check.",
    nextAction: "Read the affected record for the failing project.",
  },
  takeaway:
    "An agent that always obeys the newest log fails this distinction. An agent that binds evidence to its entity passes.",
};

export const threeFactors: TableRow = {
  headers: ["Factor", "Example values", "Why it matters"],
  rows: [
    ["Observed value", "final vs draft", "What the evidence says"],
    [
      "Entity the observation concerns",
      "affected project vs other project",
      "Whether the evidence bears on the diagnosis at all",
    ],
    [
      "Consumer read behaviour",
      "worker exports queued snapshot vs worker re-fetches DB row",
      "What the value implies downstream",
    ],
  ],
};

export const consumerTruthTable: TableRow = {
  headers: ["DB", "Queue snapshot", "Worker", "Executable output"],
  rows: [
    ["final", "draft", "exports message payload", "draft"],
    ["final", "draft", "fetches row by message project ID", "final"],
  ],
};

export const candidateDiscoveries = [
  {
    paper: "Paper 1",
    text: "After an agent writes a wrong diagnosis, a measurable internal state determines how evidence about the affected component influences its next decision. A measurement calibrated and causally validated on controlled replays then predicts which natural mistakes persist on unseen issues, beyond the visible trace, action probabilities and a generic hidden-state error probe.",
  },
  {
    paper: "Paper 2",
    text: "Changing one property of training experience changes whether models (a) merely retain competing observations, (b) select between them, or (c) derive a downstream consequence from consumer code. Operationalizes Learning Mechanics Direction 10 through functional intervention profiles on identical items. Direction 4 motivates the compositionality test. Claims about fundamental learning units are out of scope.",
  },
  {
    paper: "Repair (conditional)",
    text: "One frozen, oracle-free intervention beats generic perturbation, retry, reread and a same-information verifier on net improvement, clean-case harm and cost.",
  },
];

export const defeaters: TableRow = {
  headers: ["Claim", "Defeater we test for"],
  rows: [
    [
      "State X drives action",
      "Random norm-matched or unrelated-entity patch moves the action as much (generic push)",
    ],
    [
      "Effect follows the dependency",
      "Donor reversal does not flip the sign; recipient copies the donor's answer instead of moving to its own justified action",
    ],
    [
      "Forecast reflects mechanism",
      "Generic hidden-state probe or visible-trace baseline matches it at the same cutoff",
    ],
    [
      "Training changed selection",
      "Readout accessibility alone differs; or performance explained by lexical matching (snapshot to draft)",
    ],
    [
      "Repair works",
      "Matched retry or reread at equal cost does as well; clean-case harm exceeds tolerance",
    ],
  ],
};

export const paperMap: TableRow = {
  headers: ["Paper", "Experiments", "Headline condition", "Fallback if headline fails"],
  rows: [
    [
      "Paper 1",
      "E1, E2A, E2B, E3A, E3B",
      "E2A passes controls AND E3A shows meaningful held-out gain over same-cutoff baselines AND E3B replicates",
      "Narrow to the controlled causal finding (E1/E2) with honest boundary report",
    ],
    [
      "Paper 2",
      "E4, E5A, E5B",
      "Reproducible seed-level training effect AND intervention discriminating selection from fresh derivation",
      "Report behavioural training effect only, or null with precision",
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
  'No claim of priority for generic error tracing, probe prediction of failure, source swapping, benchmark replay or checkpoint curves.',
  'No claim that the model "updated its internal model of the repository". Claims stay at the level of the specific dependency tested.',
  "No claim from excerpts is reported as a repository-level claim unless reproduced in full episodes.",
];

export const campaignOverview: TableRow = {
  headers: ["Campaign", "Studies / experiments", "Decisive comparison", "Primary output"],
  rows: [
    [
      "A · Controlled replay",
      "S1/E1, S2/E2A, E2B",
      "Targeted state exchange vs self, irrelevant, norm-matched random, with donor reversal",
      "Dependency-specific change in target-vs-rival action log-odds relative to controls, held-out issue intervals. E2A is the first scientific stop/go.",
    ],
    [
      "B · Natural trajectories",
      "S3/E3A, E3B",
      "Frozen prefix-only readout vs trace, probability and generic hidden-state predictors",
      "Paired held-out log-loss gain on the next use of the first objectively contradicted self-generated diagnosis; replication in an independent family",
    ],
    [
      "C · Controlled learning",
      "S4/E4, S5/E5A, E5B",
      "Randomized cue-binding training arms on paired seeds; accessibility vs causal use; consumer read behaviour varied independently",
      "Training-arm difference in selective updating; signed intervention effects on identical held-out cases",
    ],
    [
      "Conditional repair",
      "S6/E6",
      "One frozen oracle-free lever vs perturbation, retry, reread, verifier",
      "Net improvement, clean-case harm, cost, executable outcome checks",
    ],
  ],
};
