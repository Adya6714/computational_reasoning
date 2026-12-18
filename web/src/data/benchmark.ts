import type { TableData } from "./types";

export const benchmarkStatusLine =
  "Primary: StaleState-Py. External anchors: REval slice + one SWE-Bench Pro issue. Sites and thresholds never chosen on anchors.";

export const staleStateFacts = [
  "Generator of hard-by-default Python programs (≈25–60 lines) with alias chains, mutations in calls, and competing scratch notes.",
  "Every rival hypothesis predicts a distinct integer under the interpreter (sys.settrace oracle). Items where rivals collide are rejected.",
  "Labels never come from an LLM — ground truth is program execution.",
  "Splits are by template family before variants are made; train / dev / test families are disjoint.",
  "Token alignment: donor and recipient differ only in factor tokens under the pinned Qwen tokenizer.",
];

export const factorTable: TableData = {
  headers: ["Factor", "Levels", "Why it exists"],
  rows: [
    ["Start value", "2-digit, independent per donor/recipient", "Separates value from instruction transfer"],
    ["Update target U", "A or B, direct or alias", "Separates which record changed"],
    ["Increment k", "2-digit, independent", "Separates instruction from binding"],
    ["Alias type", "alias vs copy", "Did the update modify the object later read?"],
    ["Consumer timing", "FRESH vs SNAPSHOT", "Composition with consumer behaviour"],
    ["Scratch note", "absent / stale-wrong / stale-correct", "Competing wrong intermediate"],
    ["Value form", "written vs computed", "Written mode is where Guo-style fixes apply; computed is the departure"],
    ["Distractors", "set per family in E0", "Difficulty knob so errors occur"],
    ["Consumer operator", "train vs held-out ops", "Composition / generalization"],
  ],
};

export const splitTable: TableData = {
  headers: ["Split", "Proposed scale", "Rule"],
  rows: [
    ["Train", "60 families × 100 items", "Site selection and training only"],
    ["Dev", "40 families × 50 items", "Freeze sites, thresholds, difficulty"],
    ["Test", "40 families × 50 items", "Sealed until G1; family-disjoint"],
  ],
};

export const oracleRivals = [
  "Value transfer",
  "Instruction transfer",
  "Binding transfer (recipient increment)",
  "No effect",
  "Donor-answer copy",
  "Stale note",
  "Stale note plus update",
  "Wrong key",
  "Alias treated as copy",
  "Round-number prior",
];

export const tierTable: TableData = {
  headers: ["Tier", "Content", "When"],
  rows: [
    [
      "Tier 1",
      "Records and aliases: dict, list, loop, attribute programs",
      "Validate probes, triads, scoring",
    ],
    [
      "Tier 2",
      "Graph algorithms as Python (BFS/Dijkstra, reachability, topo) with stale cache vs recompute",
      "Only after Tier 1 passes G1",
    ],
  ],
};

export const anchorTable: TableData = {
  headers: ["Anchor", "Role", "Constraint"],
  rows: [
    [
      "REval slice",
      "50–100 hand-adapted items, reported separately",
      "Never used to choose sites or thresholds",
    ],
    [
      "One SWE-Bench Pro issue",
      "Reality check from day one: full episode, replay cut, runnable excerpt",
      "Coding-agent claims need held-out issues later; not primary for mechanism",
    ],
  ],
};

/** Legacy SWE facts retained for archive context on the benchmark page. */
export const sweBenchProFacts = [
  "SWE-Bench Pro is an external anchor only (ScaleAI/SWE-bench_Pro). Primary mechanistic claims run on StaleState-Py.",
  "1,865 problems from 41 repositories; public / held-out / commercial splits. [PUB]",
  "One linked issue is kept from day one to expose synthetic–real mismatch early.",
];

export const factsAndConsequences: TableData = {
  headers: ["Fact", "Consequence", "Action"],
  rows: [
    [
      "Rival integers must be distinct",
      "Ambiguous items cannot adjudicate explanations",
      "Reject collisions; log rejection rate per template",
    ],
    [
      "Family is the unit of analysis",
      "Item-level CIs overstate precision",
      "Family-clustered intervals everywhere",
    ],
    [
      "Written vs computed value form",
      "Guo-style text redirection applies only to written mode",
      "Split every E0–E2 result by value_form",
    ],
    [
      "SHUF can break format (Pythia lesson)",
      "BIND−SHUF can measure SHUF damage, not BIND gain",
      "Every training arm gets its own format and clean-competence gate",
    ],
  ],
};

export const eligibilityCriteria = [
  "Executable oracle under sys.settrace for every rival hypothesis.",
  "Distinct rival predictions (collision → reject).",
  "Token-aligned donor/recipient pairs under the pinned tokenizer.",
  "Family-disjoint train / dev / test; disjoint name pools and value hashes.",
  "Difficulty calibrated on dev to the E0 error band — never raised past collapse into 'other'.",
];

export const issueFamilies: TableData = {
  headers: ["Family class", "Question", "Computation"],
  rows: [
    [
      "Records + aliases",
      "After mutating through an alias or copy, what is the queried field?",
      "Object identity vs copy; current vs note",
    ],
    [
      "List / loop / attribute",
      "Which element or accumulator is current after distractor updates?",
      "Structure generalization (list/loop held out for some tests)",
    ],
    [
      "Tier 2 graphs",
      "After an edge change, is the answer from stale cache or recompute?",
      "Cached distance / visited vs fresh search",
    ],
  ],
};

export const threeViews: TableData = {
  headers: ["View", "What the model sees", "Used by"],
  rows: [
    ["Full program", "Complete StaleState-Py source", "E0–E5 free generation and teacher-forced margins"],
    ["Donor/recipient pair", "Matched factor tokens, identical layout", "E2 triad interchange"],
    ["Anchor issue views", "Full episode / replay cut / excerpt", "SWE reality check only"],
  ],
};

export const actionClasses: TableData = {
  headers: ["Score mode", "Definition"],
  rows: [
    ["Free generation", "Greedy; first integer on the first line; rivals / other / format failure separate"],
    ["Teacher-forced", "Log-prob of each rival answer string over digit tokens; margin = target − ordinary"],
  ],
};

export const matchedVariants: TableData = {
  headers: ["Variant", "What changes", "What stays fixed"],
  rows: [
    ["REL / IRR entity (anchor)", "Which entity the tool result refers to", "Same repo snapshot and wording shape"],
    ["Donor triad cell", "Value / update / binding factors", "Token count and layout"],
  ],
};

export const decisionRubricPoints = [
  "Grade by execution-computed rivals, never by LLM judgement.",
  "Primary mechanistic outcomes are rival category and margins — not repository resolution.",
  "Report format failure separately from wrong rival.",
];

export const screeningTarget =
  "Reject any item where two rival hypotheses predict the same integer; keep rejection rates visible per template.";

export const splits: TableData = splitTable;
