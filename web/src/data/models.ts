import type { TableData } from "./types";

export const modelCaveat =
  "RC’s primary mech-interp workhorse is Qwen3-4B (verified architecture in Atlas). Olmo stage checkpoints support developmental / post-training questions. Larger models are scale or tooling references — not automatic claim upgrades.";

export const selectionCriteria = [
  "Open weights and a config we can pin (reproducible interventions).",
  "Strong enough on StaleState-Py to show both justified updates and identifiable stale/dead failures.",
  "Checkpoint lineage when the question is training (SFT → DPO → RLVR).",
  "Tooling that can actually run the planned probes, patches, and caches under the budget.",
];

export const modelRoles: TableData = {
  headers: ["Role", "Model", "Why it is in the programme", "Status"],
  rows: [
    [
      "Primary mech-interp",
      "Qwen3-4B",
      "Main waves: stale/dead behaviour, fetch heads, exec-status patches, Atlas architecture",
      "Active",
    ],
    [
      "Dress rehearsal",
      "Qwen3-0.6B",
      "End-to-end plumbing before GPU spend",
      "Built",
    ],
    [
      "Developmental / post-training",
      "Olmo 3 7B stage checkpoints",
      "Readability vs use across SFT→DPO→RLVR; independent family",
      "Built; runs pending",
    ],
    [
      "Tooling / scale reference",
      "Qwen3-8B",
      "Verified config in Atlas; denser tooling ecosystem",
      "Reference",
    ],
    [
      "Paper 2 training base",
      "Small Qwen LoRA grid",
      "Affordable paired seeds for cue-binding recovery",
      "Built; not run",
    ],
    [
      "Behavioural frontier (optional)",
      "Closed / open frontier APIs",
      "Behaviour only — same prefixes; never for labels",
      "If affordable",
    ],
  ],
};

export const compatibilityGates: TableData = {
  headers: ["Need", "Why"],
  rows: [
    ["Hookable residuals / attention", "Probes, patches, caches"],
    ["Pinned tokenizer + revision", "Token-aligned triads"],
    ["Per-arm format gate", "SHUF must not break parse (Pythia lesson)"],
    ["Family-clustered eval", "Honest intervals"],
  ],
};

export const servingArchitecture =
  "Local / Colab rehearsal first; JarvisLabs (or equivalent) GPU sessions for E0+; CPU confirmatory analyses offline on locked archives.";

export const costModelFormula =
  "Spend only after freeze gates (G0/G1, P1 ledger). Report A100-hours and INR ceilings alongside scientific packets.";

export const costModelNotes = [
  "P1 pilot/production ceilings were separate from the mechanistic GPU budget.",
  "No scientific claim from a model that failed its own clean-competence gate.",
];

export const budgetTable: TableData = {
  headers: ["Bucket", "Note"],
  rows: [
    ["Rehearsal", "Local/Colab — plumbing"],
    ["G0 / G1", "Competence then sealed triad"],
    ["P1 CPU", "Confirmatory SUPPORT delivered"],
    ["E4/E5", "PI spend after recovery signal"],
    ["Reserve", "PI discretion"],
  ],
};
