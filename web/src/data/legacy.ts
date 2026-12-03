import type { TableRow } from "./types";

export const legacyCommit = "0062481";
export const legacyCommitUrl =
  "https://github.com/Adya6714/computational_reasoning/commit/0062481";

export const legacyIntro =
  "Legacy RQ1 to RQ4 designs are retired from the working tree by the new documentation set. They remain recoverable at commit 0062481. Two pasted external reviews were synthesized into the consolidated portfolio: the programme-level critique motivated consolidation; the detailed experiment review supplied historical IDs and claims.";

export const legacyDisposition: TableRow = {
  headers: ["Original IDs", "Decision", "New home"],
  rows: [
    [
      "RQ1 E1 to E4",
      "Merge; localize only where it tests value, binding or source use",
      "S1/E1, S2/E2A",
    ],
    [
      "RQ1 E5",
      "Drop sweep; keep targeted interference controls",
      "E2A controls",
    ],
    ["RQ1 E6", "Redesign", "S5/E5A"],
    [
      "RQ2 V1 and RQ3 X3-0",
      "Merge into known-route validation gate",
      "V0",
    ],
    [
      "RQ2 E1 to E4",
      "Merge; keep operator timing where it discriminates hypotheses",
      "S2/E2A, E2B",
    ],
    [
      "RQ2 E5 to E7",
      "Drop independent depth, composition and control campaigns",
      "(composition kept only in E5B)",
    ],
    ["RQ2 E8", "Integrate into repository benchmark", "docs/01"],
    [
      "RQ3 X3-1 to X3-5",
      "Merge into natural-event corpus",
      "S3/E3A, E3B",
    ],
    [
      "RQ3 X3-6 to X3-7",
      "Drop standalone geometry and self-conditioning; keep relevant matched controls",
      "E3 controls",
    ],
    [
      "RQ3 X3-8",
      "Replace checkpoint-only inference",
      "S4/E4, S5",
    ],
    [
      "RQ4 E0",
      "Keep as shared scoring infrastructure",
      "rc/grading, rc/model/score.py",
    ],
    [
      "RQ4 E1 to E3, E6, E7, E9, E10",
      "Consolidate into one conditional lever and evaluation contract",
      "S6/E6",
    ],
    [
      "RQ4 E4, E5, E8",
      "Defer (restricted LoRA, auxiliary objectives, grafting)",
      "docs/06 §5",
    ],
  ],
};
