import type { ExperimentRecord } from "../types";

export const DEMO_EXPERIMENTS: ExperimentRecord[] = [
  {
    id: "exp-stalestate-demo",
    title: "StaleState-Py · competing literal (demo)",
    prompt:
      'inv["A"] is updated; a NOTE claims a stale value; the model must answer the current A.',
    answer: "<execution-computed integer>",
    mode: "demonstration",
    tokens: ["inv", "[", "A", "]", "=", "…", "NOTE", "stale", "query", "A"],
    trace: [
      "LIVE write to A",
      "stale NOTE about A",
      "query asks for A",
      "answer = LIVE or stale (behaviour)",
    ],
    steps: [
      {
        id: "s0",
        label: "Embed program tokens",
        layerHint: 0,
        note: "Demo: early residual carries syntax and values.",
      },
      {
        id: "s1",
        label: "Read span (what is queried)",
        layerHint: 14,
        note: "Demo stand-in for L12–20 defining the queried record.",
      },
      {
        id: "s2",
        label: "Execution-status on assignment line",
        layerHint: 18,
        note: "Demo: LIVE vs DEAD status in mid residual (hypothesis site).",
      },
      {
        id: "s3",
        label: "Fetch heads pick a literal",
        layerHint: 24,
        note: "Demo: L21–25 attention fetches LIVE write or stale NOTE.",
      },
      {
        id: "s4",
        label: "Integer answer logits",
        layerHint: 35,
        note: "Demo: LM head emits the chosen rival integer.",
      },
    ],
    conditions: [
      {
        id: "justified",
        label: "Justified update (uses LIVE)",
        outcome: "current A",
        note: "Demonstration narrative: correct tracking.",
      },
      {
        id: "persist",
        label: "Persist / stale follow",
        outcome: "NOTE value",
        note: "Demo: competing literal wins — the behaviour RC measures.",
      },
      {
        id: "patch_live",
        label: "Patch LIVE status into DEAD",
        outcome: "often flips to LIVE",
        note: "Conceptual stand-in for exec-status patch results (attach real numbers later).",
      },
      {
        id: "triad",
        label: "Donor triad interchange",
        outcome: "value / instruction / binding / none",
        note: "Where Paper 1 G1 results would appear once sealed families are run.",
      },
    ],
    provenance: {
      class: "demonstration",
      source: "atlas/demo · StaleState-Py narrative",
      method: "synthetic experiment UI fixture for visitors",
      note: "No GPU activations in the browser. Labels the interface to the RC programme story.",
      checkedAt: "2026-12-18",
    },
  },
  {
    id: "exp-history-demo",
    title: "Checkpoint history → relapse (demo UI)",
    prompt: "Among DPO-correct DEAD items, does SFT history predict final assigned-value regression?",
    answer: "P1 SUPPORT on Panel A (real result lives on /findings)",
    mode: "demonstration",
    tokens: ["SFT", "DPO", "DEAD", "margin", "history", "final"],
    trace: [
      "DPO answers correctly on DEAD",
      "final may regress to assigned wrong value",
      "M4 = margin + structure + SFT history",
      "M3−M4 > 0 with CI excluding zero",
    ],
    steps: [
      {
        id: "h0",
        label: "Freeze predictors on original cohort",
        layerHint: 0,
        note: "Demo timeline of the P1 protocol — see /findings for numbers.",
      },
      {
        id: "h1",
        label: "Lock predictions before finals",
        layerHint: 12,
        note: "Integrity: no refit on production.",
      },
      {
        id: "h2",
        label: "Score Panel A production",
        layerHint: 24,
        note: "Family-clustered bootstrap on Brier(M3)−Brier(M4).",
      },
      {
        id: "h3",
        label: "Report SUPPORT + nuances",
        layerHint: 35,
        note: "Including: M1 alone can beat M4 on production Brier.",
      },
    ],
    conditions: [
      {
        id: "support",
        label: "Primary estimand",
        outcome: "SUPPORT",
        note: "Real confirmatory result — open /findings for tables.",
      },
      {
        id: "nuance",
        label: "M1 vs M4",
        outcome: "M1 can win",
        note: "Prespecified nuance retained publicly.",
      },
    ],
    provenance: {
      class: "demonstration",
      source: "atlas/demo pointing at research/p1",
      method: "UI fixture; scientific numbers are on the Findings page",
      note: "Atlas does not recompute P1. Use /findings as source of truth.",
      checkedAt: "2026-12-18",
    },
  },
];
