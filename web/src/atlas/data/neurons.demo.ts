import type { NeuronRecord } from "../types";

const demoProv = {
  class: "demonstration" as const,
  source: "atlas/demo · RC gated-fetch labels",
  method: "synthetic teaching artifact",
  note: "NOT measured activations. Labels match the RC hypothesis sketch for visitors.",
  checkedAt: "2026-12-18",
};

/** Sparse demo subset aligned to the gated-fetch story — never claim measured. */
export const DEMO_NEURONS: NeuronRecord[] = [
  {
    id: "L14.resid.read",
    layer: 14,
    component: "mlp",
    index: 1400,
    activationDemo: 0.7,
    topTokensDemo: [
      { token: "A", score: 0.62 },
      { token: "query", score: 0.4 },
      { token: "[", score: 0.28 },
    ],
    explanation: "Demo stand-in: read-span unit that tracks which record is queried.",
    explanationStatus: "auto_unvalidated",
    provenance: demoProv,
  },
  {
    id: "L18.resid.status",
    layer: 18,
    component: "mlp",
    index: 512,
    activationDemo: 0.78,
    topTokensDemo: [
      { token: "LIVE", score: 0.55 },
      { token: "DEAD", score: 0.48 },
      { token: "=", score: 0.31 },
    ],
    explanation: "Demo stand-in: execution-status / provenance signal on the assignment line.",
    explanationStatus: "auto_unvalidated",
    provenance: demoProv,
  },
  {
    id: "L24.attn.fetch",
    layer: 24,
    component: "attn",
    index: 7,
    activationDemo: 0.81,
    topTokensDemo: [
      { token: "NOTE", score: 0.58 },
      { token: "write", score: 0.52 },
      { token: "42", score: 0.41 },
    ],
    explanation: "Demo stand-in: fetch head that can attend to LIVE write or stale NOTE.",
    explanationStatus: "auto_unvalidated",
    provenance: demoProv,
  },
  {
    id: "L22.gate",
    layer: 22,
    component: "mlp",
    index: 220,
    activationDemo: 0.66,
    topTokensDemo: [
      { token: "use", score: 0.47 },
      { token: "ignore", score: 0.44 },
      { token: "status", score: 0.36 },
    ],
    explanation: "Demo stand-in: gate that may weight whether the fetched literal is used (H1 open).",
    explanationStatus: "none",
    provenance: demoProv,
  },
];
