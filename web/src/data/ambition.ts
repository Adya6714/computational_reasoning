export const ambitionHero = {
  kicker: "For visitors · what I am building",
  title: "I am building a mechanistic account of how language models execute — and fail — short programs.",
  lead:
    "My name is Adya Srivastava. I am an AI Resident at Lossfunk. Computational Reasoning (RC) is my research programme: open problems in mechanistic interpretability, attacked on code where every rival explanation has an execution-computed answer.",
};

export const solvingNow = [
  {
    title: "What goes wrong",
    text: "Models follow writes that never take effect — stale notes, dead assignments, writes to copies — even when they can track short programs almost perfectly. That is not a benchmark miss; it is a mechanism failure.",
  },
  {
    title: "What I want to explain",
    text: "Which internal state is represented, which circuit fetches it, which gate decides whether it is used, and how SFT → DPO → RLVR retunes that gate. The working picture is gated fetch.",
  },
  {
    title: "What would count as success",
    text: "A causal story that ties one internal gate to multiple surface failures, survives family-held-out tests, and predicts what training changes inside the model — not just that the score moved.",
  },
];

export const ambitions = [
  {
    title: "Near term",
    items: [
      "Prove mediation: execution-status gate → head fetch → answer (not correlation alone).",
      "Test whether stale notes, dead code, and aliasing share one gate.",
      "Finish sealed-family interchange (G1) so Paper 1 has a pre-registered pattern winner.",
    ],
  },
  {
    title: "Medium term",
    items: [
      "Feature-level description of the gate (where status is computed, not only read).",
      "Circuit- and weight-level account of what RLVR undoes after DPO.",
      "Attribute training-induced recovery to a specific component (Paper 2).",
    ],
  },
  {
    title: "Longer arc",
    items: [
      "A reliability lever that spends recheck budget from an internal disagreement signal — only if the mechanism earns it.",
      "Falsifiable instances of Learning Mechanics-style questions (composition / functional similarity) on this instrument.",
      "Keep the programme honest: nulls, nuances, and scooped baselines stay visible.",
    ],
  },
];

export const visitorPath = [
  {
    href: "/findings",
    title: "Findings",
    blurb: "What is already confirmed (including P1 SUPPORT) and what is not claimed.",
  },
  {
    href: "/programme",
    title: "Programme",
    blurb: "Four fixed RQs, paper map, defeaters, and the unit of study.",
  },
  {
    href: "/atlas",
    title: "Model Atlas",
    blurb: "Interactive sketch of the gated-fetch hypothesis on a real architecture.",
  },
  {
    href: "/experiments",
    title: "Experiments",
    blurb: "The campaign map: gates, papers, CPU replication, open lanes.",
  },
  {
    href: "/prior-work",
    title: "Prior work",
    blurb: "Where the field already is, and the gap RC is aimed at.",
  },
];

export const whyPublic = [
  "So collaborators and curious readers can see the ambition before the papers land.",
  "So claims stay scoped: predictive results are not quietly upgraded into circuit claims.",
  "So the open holes (H1–H5) stay public — that is the research, not a footnote.",
];
