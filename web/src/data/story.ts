import type { TableData } from "./types";

export const whoLine =
  "Adya Srivastava · AI Resident at Lossfunk · building Computational Reasoning (RC), a mechanistic interpretability programme on how language models execute — and fail — short programs.";

export const programmePitch =
  "Benchmarks say whether the answer is right. Mechanistic interpretability asks how the computation was performed, which internal state drove the next step, and why an intermediate error sometimes propagates and sometimes does not. RC attacks those open questions on code reasoning: competing current vs stale state, gated fetch of literals, and how post-training (SFT → DPO → RLVR) retunes the mechanism.";

export const designStatusLine =
  "Active programme. Waves of mech-interp evidence on Qwen3-4B / Olmo checkpoints. P1 Panel A confirmatory: SUPPORT (CPU). Next: gate↔head mediation and cross-instrument tests.";

export const workingModel = {
  title: "Working model: gated fetch",
  lead:
    "Code answers look like gated fetch: heads fetch candidate literals; an execution-status / provenance signal weights them; competing literals and weak gating produce the failures we measure; post-training retunes the gate more than the route.",
  pillars: [
    {
      title: "Behaviour",
      text: "Models follow writes that never take effect — stale notes in comments/strings, dead assignments in embedded hosts, and writes to copies — even when short programs are otherwise tracked almost perfectly.",
    },
    {
      title: "Route",
      text: "A mid-stack read span defines what is queried; later layers fetch a literal (last real write or a stale claim). A distributed head set carries the stale fetch.",
    },
    {
      title: "Gate",
      text: "An execution-status signal on the assignment-line residual controls whether a literal is used. Patching LIVE into DEAD flips ignored items at very high rates on our instruments.",
    },
    {
      title: "Training",
      text: "SFT→DPO lowers both stale-note and dead-follow behaviours. RLVR can erase DPO's execution-status gain over training steps while keeping note gains — the fetch window stays put.",
    },
  ],
};

export const openQuestions: {
  id: string;
  title: string;
  question: string;
  whyItMatters: string;
}[] = [
  {
    id: "H1",
    title: "Gate → attention mediation",
    question:
      "Does the execution-status gate causally control which heads fetch which literal — or are gate and attention only correlated?",
    whyItMatters:
      "Open mech-interp question: when you find a control signal and a circuit, prove mediation, not two separate stories.",
  },
  {
    id: "H2",
    title: "One gate, three failures",
    question:
      "Do stale notes, dead code, and alias/copy writes share one internal gate, or are they separate failure modes?",
    whyItMatters:
      "Priority claim shape: one mechanism explaining multiple surface bugs beats three disconnected patches.",
  },
  {
    id: "H3",
    title: "What RLVR changes",
    question:
      "Inside the model, what does RLVR undo after DPO — and does that generalise beyond one lineage?",
    whyItMatters:
      "Ties to published predictions that RL teaches *when* more than *how*; RC asks for circuit- and weight-level evidence on a behaviour RL reverses.",
  },
  {
    id: "H4",
    title: "Feature-level description",
    question:
      "Where is status computed, not only read? Can we name features (not only heads/residuals) that implement the gate?",
    whyItMatters:
      "Classic open problem in mech interp: move from site-level readouts to features and the computation that produces them.",
  },
  {
    id: "H5",
    title: "Competition vs absence",
    question:
      "On correct trials, is the stale candidate present and suppressed, or never formed?",
    whyItMatters:
      "Decides whether recovery is inhibition of a rival or prevention of a rival — different interventions follow.",
  },
];

export const ambitionTable: TableData = {
  headers: ["What exists", "What RC is trying to add"],
  rows: [
    [
      "Readable-but-unused state; lagged readability vs use",
      "Treat as baseline. Claim the causal site and the forecast on natural errors.",
    ],
    [
      "Code-reasoning lifecycle / re-injection rescue",
      "Go beyond rescue: gate → head mediation, cross-instrument tests, training.",
    ],
    [
      "RL teaches when / distillation teaches how; sparse RL subnetworks",
      "Instance on stale/dead/alias failures across SFT→DPO→RLVR at circuit and weight level.",
    ],
    [
      "Transcoders / attribution graphs on Qwen3-4B",
      "Use them on our exact failure cases to fill the feature-level hole (H4).",
    ],
  ],
};

export const howIWork = [
  "Question first, evidence design second, writing third — gates and freezes before spend.",
  "Labels from program execution, never from an LLM.",
  "Family-clustered intervals; report nulls and nuances (e.g. M1 beating M4).",
  "Instruments that separate rival explanations (donor triad, exec-status patches) before any product claim.",
];
