import type { TableData } from "./types";

export const buildOrder: TableData = {
  headers: ["Step", "Build", "Acceptance test", "Compute"],
  rows: [
    [
      "1",
      "rc gen items — triad store (train/dev; test sealed)",
      "Oracle rivals distinct; token alignment; family splits",
      "CPU",
    ],
    [
      "2",
      "rc gen e0-items — balanced single items (+ optional pairs)",
      "Note mix and distractor balance on design targets",
      "CPU",
    ],
    [
      "3",
      "rc gen export-frontier — stage-0 prompts + answer key",
      "No API; key separate from prompts",
      "CPU",
    ],
    [
      "4",
      "make rehearse — Qwen3-0.6B E0→E5(+repr dry)",
      "Stop on first failure; dress rehearsal green",
      "Local / Colab",
    ],
    [
      "5",
      "rc gate freeze / ledger — PI freeze before spend",
      "requires_freeze / G0 signed",
      "none",
    ],
    [
      "6",
      "scripts/gpu_e0_session.sh — Qwen3-4B E0 smoke + round 1",
      "G0 competence packet",
      "GPU",
    ],
    [
      "7",
      "rc e1 probes → rc e2 sweep|localize|write-sites|test",
      "Sites frozen on dev; G1 triad on sealed test",
      "GPU",
    ],
    [
      "8",
      "rc gen e4-items → rc e4 train (33-run cue-LoRA)",
      "Clean competence per arm; recovery gain seed-stable",
      "GPU · PI spend",
    ],
    [
      "9",
      "rc e5 attrib / rc analyse arms · lanes A–D · repr",
      "Toy planted-fix first; then real attribution",
      "GPU / CPU mix",
    ],
    [
      "P1",
      "research/p1 CPU confirmatory (Panel A)",
      "Primary estimand SUPPORT; integrity lock",
      "CPU · done",
    ],
  ],
};

export const smokeRuns = {
  title: "Smoke and rehearsal",
  rows: [
    {
      name: "Local rehearsal",
      detail: "make rehearse on Qwen3-0.6B — E0→E5(+repr dry), stop on first failure.",
      status: "Built",
    },
    {
      name: "GPU E0 session",
      detail: "scripts/gpu_e0_session.sh — stage 0 rehearse, then Qwen3-4B E0 smoke + full round 1.",
      status: "Built; not run",
    },
    {
      name: "P1 confirmatory",
      detail: "Panel A production archive; frozen predictors; SUPPORT on M3−M4.",
      status: "Support",
    },
  ],
} as const;

export const readingGuide: TableData = {
  headers: ["If you want…", "Read"],
  rows: [
    ["What is confirmed today", "/findings"],
    ["Fixed RQs and paper map", "/programme"],
    ["Generator and oracle", "/benchmark"],
    ["Experiment cards and statuses", "/experiments"],
    ["Design source of truth", "docs/design_v1.1.md + addendum"],
    ["P1 protocol", "prereg/p1_replication.md"],
  ],
};

export const scalingLadder: TableData = {
  headers: ["Rung", "Model", "Purpose"],
  rows: [
    ["0", "Qwen3-0.6B", "Dress rehearsal / plumbing"],
    ["1", "Qwen3-4B", "E0 smoke and first scientific runs"],
    ["2", "Stronger open instruct (TBD)", "Only after G0/G1 instrument works"],
    ["Dev", "Olmo stage checkpoints", "Lane D developmental (readability before use)"],
  ],
};

export const signalPilot = {
  source: "StaleState-Py dev families only until freeze.",
  goal: "Recover known triad pattern on held-out operators with advantage over strongest control.",
  stopRule: "If G1 fails controls, narrow to instrument report — do not invent a product claim.",
};
