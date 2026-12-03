import type { TableRow } from "./types";

export const buildOrder: TableRow = {
  headers: ["Step", "Build", "Acceptance test", "Compute"],
  rows: [
    [
      "1",
      "schema.py, config.py, JSONL io, hashing",
      "round-trip tests; config hash stable",
      "none",
    ],
    [
      "2",
      "data/swebp.py, splits.py, screen manifest",
      "split assigned before variants; leakage test fails on injected leak",
      "none",
    ],
    [
      "3",
      "env/excerpt_env.py + first hand-built excerpt (toy export bug)",
      "excerpt tests pass; oracle returns correct value/entity for both worker variants",
      "CPU",
    ],
    [
      "4",
      "grading/rubric.py with action classes",
      "equivalent commands map to same class (≥ 10 paraphrase cases)",
      "none",
    ],
    [
      "5",
      "agent/scaffold.py, client.py, trajectory.py against excerpt env with a tiny model",
      "full episode logged with token IDs; resumable from any step",
      "CPU/Colab",
    ],
    [
      "6",
      "model/load.py, hooks.py",
      "G2, G5, G6 on Qwen3.5-0.8B/2B",
      "Colab/L4",
    ],
    [
      "7",
      "model/replay.py, score.py",
      "G7, G9 on 2B",
      "Colab/L4",
    ],
    [
      "8",
      "interp/patching.py, readouts.py",
      "G10; V0 known-route agents recovered blind",
      "Colab/L4",
    ],
    [
      "9",
      "env/docker_env.py on one SWE-Bench Pro issue",
      "container runs failing test; oracle script reproduces runtime value",
      "x86 CPU host",
    ],
    [
      "10",
      "End-to-end smoke (S1)",
      "all artefacts present; report generated",
      "GPU, ≈ ₹150",
    ],
    [
      "11",
      "analysis/stats.py, waterfall.py, figures",
      "stats on simulated data recover planted effect; null gives nominal coverage",
      "none",
    ],
    [
      "12",
      "Campaign A pipeline config",
      "dry run on dev issues",
      "GPU (pilot)",
    ],
    [
      "13",
      "Campaign B, C, E6 code",
      "only after E2A GO",
      "later",
    ],
  ],
};

export const smokeS0 = {
  title: "S0 · Local smoke",
  cost: "₹0, CPU / Colab T4",
  model: "Qwen3.5-0.8B or 2B. Env: excerpt env only (no Docker).",
  steps: [
    "Build the toy export excerpt (save → enqueue snapshot → worker read; two worker variants).",
    "Run oracle: confirm executable outputs match the truth table (docs/00 §3).",
    "Run 3 episodes with the tiny model through the scaffold. Log token IDs.",
    "Construct REL/IRR replays from one episode.",
    "Run G2, G3, G5, G6, G7, G9, G10.",
    "Run one E2A pair with all controls. Effects will be noise; check only that every number is produced and that self patch ≈ 0, null patch = 0.",
    "Run V0 rule-based agents through the scorer.",
    "Generate the run report (markdown) automatically.",
  ],
  pass: "Every artefact exists, every listed G-test passes, report renders.",
  note: "Smoke runs answer: does the pipeline work end to end? They produce no scientific evidence and are never reported as results.",
};

export const smokeS1 = {
  title: "S1 · GPU smoke on one real issue",
  cost: "≈ ₹100 to ₹200",
  model:
    "Primary candidate (Qwen3.5-9B on A100-40GB). Env: one verified SWE-Bench Pro issue in Docker.",
  steps: [
    "Launch env host; build the issue image; run oracle.",
    "Serve model with vLLM; log kernel path.",
    "Run 2 full episodes (thinking on), capped at N steps and M tokens.",
    "Teacher-force both episodes in HF; check G7 on real agent traces.",
    "Build one REL/IRR pair from the verified decision point; capture; run E2A controls.",
    "Copy artefacts off the instance; release instance.",
  ],
  pass: "Env works, episodes complete, replay fidelity holds on real traces, full pipeline produces a report. Record GPU seconds, memory, storage, ₹ per episode.",
  stopRules:
    "If install/load takes > 1 hour, stop and debug locally. If G7 fails, fix once, else fallback model.",
};

export const pilotP1 = {
  title: "P1 · Feasibility measurements (7 to 10 Dec)",
  table: {
    headers: ["Measurement", "How", "Why"],
    rows: [
      [
        "Clean action competence",
        "On clean excerpts with unambiguous evidence, % of decisions where the model picks a justified class",
        "If near chance, the model cannot be studied on this task",
      ],
      [
        "Natural wrong-diagnosis rate",
        "Full episodes on 5 to 10 dev issues; count oracle-contradicted self-generated diagnoses",
        "Sets E3A yield",
      ],
      [
        "Scorable next-decision rate",
        "Of those, % with a visible diagnostic observation followed by a scorable action",
        "Sets E3A yield",
      ],
      ["Cost per attempt", "GPU s, env s, ₹", "Cost model"],
      ["Storage per event", "bytes per capture", "Storage plan"],
      [
        "Exclusions",
        "every excluded episode/decision with reason",
        "Denominator waterfall",
      ],
    ],
  } satisfies TableRow,
  output:
    "Projected cost of the required event count using the conservative yield. Compare with the Paper 1 allocation.",
};

export const pilotP2 = {
  title: "P2 · Controlled E1/E2A pilot (11 to 15 Dec)",
  points: [
    "4 to 8 dev issues (or excerpts), each with matched REL/IRR/REL_FLIP/NULL variants.",
    "Freeze candidate sites and donors on half; evaluate on the other half (still dev).",
    "Run all E2A conditions.",
    "Demo figure: per-condition Effect (targeted, reverse, self, irrelevant-entity, random) with issue-clustered CIs and denominators.",
  ],
};

export const readingGuide: TableRow = {
  headers: ["Pattern", "Reading", "Action"],
  rows: [
    [
      "Targeted ≫ controls, reverse flips sign, free generation agrees",
      "Encouraging signal",
      "Freeze τ, proceed to confirm E2A",
    ],
    [
      "Targeted ≈ random",
      "Generic push; instrument or site wrong",
      "Debug with V0; try other sites once; else stop mechanism claim",
    ],
    [
      "Effect only in forced-choice scoring, not free generation",
      "Scoring artefact risk",
      "Narrow; investigate shortlist",
    ],
    ["Effect only on excerpts", "Boundary", "Narrow to excerpt-level claim"],
    [
      "CIs too wide to tell",
      "Underpowered",
      "Report inconclusive; compute required N from pilot variance",
    ],
    [
      "Clean competence near chance",
      "Model too weak",
      "Move to stronger candidate or narrow to excerpts",
    ],
  ],
};

export const scalingLadder: TableRow = {
  headers: ["Rung", "Gate to enter", "Scope"],
  rows: [
    ["S0 local smoke", "none", "toy excerpt, tiny model"],
    ["S1 GPU smoke", "S0 pass + spend approval", "1 real issue, primary candidate"],
    ["P1 feasibility", "S1 pass", "5 to 10 dev issues"],
    [
      "P2 E1/E2A pilot",
      "P1 shows competence and plausible yield",
      "4 to 8 dev issues",
    ],
    ["Confirm E2A", "τ and N frozen", "confirm issues, run once"],
    ["Campaign B", "E2A GO", "natural corpus on held-out issues"],
    ["Replication / frontier", "E3A result", "independent family, API"],
    ["Campaign C", "seed-level precision fits ₹2,800", "Paper 2 pilot"],
    ["E6", "Paper 1 identifies a lever", "repair evaluation"],
  ],
};

export const planPrinciples = [
  "Smoke runs and signal pilot are never mixed. Smoke produces no scientific evidence.",
  "Signal pilot informs whether to scale, narrow or stop. It is not confirmatory.",
  "Never skip a rung. Never run confirm issues during smoke or pilot.",
];
