import type { TableRow } from "./types";

export const modelRoles: TableRow = {
  headers: ["Role", "Proposed model", "Why", "Status"],
  rows: [
    [
      "Debug / smoke",
      "Qwen3.5-0.8B or 2B",
      "Same Qwen3_5 class as 9B/27B; runs on Colab/L4",
      "Proposed",
    ],
    [
      "Agentic primary, candidate A",
      "Qwen3.5-9B (thinking) + 9B-Base",
      "One A100-40GB; enable_thinking; Qwen-Scope Base SAEs",
      "Proposed, competence unmeasured",
    ],
    [
      "Agentic primary, candidate B",
      "Qwen3.5-27B or Qwen3.8-27B",
      "Likely stronger agent; A100-80GB; costlier",
      "Proposed, use only if 9B competence fails",
    ],
    [
      "Pre-registered fallback",
      "Qwen3-8B",
      "Plain GQA transformer, best tooling",
      "If hybrid tooling fails the gate",
    ],
    [
      "Independent family (E3B replication)",
      "Olmo 3 7B Think",
      "Different family, fully open, MHA; per-stage post-training checkpoints",
      "Proposed; may be too weak as an agent",
    ],
    [
      "Paper 2 training base",
      "Qwen3.5-0.8B / 2B (LoRA or full FT)",
      "Many paired seeds affordable",
      "Proposed",
    ],
    [
      "Behavioural frontier comparison",
      "Closed frontier API (exact model/version/date recorded); optionally open frontier via API",
      "Behavioural generalization only, same visible prefixes and tools",
      "If affordable",
    ],
  ],
};

export const compatibilityGates: TableRow = {
  headers: ["#", "Test", "Pass criterion"],
  rows: [
    [
      "G1",
      "Environment and kernel path",
      "Versions logged; fast GDN path confirmed or slow path logged and accepted",
    ],
    ["G2", "Load", "No missing/unexpected keys; peak memory recorded"],
    [
      "G3",
      "Tokenizer and template",
      "Tool-call format parses; think boundaries located; identifiers in our variants tokenize to matched lengths",
    ],
    [
      "G4",
      "Numerical parity",
      "HF forward vs raw hook run: max abs logit diff < 1e-2 (BF16); identical greedy tokens vs vLLM on 10 prefixes",
    ],
    ["G5", "Capture", "hidden_states[L+1] equals hook output at layer L"],
    [
      "G6",
      "Identity patch",
      "Patching own cached activation leaves logits unchanged within G4 tolerance",
    ],
    [
      "G7",
      "Replay fidelity",
      "Teacher-forced replay of a generated agent trajectory: top-1 agreement > 99%, no drift with position; batch 1 vs 8 with left padding agree",
    ],
    [
      "G8",
      "Hooks during generation",
      "Residual patch at an earlier position changes later free generation as expected",
    ],
    [
      "G9",
      "Action scoring",
      "Sum log-prob of a full tool-call string equals sum of per-token log-probs from a separate forward",
    ],
    [
      "G10",
      "Null patch",
      "Null and self patches give zero effect on target-vs-rival log-odds",
    ],
  ],
};

export const servingArchitecture = {
  nodes: [
    "x86 env host: Docker, SWE-Bench Pro images",
    "agent scaffold",
    "GPU host: vLLM for generation",
    "GPU host: HF + hooks for capture/patch",
  ],
  notes: [
    "Generation (episodes, resampled continuations): vLLM, BF16, recorded seed and sampling params.",
    "Capture and interventions: Hugging Face model with plain PyTorch hooks (ground truth). nnsight or TransformerLens only as cross-checks.",
    "Every generated episode is re-scored by teacher forcing in HF before any analysis (replay fidelity check, G7).",
    "If JarvisLabs instances cannot run Docker, run envs on a separate x86 CPU machine and call the GPU host over HTTP. Verify on day 1 [OPEN].",
  ],
};

export const costModelFormula = `Cost = (required eligible events × cost per attempted episode / conservative eligible-event rate)
       + fixed intervention cost + replication cost + storage`;

export const costModelNotes = [
  "Eligible-event rate = scorable decisions after a verified wrong diagnosis ÷ attempted episodes. Measured on dev issues in feasibility. Use the lower bound of a 90% interval, not the point estimate.",
  "Cost per attempt = GPU seconds per episode × ₹/s, plus env host time.",
  "Storage: selective capture is required. Example from docs: 1,000 events × 4 positions × 8 layers × 4,096 × 2 B ≈ 262 MB.",
  "If the projected cost of the required event count exceeds the Paper 1 allocation, narrow the claim rather than lowering precision silently.",
];

export const budgetTable: TableRow = {
  headers: ["Bucket", "Ceiling"],
  rows: [
    ["Feasibility (gate, yield, pilot)", "₹800"],
    ["Paper 1 incl. replication", "₹4,800"],
    ["Paper 2 pilot", "₹2,800"],
    ["Repair (E6)", "₹600"],
    ["Reserve", "₹1,000"],
    ["Total", "₹10,000"],
  ],
};

export const selectionCriteria = [
  "Hookable: full residual, attention and MLP access; identity patch passes; replay fidelity passes.",
  "Competent enough: issues meaningful tool calls on clean excerpts; produces a non-trivial rate of verified wrong diagnoses followed by diagnostic evidence.",
  "Affordable: BF16 on one GPU within the ₹10,000 envelope.",
  "Same-weights mode control: thinking on/off toggle preferred.",
  "Pinned: exact HF revision, tokenizer revision, chat template hash recorded.",
];

export const modelCaveat =
  "Background: the 25 Nov 2026 model selection report chose models for short arithmetic/program chains. Agentic competence on SWE-Bench Pro was not assessed there. Treat every capability claim as unmeasured until the feasibility stage records it.";
