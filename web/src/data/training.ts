import type { Status, TableRow } from "./types";

export const bindVsShuf = {
  source: "Executable excerpts from dev families only.",
  exampleShape: [
    "[issue summary] [code excerpt incl. consumer implementation]",
    "[agent diagnosis: valid or stale] [tool observation: value, entity]",
    '[CUE: "observation concerns <entity/component>"]  # BIND: correct; SHUF: shuffled within matched cases',
    "[target: justified next action class + canonical action string]",
  ],
  rules: [
    "Programmatic generator over templates derived from real excerpts.",
    "Targets computed by executing the excerpt (oracle), never by an LLM.",
    "Code alone is sufficient to derive the target; the cue is auxiliary.",
    "Matched across arms: example count, token count, label distribution, cue frequency, corruption rate, valid/stale diagnosis mix.",
    "Shortcut audit before training: bag-of-tokens classifier on cue tokens alone must be at chance for the action class.",
    "Held-out evaluation: other families, renamed identifiers, unseen operator/binding combinations, balanced answers.",
  ],
};

export const supervisedProtocol: TableRow = {
  headers: ["Setting", "Proposal"],
  rows: [
    ["Base", "Qwen3.5-0.8B (seeds), 2B (one confirmatory pair if budget allows)"],
    ["Method", "LoRA (r 16 to 64) primary; full FT on 0.8B as robustness if cheap"],
    ["Seeds", "≥ 3 paired seeds per arm; seed controls init of LoRA weights and data order"],
    ["Data", "3 scales (e.g. 2k, 8k, 32k examples) on pilot; one frozen for confirm"],
    ["Loss", "next-token CE on target action tokens only"],
    ["Compute match", "identical steps, batch, LR schedule across arms"],
    ["Checkpoints", "save end of training + 3 intermediate points for E5"],
    ["Eval", "identical held-out prefixes for both arms; E4 behaviour, then E5A/E5B mechanism"],
  ],
};

export const optionalRl = {
  status: "Option" as Status,
  label: "Option, PI decision pending",
  purpose:
    "Test whether outcome-rewarded training produces selective updating differently from supervised cue training. Separate arm and separate claim.",
  elements: {
    headers: ["Element", "Definition"],
    rows: [
      [
        "Observation",
        "issue summary, code excerpt, history of tool calls and results",
      ],
      [
        "Actions",
        "tool calls: read_file, query_record(entity), inspect_queue(msg_id), run_test, edit(file, patch), submit",
      ],
      ["Transition", "deterministic excerpt execution"],
      [
        "Reward (diagnostic)",
        "+1 if action class ∈ justified set computed from env state (rubric as code over oracle), 0 otherwise",
      ],
      ["Reward (outcome)", "+1 if final edit passes excerpt tests"],
      ["Episode cap", "fixed steps; cost penalty per tool call (optional)"],
    ],
  } satisfies TableRow,
  arms: [
    "RL_OUTCOME: outcome reward only.",
    "RL_DIAG: diagnostic + outcome reward.",
    "Compare with BIND/SHUF on identical held-out items and the same E5 interventions.",
  ],
  notes: [
    "Algorithm: GRPO-style group-relative policy optimization with LoRA on 0.8B/2B.",
    "Budget fit is doubtful inside ₹2,800 together with SFT arms; PI decides whether RL replaces or follows SFT.",
    "Rewards are computed by code from the executable oracle; no LLM judge.",
  ],
};

export const repairLevers: TableRow = {
  headers: ["Lever", "Trigger", "Action", "Oracle-free?", "Cost"],
  rows: [
    [
      "L1 Readout-triggered recheck",
      "frozen E3A readout predicts PERSIST under relevant contradiction",
      'scaffold injects: "Before editing, check the affected dependency"',
      "yes",
      "one extra turn",
    ],
    [
      "L2 Readout-triggered steering",
      "same trigger",
      "add validated direction at the E2A site with fixed scale",
      "yes",
      "negligible",
    ],
    [
      "L3 Self-donor read repair (legacy RQ4-E2 idea)",
      "same trigger",
      "patch state from the model's own earlier position",
      "yes",
      "one forward",
    ],
  ],
};

export const matchedComparisons = [
  'Generic perturbation (random direction / generic "reconsider" prompt without trigger).',
  "Matched retry (resample next action).",
  "Reread (re-present visible history).",
  "Same-information verifier (a check that uses only visible history).",
];

export const repairOutcomes = [
  "Repairs: wrong → justified next action.",
  "Harm: justified → unjustified (clean-case harm), especially in IRR and clean episodes.",
  "Net improvement = repairs − harms; cost per net repair.",
  "Full-issue resolution change.",
];

export const fixApproaches: TableRow = {
  headers: ["Approach", "Where in design", "Status"],
  rows: [
    ["Inference-time scaffold recheck", "E6 L1", "conditional"],
    ["Activation steering / patching", "E6 L2/L3", "conditional"],
    ["Supervised cue training", "E4", "Paper 2 core"],
    ["Outcome-rewarded RL", "§3", "optional, PI decision"],
    [
      "Component-restricted LoRA, auxiliary objectives, grafting",
      "legacy RQ4-E4/E5/E8",
      "deferred",
    ],
  ],
};
