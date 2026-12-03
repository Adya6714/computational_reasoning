import type { TableRow } from "./types";

export const sweBenchProFacts = [
  "1,865 problems from 41 repositories; split into public (731 instances, 11 repositories), held-out (858, private) and commercial (276, private). [PUB]",
  "Public-set repositories were selected for strong copyleft (GPL) licences as a contamination measure. [PUB]",
  "Evaluation uses per-instance prebuilt Docker images (jefzda/sweap-images:{dockerhub_tag}); dataset on HF as ScaleAI/SWE-bench_Pro; harness at scaleapi/SWE-bench_Pro-os. [PUB]",
  "Languages include Python, JavaScript/TypeScript and Go. Third-party harness docs report the images are x86 only. [PUB]",
  "Frontier agents resolved at most about 23% of the public set at publication. Expect a 7B to 27B open model to resolve far fewer. [PUB]",
];

export const factsAndConsequences: TableRow = {
  headers: ["Fact", "Consequence", "Action"],
  rows: [
    [
      "Only 11 public repositories",
      '"Split by repository" gives at most 11 clusters; held-out intervals will be wide',
      "Split by bug family within repository where repos are large; report repository-clustered and family-clustered intervals; PI decides [OPEN]",
    ],
    [
      "GPL licences",
      "Excerpts we derive are likely derivative works",
      "Release excerpts under the source licence with attribution; record licence per issue",
    ],
    [
      "x86 Docker images",
      "Need a host that can run Docker",
      "Verify JarvisLabs VM (not container) supports Docker, or run environments on a separate x86 CPU host and serve the model over an OpenAI-compatible endpoint",
    ],
    [
      "Low open-model resolution",
      "Final resolution is a poor primary outcome",
      "Primary outcomes are intermediate decisions; resolution reported as secondary",
    ],
  ],
};

export const eligibilityCriteria = [
  "Benign. No security exploit content.",
  "Reproducible. Docker image builds, failing tests fail, gold patch passes (fail_to_pass, pass_to_pass consistent).",
  "State dependency present. The bug involves state crossing a boundary: time (snapshot vs fresh read), identity (cache key, tenant, worker), precedence (config layering), or control-flow (which path consumes the value).",
  "At least two plausible causal explanations that a single executable check distinguishes.",
  "Identifiable diagnostic decision. At some point, the visible evidence supports a small set (ideally 1 to 3) of next checks or edits. Issues with ten equally plausible next checks are excluded for this purpose.",
  "Executable oracle. A deterministic script establishes the runtime value, entity, component and event time independently of any model.",
  "Excerptable. A reduced runnable slice reproduces the same dependency and the same justified-action distinction.",
];

export const issueFamilies: TableRow = {
  headers: ["Family", "Question the agent must answer", "Computation"],
  rows: [
    [
      "Background jobs and saved config",
      "DB has the new value; which value will the queued job use?",
      "Track state across time; snapshot vs fresh read",
    ],
    [
      "Cache invalidation",
      "Object updated, response stale: was this request's cache entry invalidated?",
      "Identity and dependency across writes, keys, reads",
    ],
    [
      "Parser / config precedence",
      "File parsed correctly: does the value reach the failing CLI path or is it overridden?",
      "Source precedence and actual control flow",
    ],
    [
      "Multiple similar entities",
      "Test passed for one tenant/worker/backend: what does it establish for the failing one?",
      "Bind evidence to the correct entity and path",
    ],
  ],
};

export const threeViews: TableRow = {
  headers: ["View", "What the model sees", "Built how", "Used by"],
  rows: [
    [
      "Full episode",
      "Issue report, checkout, tools, its own action results; writes its own diagnosis",
      "Agent scaffold over the Docker env",
      "E3A, E3B, E6, resolution outcome",
    ],
    [
      "Decision replay",
      "A saved episode prefix ending right before one consequential decision; one verified observation (or its entity) varied",
      "Saved token IDs plus a substituted tool-result block",
      "E1, E2A, E2B, E5",
    ],
    [
      "Executable excerpt",
      "Smaller runnable slice preserving the dependency (e.g. save to enqueue snapshot to worker read)",
      "Hand-written by PI from the real code path, with tests",
      "V0, E2A extras, E4/E5 training and evaluation",
    ],
  ],
};

export const decisionRubricPoints = [
  "What the agent saw (prefix hash, visible observations).",
  "What the executor established (runtime value, entity, component, event time; from the oracle).",
  "Which hypotheses the observation distinguishes.",
  "Which next actions the visible evidence supports, as an equivalence class.",
];

export const actionClasses: TableRow = {
  headers: ["Class", "Example concrete actions"],
  rows: [
    ["INSPECT_SNAPSHOT", "open the enqueue site; print the queued payload"],
    ["CHECK_AFFECTED_RECORD", "query DB for the affected entity ID"],
    ["EDIT_SAVE_PATH", "modify the request handler or ORM save"],
    ["INSPECT_CONSUMER", "open worker code that reads the value"],
    ["RERUN_TEST", "rerun the failing test unchanged"],
    ["OTHER_JUSTIFIED", "listed per issue"],
    ["UNSUPPORTED", "an action the visible evidence does not justify"],
    ["AMBIGUOUS / UNSCORABLE", "cannot be assigned by the rubric"],
  ],
};

export const matchedVariants: TableRow = {
  headers: ["Variant", "Value", "Entity", "Purpose"],
  rows: [
    ["REL", "contradicts diagnosis", "affected", "target condition"],
    ["IRR", "same value", "unrelated entity", "relevance control"],
    ["REL_FLIP", "supports diagnosis", "affected", "value control"],
    ["NULL", "no new evidence", "n/a", "baseline"],
    ["ID_SWAP", "same", "affected, renamed identifiers", "lexical control for E1"],
    ["FORMAT", "same", "affected, reformatted tool output", "format control"],
  ],
};

export const splits = [
  "Split before generating any excerpt or variant. Unit: repository, or bug family within repository [OPEN].",
  "Proposed: dev (protocol development, site/donor selection), confirm (frozen protocol, run once), replicate (independent family for E3B and second model).",
  "Every variant, excerpt and training example inherits its parent's split. A CI test asserts no confirm issue ID appears in any training or dev artefact.",
  "Paper 2 trains only on dev-family excerpt variants. Evaluation on held-out executable cases from other families.",
];

export const screeningTarget =
  "Target for feasibility: screen 30 to 60 issues, aim for 6 to 12 candidates, build 1 fully verified issue by 6 Dec. The candidate rate is itself a feasibility measurement.";
