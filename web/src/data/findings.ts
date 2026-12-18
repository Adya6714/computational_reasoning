import type { TableData } from "./types";

export const findingsStatusLine =
  "P1 Panel A confirmatory analysis complete (CPU). Primary preregistered verdict: SUPPORT. Mechanistic E0–E5 GPU campaign not yet run.";

export const findingsLead =
  "Among genuinely DPO-correct DEAD generations on StaleState-Py, previous SFT assignment-following improves prediction of final assigned-value regression beyond DPO confidence and structural features.";

export interface Finding {
  id: string;
  title: string;
  verdict: "SUPPORT" | "Direction replicates" | "Nuance" | "Integrity";
  summary: string;
  detail: string[];
  statusNote: string;
}

export const headlineFindings: Finding[] = [
  {
    id: "p1-primary",
    title: "Checkpoint history improves relapse prediction",
    verdict: "SUPPORT",
    summary:
      "Preregistered estimand Brier(M3) − Brier(M4) is positive with a 95% family-clustered CI that excludes zero.",
    detail: [
      "Eligible cohort: 314 DPO-correct DEAD items across 249 independent families.",
      "M3 Brier (margin + structure) = 0.225; M4 Brier (+ SFT history) = 0.170.",
      "Absolute improvement 0.055 (24.6% relative); CI [0.025, 0.086]; 10,000 bootstrap replicates, seed 141228.",
      "Event: final generation returns the specific assigned incorrect value.",
    ],
    statusNote: "Panel A production · frozen predictors · no refit",
  },
  {
    id: "p1-behavioural",
    title: "SFT history predicts assigned-value recurrence",
    verdict: "Direction replicates",
    summary:
      "Historical risk difference of 81.8pp replicates in production at 57.6pp — direction holds; absolute magnitude is smaller.",
    detail: [
      "Historical (DPO-correct): followers 31/34 = 91.2% vs nonfollowers 6/64 = 9.4%; RD 81.8pp [69.2, 92.5].",
      "Production: followers 73/105 = 69.5% vs nonfollowers 25/209 = 12.0%; RD 57.6pp [47.9, 67.1].",
      "LIVE final assigned rate remains near ceiling (0.996, n=1000).",
    ],
    statusNote: "Behavioural secondary endpoint",
  },
  {
    id: "p1-nuance",
    title: "History alone can beat the combined model",
    verdict: "Nuance",
    summary:
      "On production, M1 (SFT history alone) Brier 0.150 beats M4 0.170 — combined features do not dominate history.",
    detail: [
      "Production Brier ranking: M1 0.150 · M4 0.170 · M2 0.210 · M0 0.219 · M3 0.225.",
      "Historical retrospective OOF: M1 0.088 · M4 0.101 · M2 0.201 · M3 0.212 · M0 0.243.",
      "All frozen predictors are reported; null and nuanced outcomes are retained.",
    ],
    statusNote: "Prespecified: report even if M1 wins",
  },
  {
    id: "p1-integrity",
    title: "Archive and prediction lock pass integrity checks",
    verdict: "Integrity",
    summary:
      "Dataset fingerprints, predictor fingerprint, and prediction-before-final lock all match. Scientific checksums OK.",
    detail: [
      "Production commit 3b47527 · frozen science d73f132.",
      "Predictor fingerprint a657b54d… match=True; eligible reconstruction equals lock (n=314).",
      "STATE/current_stage.txt SHA mismatch treated as operational, not generation corruption.",
    ],
    statusNote: "CPU confirmatory only · no GPU",
  },
];

export const primaryNumbers: TableData = {
  headers: ["Quantity", "Value"],
  rows: [
    ["Eligible DPO-correct DEAD", "314"],
    ["Independent families", "249"],
    ["M3 Brier (margin+structure)", "0.225"],
    ["M4 Brier (+SFT history)", "0.170"],
    ["Absolute improvement M3−M4", "0.055"],
    ["Relative improvement", "24.6%"],
    ["95% family-clustered CI", "[0.025, 0.086]"],
    ["Bootstrap / seed", "10,000 / 141228"],
    ["Preregistered verdict", "SUPPORT"],
  ],
};

export const predictorRanking: TableData = {
  headers: ["Model", "Features", "Production Brier", "Historical OOF"],
  rows: [
    ["M1", "SFT assignment-follow", "0.150", "0.088"],
    ["M4", "margin + structure + history", "0.170", "0.101"],
    ["M2", "raw DPO margin", "0.210", "0.201"],
    ["M0", "intercept / rate", "0.219", "0.243"],
    ["M3", "margin + structure", "0.225", "0.212"],
  ],
};

export const behaviouralReplication: TableData = {
  headers: ["Cohort", "Followers", "Nonfollowers", "Risk difference"],
  rows: [
    ["Historical", "31/34 = 91.2%", "6/64 = 9.4%", "81.8pp [69.2, 92.5]"],
    ["Production", "73/105 = 69.5%", "25/209 = 12.0%", "57.6pp [47.9, 67.1]"],
  ],
};

export const relatedCpuWork = [
  {
    title: "Persistence control",
    blurb:
      "Value-specific assigned recurrence remains large among DPO-correct prior-followers. Other-error control is underpowered in the primary conditioning set.",
    path: "research/p1/outputs/persistence/",
  },
  {
    title: "Stale-note transfer",
    blurb:
      "Retrospective transfer analyses show positive RDs, but family overlap remains — not claimed as independent replication.",
    path: "research/p1/outputs/stale_transfer/",
  },
  {
    title: "Relapse timing",
    blurb:
      "Strict 34 first-relapse counts verified; most first relapses land at S300–S825. Associations with margin/tier/length are exploratory.",
    path: "research/p1/outputs/relapse_timing/",
  },
];

export const whatIsNotYetClaimed = [
  "No competent-model GPU result for E0–E5 (probes, interchange triad, cue-LoRA, attribution).",
  "P1 SUPPORT is about predictive value of checkpoint history for assigned-value regression — not a causal mechanism claim about a layer or circuit.",
  "Panel B (harder distractor shift) and optional DEV sensitivity panel are separate evaluations.",
  "Stale-note transfer is not independent replication while family overlap remains.",
];
