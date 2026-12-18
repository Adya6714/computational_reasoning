export type Status =
  | "Fixed"
  | "Proposed"
  | "Built"
  | "Confirmed"
  | "Support"
  | "Infrastructure"
  | "Run"
  | "Observed"
  | "Option"
  | "Not built";

export type RQId = "RQ1" | "RQ2" | "RQ3" | "RQ4";

export type CampaignId =
  | "Gate"
  | "Paper1"
  | "Paper2"
  | "P1"
  | "Lanes"
  | "Repr"
  | "Toy"
  | "Repair";

export interface Experiment {
  id: string;
  study: string;
  campaign: CampaignId;
  rqs: RQId[];
  title: string;
  question: string;
  hypothesis: string;
  design: string[];
  controls: string[];
  ablations: string[];
  estimand: string;
  decisionRule: string[];
  claimIfSupported: string;
  doesNotEstablish?: string;
  status: Status;
  statusNote?: string;
  stopGo?: boolean;
  resultSummary?: string;
}

export interface TableData {
  headers: string[];
  rows: string[][];
}

/** @deprecated Prefer TableData; kept for existing page imports. */
export type TableRow = TableData;
