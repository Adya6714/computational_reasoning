export type Status =
  | "Fixed"
  | "Proposed"
  | "Infrastructure"
  | "Run"
  | "Observed"
  | "Option";

export type RQId = "RQ1" | "RQ2" | "RQ3" | "RQ4";

export type CampaignId = "A" | "B" | "C" | "Repair" | "Gate";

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
  stopGo?: boolean;
}

export interface TableRow {
  headers: string[];
  rows: string[][];
}
