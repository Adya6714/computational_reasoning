import type { Metadata } from "next";
import { Panel, Kicker } from "@/components/Section";
import { Reveal } from "@/components/Reveal";
import { DataTable } from "@/components/DataTable";
import {
  budgetGates,
  openPiDecisions,
  riskRegister,
  timelineTable,
} from "@/data/timeline";

export const metadata: Metadata = {
  title: "Timeline and decisions",
  description:
    "Timeline through 18 Dec and later phases, budget gates, risk register and open PI decisions.",
};

export default function TimelinePage() {
  return (
    <div>
      <Panel id="timeline-hero" center>
        <div className="lattice" aria-hidden />
        <div className="relative z-[2]">
          <Kicker>Timeline, budget, risks</Kicker>
          <h1>Milestones and open decisions</h1>
          <p className="lede">
            Dates through 18 Dec are proposed IST milestones for the Lossfunk residency
            demo. Later phases depend on measured feasibility.
          </p>
        </div>
      </Panel>

      <Panel id="timeline">
        <Reveal>
          <Kicker>Timeline</Kicker>
          <h2>3 Dec to submission</h2>
          <DataTable table={timelineTable} />
        </Reveal>
      </Panel>

      <Panel id="budget">
        <Reveal>
          <Kicker>Budget gates</Kicker>
          <h2>₹10,000 envelope</h2>
          <DataTable table={budgetGates} />
        </Reveal>
      </Panel>

      <Panel id="risks">
        <Reveal>
          <Kicker>Risks</Kicker>
          <h2>Risk register</h2>
          <DataTable table={riskRegister} />
        </Reveal>
      </Panel>

      <Panel id="decisions">
        <Reveal>
          <Kicker>Open decisions</Kicker>
          <h2>For the PI</h2>
          <DataTable table={openPiDecisions} />
        </Reveal>
      </Panel>
    </div>
  );
}
