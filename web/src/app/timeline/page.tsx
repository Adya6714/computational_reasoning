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
          <p className="brand-hero">Computational Reasoning</p>
          <Kicker>Timeline, budget, risks</Kicker>
          <h1>Milestones and open decisions</h1>
          <p className="lede">
            Demo Day (18 Dec) shows the furthest gate passed — P1 SUPPORT on CPU —
            labelled honestly. Mechanistic G0/G1 awaits the first competent-model GPU
            session.
          </p>
        </div>
      </Panel>

      <Panel id="timeline">
        <Reveal>
          <Kicker>Timeline</Kicker>
          <h2>Design → P1 → GPU gates</h2>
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
