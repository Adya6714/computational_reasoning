import type { Metadata } from "next";
import { Panel, Kicker } from "@/components/Section";
import { Reveal } from "@/components/Reveal";
import { DataTable } from "@/components/DataTable";
import {
  candidateGap,
  citationNote,
  claimsWeDoNotMake,
  overlapTable,
} from "@/data/priorWork";

export const metadata: Metadata = {
  title: "Prior work",
  description:
    "Nearest overlaps and claims Computational Reasoning must not make. Citations not re-verified in the last pass.",
};

export default function PriorWorkPage() {
  return (
    <div>
      <Panel id="prior-hero" center>
        <div className="lattice" aria-hidden />
        <div className="relative z-[2]">
          <Kicker>Prior work and novelty</Kicker>
          <h1>Overlaps and boundaries</h1>
          <div className="status-strip">{citationNote}</div>
        </div>
      </Panel>

      <Panel id="overlaps">
        <Reveal>
          <Kicker>Nearest overlaps</Kicker>
          <h2>What prior work already covers</h2>
          <DataTable table={overlapTable} />
        </Reveal>
      </Panel>

      <Panel id="non-claims">
        <Reveal>
          <Kicker>Boundaries</Kicker>
          <h2>Claims we do not make</h2>
          <ul className="mt-4 max-w-[68ch]">
            {claimsWeDoNotMake.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ul>
        </Reveal>
      </Panel>

      <Panel id="gap">
        <Reveal>
          <Kicker>Candidate gap</Kicker>
          <h2>Hypothesis, not established</h2>
          <p className="lede">{candidateGap}</p>
        </Reveal>
      </Panel>
    </div>
  );
}
