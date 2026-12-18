import type { Metadata } from "next";
import Link from "next/link";
import { Panel, Kicker } from "@/components/Section";
import { Reveal } from "@/components/Reveal";
import { DataTable } from "@/components/DataTable";
import {
  candidateGap,
  citationNote,
  claimsWeDoNotMake,
  overlapTable,
} from "@/data/priorWork";
import { ambitionTable } from "@/data/story";

export const metadata: Metadata = {
  title: "Prior work",
  description:
    "Where mechanistic interpretability and code-reasoning research already are, and the gap Computational Reasoning aims at.",
};

export default function PriorWorkPage() {
  return (
    <div>
      <Panel id="prior-hero" center>
        <div className="lattice" aria-hidden />
        <div className="relative z-[2]">
          <p className="brand-hero">Computational Reasoning</p>
          <Kicker>Prior work · for visitors</Kicker>
          <h1>The field already has pieces. RC is aimed at a specific join.</h1>
          <p className="lede">
            Readable-but-unused state, code-reasoning lifecycles, RL-vs-distillation
            stories, and transcoder tools all exist. What I am trying to add is a
            causal gate story that covers multiple surface failures and follows
            training stages — without claiming scooped baselines as novelty.
          </p>
          <div className="status-strip">{citationNote}</div>
        </div>
      </Panel>

      <Panel id="ambition-gap">
        <Reveal>
          <Kicker>What RC is trying to add</Kicker>
          <h2>Against what already exists</h2>
          <DataTable table={ambitionTable} />
        </Reveal>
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
          <h2>Claims I do not make</h2>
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
          <h2>Hypothesis, not established priority</h2>
          <p className="lede">{candidateGap}</p>
          <p className="caption">
            Read the active holes on{" "}
            <Link href="/ambition">Ambition</Link> and confirmed tables on{" "}
            <Link href="/findings">Findings</Link>.
          </p>
        </Reveal>
      </Panel>
    </div>
  );
}
