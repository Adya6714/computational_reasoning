import type { Metadata } from "next";
import { Panel, Kicker } from "@/components/Section";
import { Reveal } from "@/components/Reveal";
import { StatusBadge } from "@/components/StatusBadge";
import { DataTable } from "@/components/DataTable";
import { DecisionPair } from "@/components/DecisionPair";
import {
  candidateDiscoveries,
  consumerTruthTable,
  defeaters,
  designStatusLine,
  exportExample,
  nonGoals,
  paperMap,
  programmeSummary,
  researchQuestions,
  threeFactors,
  unitOfStudy,
} from "@/data/rqs";

export const metadata: Metadata = {
  title: "Programme",
  description:
    "Fixed RQs, unit of study, candidate discoveries, defeaters, paper map and non-goals for Computational Reasoning.",
};

export default function ProgrammePage() {
  return (
    <div>
      <Panel id="programme-hero" center>
        <div className="lattice" aria-hidden />
        <div className="relative z-[2]">
          <p className="brand-hero">Computational Reasoning</p>
          <Kicker>Programme · mechanistic interpretability</Kicker>
          <h1>How I am attacking open questions in mech interp</h1>
          <p className="lede">{programmeSummary}</p>
          <div className="status-strip support">{designStatusLine}</div>
        </div>
      </Panel>

      <Panel id="rqs">
        <Reveal>
          <Kicker>Section 2</Kicker>
          <h2>Fixed research questions</h2>
          <p className="lede">Wording frozen [PI], 29 Nov 2026.</p>
        </Reveal>
        <div className="rq-grid mt-6">
          {researchQuestions.map((rq) => (
            <div key={rq.id} className="card static">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="tag">
                  {rq.id} · {rq.short}
                </span>
                <StatusBadge status={rq.status} note={rq.statusNote} />
              </div>
              <h3>{rq.wording}</h3>
              <p className="muted-sm">
                Served by {rq.servedBy}. {rq.contributes}.
              </p>
            </div>
          ))}
        </div>
        <DataTable
          table={{
            headers: ["RQ", "Served by", "What it contributes"],
            rows: researchQuestions.map((rq) => [
              rq.id,
              rq.servedBy,
              rq.contributes,
            ]),
          }}
          caption="How the design serves each RQ"
        />
      </Panel>

      <Panel id="unit">
        <Reveal>
          <Kicker>Section 3</Kicker>
          <h2>Unit of study</h2>
          <p className="lede">{unitOfStudy}</p>
          <DecisionPair
            setup={exportExample.setup}
            rel={exportExample.rel}
            irr={exportExample.irr}
            takeaway={exportExample.takeaway}
          />
          <h3 className="mt-8">Three independently variable factors</h3>
          <DataTable table={threeFactors} />
          <h3>Executable truth table for the consumer factor</h3>
          <DataTable table={consumerTruthTable} />
        </Reveal>
      </Panel>

      <Panel id="discoveries">
        <Reveal>
          <Kicker>Section 4</Kicker>
          <h2>Candidate discoveries</h2>
          <p className="lede">What success would look like. Hypotheses only.</p>
          <div className="mt-6 grid gap-3">
            {candidateDiscoveries.map((d) => (
              <div key={d.paper} className="card static">
                <div className="tag">{d.paper}</div>
                <p className="!mb-0 mt-2">{d.text}</p>
              </div>
            ))}
          </div>
        </Reveal>
      </Panel>

      <Panel id="defeaters">
        <Reveal>
          <Kicker>Section 5</Kicker>
          <h2>What would defeat each interpretation</h2>
          <DataTable table={defeaters} />
        </Reveal>
      </Panel>

      <Panel id="paper-map">
        <Reveal>
          <Kicker>Section 9</Kicker>
          <h2>Paper map</h2>
          <DataTable table={paperMap} />
        </Reveal>
      </Panel>

      <Panel id="non-goals">
        <Reveal>
          <Kicker>Section 10</Kicker>
          <h2>Programme-level non-goals</h2>
          <ul className="mt-4 max-w-[68ch]">
            {nonGoals.map((g) => (
              <li key={g}>{g}</li>
            ))}
          </ul>
        </Reveal>
      </Panel>
    </div>
  );
}
