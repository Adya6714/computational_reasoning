import type { Metadata } from "next";
import { Panel, Kicker } from "@/components/Section";
import { Reveal } from "@/components/Reveal";
import { DataTable } from "@/components/DataTable";
import {
  budgetTable,
  compatibilityGates,
  costModelFormula,
  costModelNotes,
  modelCaveat,
  modelRoles,
  selectionCriteria,
  servingArchitecture,
} from "@/data/models";

export const metadata: Metadata = {
  title: "Models and compute",
  description:
    "Model roles, compatibility gate G1 to G10, serving architecture, cost model and budget envelope.",
};

export default function ModelsPage() {
  return (
    <div>
      <Panel id="models-hero" center>
        <div className="lattice" aria-hidden />
        <div className="relative z-[2]">
          <Kicker>Models and compute</Kicker>
          <h1>Roles, gate, serving, cost</h1>
          <p className="lede">{modelCaveat}</p>
        </div>
      </Panel>

      <Panel id="criteria">
        <Reveal>
          <Kicker>Selection</Kicker>
          <h2>Criteria for the agentic primary</h2>
          <ol className="mt-4 max-w-[68ch]">
            {selectionCriteria.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ol>
        </Reveal>
      </Panel>

      <Panel id="roles">
        <Reveal>
          <Kicker>Roles</Kicker>
          <h2>Proposed model roles</h2>
          <DataTable table={modelRoles} />
        </Reveal>
      </Panel>

      <Panel id="gate">
        <Reveal>
          <Kicker>Compatibility gate</Kicker>
          <h2>G1 to G10</h2>
          <p className="lede">
            Run on 2B first, then on the chosen primary. Failure in G4, G6 or G7 after one
            documented fix attempt switches to the fallback.
          </p>
          <DataTable table={compatibilityGates} />
        </Reveal>
      </Panel>

      <Panel id="serving">
        <Reveal>
          <Kicker>Serving</Kicker>
          <h2>Architecture</h2>
          <div className="campaign-diagram" role="img" aria-label="Serving architecture">
            <div className="campaign-row">
              <div className="campaign-node">
                <span className="tag">Env</span>
                <strong>{servingArchitecture.nodes[0]}</strong>
              </div>
              <span className="campaign-arrow" aria-hidden>
                ↔
              </span>
              <div className="campaign-node">
                <span className="tag">Scaffold</span>
                <strong>{servingArchitecture.nodes[1]}</strong>
              </div>
            </div>
            <div className="campaign-row secondary">
              <div className="campaign-node">
                <span className="tag">Generation</span>
                <strong>{servingArchitecture.nodes[2]}</strong>
              </div>
              <div className="campaign-node">
                <span className="tag">Capture / patch</span>
                <strong>{servingArchitecture.nodes[3]}</strong>
              </div>
            </div>
          </div>
          <ul className="mt-4 max-w-[68ch]">
            {servingArchitecture.notes.map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
        </Reveal>
      </Panel>

      <Panel id="cost">
        <Reveal>
          <Kicker>Cost</Kicker>
          <h2>Cost model and budget</h2>
          <pre className="card static overflow-x-auto text-[0.85rem] whitespace-pre-wrap">
            {costModelFormula}
          </pre>
          <ul className="mt-4 max-w-[68ch]">
            {costModelNotes.map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
          <DataTable table={budgetTable} />
        </Reveal>
      </Panel>
    </div>
  );
}
