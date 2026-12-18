import type { Metadata } from "next";
import Link from "next/link";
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
  title: "Models",
  description:
    "Which models Computational Reasoning uses for mechanistic interpretability — and why Qwen3-4B is primary.",
};

export default function ModelsPage() {
  return (
    <div>
      <Panel id="models-hero" center>
        <div className="lattice" aria-hidden />
        <div className="relative z-[2]">
          <p className="brand-hero">Computational Reasoning</p>
          <Kicker>Models · for visitors</Kicker>
          <h1>Qwen3-4B is the main instrument. Olmo is the training lineage.</h1>
          <p className="lede">{modelCaveat}</p>
          <p className="caption">
            Explore the verified architecture in the{" "}
            <Link href="/atlas">Model Atlas</Link>.
          </p>
        </div>
      </Panel>

      <Panel id="criteria">
        <Reveal>
          <Kicker>How models are chosen</Kicker>
          <h2>Criteria</h2>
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
          <h2>What each model is for</h2>
          <DataTable table={modelRoles} />
        </Reveal>
      </Panel>

      <Panel id="gates">
        <Reveal>
          <Kicker>Engineering needs</Kicker>
          <h2>What the stack must support</h2>
          <DataTable table={compatibilityGates} />
          <p className="lede mt-6">{servingArchitecture}</p>
        </Reveal>
      </Panel>

      <Panel id="cost">
        <Reveal>
          <Kicker>Spend discipline</Kicker>
          <h2>Cost model</h2>
          <p className="lede">{costModelFormula}</p>
          <ul className="mt-4 max-w-[68ch] text-[0.92rem] text-[var(--muted)]">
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
