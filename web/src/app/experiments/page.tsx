"use client";

import { Panel, Kicker } from "@/components/Section";
import { Reveal } from "@/components/Reveal";
import { ExperimentCard } from "@/components/ExperimentCard";
import { DataTable } from "@/components/DataTable";
import {
  e2Conditions,
  experimentOrder,
  experiments,
  experimentsByCampaign,
  notationNotes,
} from "@/data/experiments";

export default function ExperimentsPage() {
  return (
    <div>
      <Panel id="experiments-hero" center>
        <div className="lattice" aria-hidden />
        <div className="relative z-[2]">
          <p className="brand-hero">Computational Reasoning</p>
          <Kicker>Experiments</Kicker>
          <h1>StaleState-Py campaign map</h1>
          <p className="lede">
            Pipeline built through E5; P1 CPU confirmatory is SUPPORT. Order:{" "}
            {experimentOrder}
          </p>
        </div>
      </Panel>

      <Panel id="flow">
        <Reveal>
          <Kicker>Notation</Kicker>
          <h2>Oracle rivals, triad, gates.</h2>
          <ul className="mt-4 max-w-[68ch] text-[0.92rem] text-[var(--muted)]">
            {notationNotes.map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
          <div className="mt-6">
            <DataTable table={e2Conditions} />
          </div>
        </Reveal>
      </Panel>

      {experimentsByCampaign.map((group) => (
        <Panel key={group.id} id={`campaign-${group.id.toLowerCase()}`}>
          <Reveal>
            <Kicker>{group.title}</Kicker>
            <h2>{group.blurb}</h2>
            <div className="mt-6 grid gap-3">
              {group.ids.map((id) => {
                const exp = experiments.find((e) => e.id === id);
                if (!exp) return null;
                return <ExperimentCard key={id} experiment={exp} />;
              })}
            </div>
          </Reveal>
        </Panel>
      ))}
    </div>
  );
}
