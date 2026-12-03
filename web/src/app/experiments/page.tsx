"use client";

import { Panel, Kicker } from "@/components/Section";
import { Reveal } from "@/components/Reveal";
import { ExperimentCard } from "@/components/ExperimentCard";
import { CampaignDiagram } from "@/components/CampaignDiagram";
import { DataTable } from "@/components/DataTable";
import {
  e2aConditions,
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
          <Kicker>Experiments</Kicker>
          <h1>Six studies, nine experiments, three campaigns</h1>
          <p className="lede">
            Status: Proposed for every experiment. Thresholds marked τ are placeholders.
            Order: {experimentOrder}
          </p>
        </div>
      </Panel>

      <Panel id="flow">
        <Reveal>
          <Kicker>Campaign flow</Kicker>
          <h2>A gates B. C is parallel after calibration. Repair is conditional.</h2>
          <CampaignDiagram />
          <ul className="mt-4 max-w-[68ch] text-[0.92rem] text-[var(--muted)]">
            {notationNotes.map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
        </Reveal>
      </Panel>

      {experimentsByCampaign.map((group) => (
        <Panel key={group.id} id={`campaign-${group.id.toLowerCase()}`}>
          <Reveal>
            <Kicker>{group.title}</Kicker>
            <h2>{group.blurb}</h2>
            {group.id === "A" ? (
              <>
                <p className="lede">E2A required conditions:</p>
                <DataTable table={e2aConditions} />
              </>
            ) : null}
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
