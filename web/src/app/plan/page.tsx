import type { Metadata } from "next";
import { Panel, Kicker } from "@/components/Section";
import { Reveal } from "@/components/Reveal";
import { DataTable } from "@/components/DataTable";
import {
  buildOrder,
  pilotP1,
  pilotP2,
  planPrinciples,
  readingGuide,
  scalingLadder,
  smokeS0,
  smokeS1,
} from "@/data/plan";
import { Waterfall } from "@/components/Waterfall";

export const metadata: Metadata = {
  title: "Plan and runs",
  description:
    "Build order, smoke runs S0 and S1, signal pilot P1 and P2, reading guide and scaling ladder.",
};

export default function PlanPage() {
  return (
    <div>
      <Panel id="plan-hero" center>
        <div className="lattice" aria-hidden />
        <div className="relative z-[2]">
          <Kicker>Plan and runs</Kicker>
          <h1>Build order, smoke, pilot, then scale</h1>
          <ul className="mt-4 max-w-[68ch] text-[0.95rem] text-[var(--muted)]">
            {planPrinciples.map((p) => (
              <li key={p}>{p}</li>
            ))}
          </ul>
        </div>
      </Panel>

      <Panel id="build-order">
        <Reveal>
          <Kicker>Implementation · docs/04 §3</Kicker>
          <h2>Build order</h2>
          <DataTable table={buildOrder} />
        </Reveal>
      </Panel>

      <Panel id="s0">
        <Reveal>
          <Kicker>Smoke</Kicker>
          <h2>{smokeS0.title}</h2>
          <p className="lede">
            {smokeS0.cost}. {smokeS0.model}
          </p>
          <p className="text-[0.92rem] text-[var(--muted)]">{smokeS0.note}</p>
          <ol className="mt-4 max-w-[68ch]">
            {smokeS0.steps.map((s) => (
              <li key={s}>{s}</li>
            ))}
          </ol>
          <p className="mt-4">
            <strong>Pass:</strong> {smokeS0.pass}
          </p>
        </Reveal>
      </Panel>

      <Panel id="s1">
        <Reveal>
          <Kicker>Smoke</Kicker>
          <h2>{smokeS1.title}</h2>
          <p className="lede">
            {smokeS1.cost}. {smokeS1.model}
          </p>
          <ol className="mt-4 max-w-[68ch]">
            {smokeS1.steps.map((s) => (
              <li key={s}>{s}</li>
            ))}
          </ol>
          <p className="mt-4">
            <strong>Pass:</strong> {smokeS1.pass}
          </p>
          <p className="text-[0.92rem] text-[var(--muted)]">
            <strong>Stop rules:</strong> {smokeS1.stopRules}
          </p>
        </Reveal>
      </Panel>

      <Panel id="p1">
        <Reveal>
          <Kicker>Signal pilot</Kicker>
          <h2>{pilotP1.title}</h2>
          <DataTable table={pilotP1.table} />
          <p className="text-[0.92rem]">{pilotP1.output}</p>
        </Reveal>
      </Panel>

      <Panel id="p2">
        <Reveal>
          <Kicker>Signal pilot</Kicker>
          <h2>{pilotP2.title}</h2>
          <ul className="mt-4 max-w-[68ch]">
            {pilotP2.points.map((p) => (
              <li key={p}>{p}</li>
            ))}
          </ul>
          <h3 className="mt-8">Reading guide</h3>
          <DataTable table={readingGuide} />
        </Reveal>
      </Panel>

      <Panel id="ladder">
        <Reveal>
          <Kicker>Scaling</Kicker>
          <h2>Scaling ladder</h2>
          <DataTable table={scalingLadder} />
        </Reveal>
      </Panel>

      <Panel id="waterfall">
        <Reveal>
          <Kicker>Denominator</Kicker>
          <h2>Waterfall (labels only)</h2>
          <p className="lede">
            Mandatory in every results table once runs exist. No numbers yet.
          </p>
          <Waterfall />
        </Reveal>
      </Panel>
    </div>
  );
}
