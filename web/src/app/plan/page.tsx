import type { Metadata } from "next";
import { Panel, Kicker } from "@/components/Section";
import { Reveal } from "@/components/Reveal";
import { DataTable } from "@/components/DataTable";
import { StatusBadge } from "@/components/StatusBadge";
import {
  buildOrder,
  readingGuide,
  scalingLadder,
  signalPilot,
  smokeRuns,
} from "@/data/plan";
import { Waterfall } from "@/components/Waterfall";
import type { Status } from "@/data/types";

export const metadata: Metadata = {
  title: "Plan and runs",
  description:
    "StaleState-Py build order, rehearsal/smoke, P1 confirmatory status, reading guide and scaling ladder.",
};

export default function PlanPage() {
  return (
    <div>
      <Panel id="plan-hero" center>
        <div className="lattice" aria-hidden />
        <div className="relative z-[2]">
          <p className="brand-hero">Computational Reasoning</p>
          <Kicker>Plan and runs</Kicker>
          <h1>Build the instrument, rehearse, then spend</h1>
          <p className="lede">
            Pipeline on <code>rc-v1.1</code> is built through E5. P1 CPU confirmatory
            is SUPPORT. Competent-model GPU G0/G1 not yet recorded.
          </p>
        </div>
      </Panel>

      <Panel id="build-order">
        <Reveal>
          <Kicker>Implementation</Kicker>
          <h2>Build order</h2>
          <DataTable table={buildOrder} />
        </Reveal>
      </Panel>

      <Panel id="smoke">
        <Reveal>
          <Kicker>Smoke and confirmatory</Kicker>
          <h2>Rehearsal, GPU E0, P1</h2>
          <div className="mt-4 grid gap-3">
            {smokeRuns.rows.map((row) => (
              <div key={row.name} className="card static">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="mt-0 mb-0">{row.name}</h3>
                  <StatusBadge status={row.status as Status} />
                </div>
                <p className="!mb-0 mt-2 text-[0.92rem] text-[var(--muted)]">
                  {row.detail}
                </p>
              </div>
            ))}
          </div>
        </Reveal>
      </Panel>

      <Panel id="signal">
        <Reveal>
          <Kicker>Signal rule</Kicker>
          <h2>What G1 must show</h2>
          <p className="lede">{signalPilot.goal}</p>
          <p className="text-[0.92rem] text-[var(--muted)]">{signalPilot.source}</p>
          <p className="text-[0.92rem]">
            <strong>Stop rule:</strong> {signalPilot.stopRule}
          </p>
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
            Mandatory in every results table once GPU runs exist. P1 tables live under{" "}
            <code>research/p1/outputs/</code>.
          </p>
          <Waterfall />
        </Reveal>
      </Panel>
    </div>
  );
}
