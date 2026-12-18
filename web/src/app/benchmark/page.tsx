import type { Metadata } from "next";
import { Panel, Kicker } from "@/components/Section";
import { Reveal } from "@/components/Reveal";
import { DataTable } from "@/components/DataTable";
import {
  actionClasses,
  anchorTable,
  benchmarkStatusLine,
  decisionRubricPoints,
  eligibilityCriteria,
  factorTable,
  factsAndConsequences,
  issueFamilies,
  oracleRivals,
  splitTable,
  staleStateFacts,
  sweBenchProFacts,
  threeViews,
  tierTable,
} from "@/data/benchmark";

export const metadata: Metadata = {
  title: "Benchmark",
  description:
    "StaleState-Py factors, oracle rivals, splits, tiers, and external anchors (REval, SWE-Bench Pro).",
};

export default function BenchmarkPage() {
  return (
    <div>
      <Panel id="benchmark-hero" center>
        <div className="lattice" aria-hidden />
        <div className="relative z-[2]">
          <p className="brand-hero">Computational Reasoning</p>
          <Kicker>Benchmark and data</Kicker>
          <h1>StaleState-Py</h1>
          <p className="lede">{benchmarkStatusLine}</p>
        </div>
      </Panel>

      <Panel id="facts">
        <Reveal>
          <Kicker>Primary benchmark</Kicker>
          <h2>Hard-by-default Python with competing state</h2>
          <ul className="mt-4 max-w-[68ch]">
            {staleStateFacts.map((f) => (
              <li key={f}>{f}</li>
            ))}
          </ul>
          <DataTable table={factsAndConsequences} />
        </Reveal>
      </Panel>

      <Panel id="factors">
        <Reveal>
          <Kicker>Design factors</Kicker>
          <h2>Varied independently, balanced within families</h2>
          <DataTable table={factorTable} />
        </Reveal>
      </Panel>

      <Panel id="oracle">
        <Reveal>
          <Kicker>Oracle</Kicker>
          <h2>Rival hypotheses, execution-computed</h2>
          <p className="lede">
            Every scored item must keep these predictions distinct. Collisions are
            rejected and logged per template.
          </p>
          <ul className="mt-4 max-w-[68ch] columns-1 sm:columns-2 gap-x-10">
            {oracleRivals.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
          <DataTable table={actionClasses} />
        </Reveal>
      </Panel>

      <Panel id="splits">
        <Reveal>
          <Kicker>Splits and tiers</Kicker>
          <h2>Family-disjoint pools</h2>
          <DataTable table={splitTable} />
          <DataTable table={tierTable} />
          <DataTable table={issueFamilies} />
        </Reveal>
      </Panel>

      <Panel id="eligibility">
        <Reveal>
          <Kicker>Eligibility</Kicker>
          <h2>What enters the scored set</h2>
          <ul className="mt-4 max-w-[68ch]">
            {eligibilityCriteria.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ul>
          <ul className="mt-4 max-w-[68ch] text-[0.92rem] text-[var(--muted)]">
            {decisionRubricPoints.map((p) => (
              <li key={p}>{p}</li>
            ))}
          </ul>
          <DataTable table={threeViews} />
        </Reveal>
      </Panel>

      <Panel id="anchors">
        <Reveal>
          <Kicker>External anchors</Kicker>
          <h2>Never used to choose sites or thresholds</h2>
          <DataTable table={anchorTable} />
          <p className="lede mt-6">SWE-Bench Pro context (anchor only):</p>
          <ul className="mt-2 max-w-[68ch] text-[0.92rem] text-[var(--muted)]">
            {sweBenchProFacts.map((f) => (
              <li key={f}>{f}</li>
            ))}
          </ul>
        </Reveal>
      </Panel>
    </div>
  );
}
