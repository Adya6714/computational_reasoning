import type { Metadata } from "next";
import { Panel, Kicker } from "@/components/Section";
import { Reveal } from "@/components/Reveal";
import { DataTable } from "@/components/DataTable";
import {
  actionClasses,
  decisionRubricPoints,
  eligibilityCriteria,
  factsAndConsequences,
  issueFamilies,
  matchedVariants,
  screeningTarget,
  splits,
  sweBenchProFacts,
  threeViews,
} from "@/data/benchmark";

export const metadata: Metadata = {
  title: "Benchmark",
  description:
    "SWE-Bench Pro facts, eligibility, issue families, three views, decision rubric, matched variants and splits.",
};

export default function BenchmarkPage() {
  return (
    <div>
      <Panel id="benchmark-hero" center>
        <div className="lattice" aria-hidden />
        <div className="relative z-[2]">
          <Kicker>Benchmark and data</Kicker>
          <h1>SWE-Bench Pro subset</h1>
          <p className="lede">
            Status: Proposed. Nothing here is frozen until the PI signs the benchmark
            subset in decisions/DECISIONS.md.
          </p>
        </div>
      </Panel>

      <Panel id="facts">
        <Reveal>
          <Kicker>Source benchmark</Kicker>
          <h2>Facts and consequences</h2>
          <p className="lede">
            Facts checked 3 Dec 2026 against the paper (arXiv 2509.16941) and the official
            repo README.
          </p>
          <ul className="mt-4 max-w-[68ch]">
            {sweBenchProFacts.map((f) => (
              <li key={f}>{f}</li>
            ))}
          </ul>
          <DataTable table={factsAndConsequences} />
        </Reveal>
      </Panel>

      <Panel id="eligibility">
        <Reveal>
          <Kicker>Eligibility</Kicker>
          <h2>Issue eligibility screen</h2>
          <p className="lede">
            An issue is eligible only if all hold. Record pass/fail for every criterion.
          </p>
          <ol className="mt-4 max-w-[68ch]">
            {eligibilityCriteria.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ol>
          <p className="mt-4 text-[0.92rem] text-[var(--muted)]">{screeningTarget}</p>
          <h3 className="mt-8">Issue families</h3>
          <DataTable table={issueFamilies} />
        </Reveal>
      </Panel>

      <Panel id="views">
        <Reveal>
          <Kicker>Three views</Kicker>
          <h2>Full episode, decision replay, executable excerpt</h2>
          <DataTable table={threeViews} />
        </Reveal>
      </Panel>

      <Panel id="rubric">
        <Reveal>
          <Kicker>Decision record</Kicker>
          <h2>Rubric and action classes</h2>
          <ol className="mt-4 max-w-[68ch]">
            {decisionRubricPoints.map((p) => (
              <li key={p}>{p}</li>
            ))}
          </ol>
          <DataTable table={actionClasses} />
        </Reveal>
      </Panel>

      <Panel id="variants">
        <Reveal>
          <Kicker>Matched variants</Kicker>
          <h2>Evidence variants per decision</h2>
          <DataTable table={matchedVariants} />
        </Reveal>
      </Panel>

      <Panel id="splits">
        <Reveal>
          <Kicker>Splits</Kicker>
          <h2>Split before variants</h2>
          <ul className="mt-4 max-w-[68ch]">
            {splits.map((s) => (
              <li key={s}>{s}</li>
            ))}
          </ul>
        </Reveal>
      </Panel>
    </div>
  );
}
