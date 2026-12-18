"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { Panel, Kicker } from "@/components/Section";
import { Reveal, Stagger, StaggerItem } from "@/components/Reveal";
import { StatusBadge } from "@/components/StatusBadge";
import { DecisionPair } from "@/components/DecisionPair";
import { DataTable } from "@/components/DataTable";
import {
  campaignOverview,
  designStatusLine,
  exportExample,
  programmeSummary,
  researchQuestions,
} from "@/data/rqs";
import { findingsLead, headlineFindings } from "@/data/findings";

const sectionLinks = [
  { href: "/findings", title: "Findings", blurb: "P1 SUPPORT and what is not yet claimed." },
  { href: "/programme", title: "Programme", blurb: "RQs, unit of study, discoveries, defeaters, paper map." },
  { href: "/benchmark", title: "Benchmark", blurb: "StaleState-Py factors, oracle, splits, anchors." },
  { href: "/experiments", title: "Experiments", blurb: "E0–E6, P1, lanes, representation probes, toy track." },
  { href: "/plan", title: "Plan and runs", blurb: "Build order, smoke runs, signal pilot, scaling ladder." },
  { href: "/models", title: "Models and compute", blurb: "Roles, compatibility gate, serving, cost model." },
  { href: "/training", title: "Training and repair", blurb: "BIND vs SHUF, optional RL, repair levers." },
  { href: "/timeline", title: "Timeline", blurb: "Milestones, budget gates, risks, open PI decisions." },
  { href: "/prior-work", title: "Prior work", blurb: "Overlaps and claims we do not make." },
  { href: "/atlas", title: "Model Atlas", blurb: "Demonstration instrument for architecture exploration." },
];

export default function HomePage() {
  const primary = headlineFindings[0];

  return (
    <div>
      <Panel id="overview" center className="!justify-center overflow-hidden">
        <div className="lattice" aria-hidden />
        <motion.div
          className="ambient"
          style={{
            width: 360,
            height: 360,
            top: "8%",
            right: "4%",
            background: "var(--mint)",
            opacity: 0.22,
          }}
          animate={{ x: [0, 16, 0], y: [0, 10, 0] }}
          transition={{ duration: 15, repeat: Infinity, ease: "easeInOut" }}
        />
        <motion.div
          className="ambient"
          style={{
            width: 240,
            height: 240,
            bottom: "14%",
            left: "3%",
            background: "var(--sky)",
            opacity: 0.18,
          }}
          animate={{ x: [0, -12, 0], y: [0, -8, 0] }}
          transition={{ duration: 17, repeat: Infinity, ease: "easeInOut" }}
        />

        <div className="relative z-[2]">
          <p className="brand-hero">Computational Reasoning</p>
          <Kicker>StaleState-Py · research programme</Kicker>
          <h1>
            How language models hold current and stale program state — and which
            one drives the next answer.
          </h1>
          <p className="hero-author mt-3 !mb-0 text-[0.95rem]">
            Adya Srivastava (AI Resident, Lossfunk).
          </p>
          <p className="lede mt-5">{programmeSummary}</p>

          <div className="status-strip support">
            <strong className="text-[var(--ink)]">{designStatusLine}</strong>
          </div>
        </div>
      </Panel>

      <Panel id="headline-finding">
        <Reveal>
          <Kicker>Headline result</Kicker>
          <p className="finding-verdict">{primary.verdict}</p>
          <h2>{primary.title}</h2>
          <p className="lede">{findingsLead}</p>
          <div className="metric-grid">
            <div className="metric">
              <p className="metric-value">0.055</p>
              <p className="metric-label">M3−M4 Brier improvement</p>
            </div>
            <div className="metric">
              <p className="metric-value">24.6%</p>
              <p className="metric-label">Relative improvement</p>
            </div>
            <div className="metric">
              <p className="metric-value">314</p>
              <p className="metric-label">Eligible DPO-correct DEAD</p>
            </div>
            <div className="metric">
              <p className="metric-value">57.6pp</p>
              <p className="metric-label">Production behavioural RD</p>
            </div>
          </div>
          <p className="caption mt-6">
            95% family-clustered CI [0.025, 0.086] excludes zero.{" "}
            <Link href="/findings">Full findings →</Link>
          </p>
        </Reveal>
      </Panel>

      <Panel id="rqs">
        <Reveal>
          <Kicker>Fixed research questions</Kicker>
          <h2>Four RQs. Wording frozen by the PI.</h2>
          <p className="lede">
            RQ3 now has a confirmed predictive result (P1). Mechanistic E0–E5
            claims remain pending GPU runs.
          </p>
        </Reveal>
        <Stagger className="rq-grid mt-6">
          {researchQuestions.map((rq) => (
            <StaggerItem key={rq.id}>
              <div className="card static">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="tag">
                    {rq.id} · {rq.short}
                  </span>
                  <StatusBadge status={rq.status} note={rq.statusNote} />
                </div>
                <h3>{rq.wording}</h3>
              </div>
            </StaggerItem>
          ))}
        </Stagger>
      </Panel>

      <Panel id="export-example">
        <Reveal>
          <Kicker>Unit of study</Kicker>
          <h2>One program. Rival explanations. Execution-computed answers.</h2>
          <DecisionPair
            setup={exportExample.setup}
            rel={exportExample.rel}
            irr={exportExample.irr}
            takeaway={exportExample.takeaway}
          />
        </Reveal>
      </Panel>

      <Panel id="campaigns">
        <Reveal>
          <Kicker>Programme tracks</Kicker>
          <h2>Gate, Paper 1, Paper 2, P1 CPU, conditional repair.</h2>
          <p className="lede">
            G1 (E2 triad) is the first mechanistic stop/go. P1 is already decided
            on Panel A.
          </p>
          <DataTable table={campaignOverview} />
        </Reveal>
      </Panel>

      <Panel id="sections">
        <Reveal>
          <Kicker>Site map</Kicker>
          <h2>Read by section.</h2>
        </Reveal>
        <Stagger className="link-grid">
          {sectionLinks.map((item) => (
            <StaggerItem key={item.href}>
              <Link
                href={item.href}
                className="card group block !no-underline hover:!no-underline"
              >
                <h3 className="mt-0 group-hover:text-[var(--accent)]">{item.title}</h3>
                <p className="!mb-0 text-[0.9rem] text-[var(--muted)]">{item.blurb}</p>
              </Link>
            </StaggerItem>
          ))}
        </Stagger>
      </Panel>
    </div>
  );
}
