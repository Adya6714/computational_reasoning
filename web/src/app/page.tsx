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
import {
  ambitionTable,
  howIWork,
  openQuestions,
  programmePitch,
  whoLine,
  workingModel,
} from "@/data/story";

const sectionLinks = [
  { href: "/ambition", title: "Ambition", blurb: "Who I am, what I am solving, and the research arc." },
  { href: "/findings", title: "Findings", blurb: "What is confirmed — and what is not claimed yet." },
  { href: "/atlas", title: "Model Atlas", blurb: "Interactive sketch of gated fetch on Qwen3-4B." },
  { href: "/programme", title: "Programme", blurb: "Four RQs, paper map, defeaters, unit of study." },
  { href: "/experiments", title: "Experiments", blurb: "Campaign map: gates, papers, P1, open lanes." },
  { href: "/benchmark", title: "Benchmark", blurb: "StaleState-Py factors, oracle, splits, anchors." },
  { href: "/prior-work", title: "Prior work", blurb: "Field overlaps and the gap RC aims at." },
  { href: "/plan", title: "Plan", blurb: "Build order, rehearsal, spend gates." },
  { href: "/models", title: "Models", blurb: "Which models the programme uses and why." },
  { href: "/timeline", title: "Timeline", blurb: "Milestones and open decisions." },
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
          <Kicker>Mechanistic interpretability · code reasoning</Kicker>
          <h1>
            How language models compute through programs — and what happens when
            an intermediate step goes wrong.
          </h1>
          <p className="hero-author mt-3 !mb-0 text-[0.95rem]">{whoLine}</p>
          <p className="lede mt-5">{programmePitch}</p>

          <div className="status-strip support">
            <strong className="text-[var(--ink)]">{designStatusLine}</strong>
          </div>
          <p className="caption mt-5">
            New here? Read{" "}
            <Link href="/ambition">Ambition</Link> (what I am solving), then{" "}
            <Link href="/findings">Findings</Link>, then explore the{" "}
            <Link href="/atlas">Model Atlas</Link>.
          </p>
        </div>
      </Panel>

      <Panel id="why-rc">
        <Reveal>
          <Kicker>Why this programme</Kicker>
          <h2>Open questions in mech interp, attacked on executable code.</h2>
          <p className="lede">{programmeSummary}</p>
          <ul className="mt-4 max-w-[68ch]">
            {howIWork.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </Reveal>
      </Panel>

      <Panel id="working-model">
        <Reveal>
          <Kicker>Current picture</Kicker>
          <h2>{workingModel.title}</h2>
          <p className="lede">{workingModel.lead}</p>
        </Reveal>
        <Stagger className="rq-grid mt-6">
          {workingModel.pillars.map((p) => (
            <StaggerItem key={p.title}>
              <div className="card static">
                <span className="tag">{p.title}</span>
                <h3 className="mt-2">{p.text}</h3>
              </div>
            </StaggerItem>
          ))}
        </Stagger>
      </Panel>

      <Panel id="open-questions">
        <Reveal>
          <Kicker>Open questions I am tackling</Kicker>
          <h2>Holes that decide whether the story is a mechanism.</h2>
          <p className="lede">
            These are the active mech-interp problems RC is designed around —
            not a finished claim list.
          </p>
        </Reveal>
        <Stagger className="mt-6 grid gap-3">
          {openQuestions.map((q) => (
            <StaggerItem key={q.id}>
              <article className="card static">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="tag">{q.id}</span>
                  <span className="finding-verdict">{q.title}</span>
                </div>
                <h3 className="mt-2">{q.question}</h3>
                <p className="!mb-0 text-[0.9rem] text-[var(--muted)]">
                  {q.whyItMatters}
                </p>
              </article>
            </StaggerItem>
          ))}
        </Stagger>
        <Reveal>
          <div className="mt-8">
            <DataTable table={ambitionTable} />
          </div>
        </Reveal>
      </Panel>

      <Panel id="headline-finding">
        <Reveal>
          <Kicker>Confirmed result</Kicker>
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
            Predictive history result on Panel A — not yet a circuit claim.{" "}
            <Link href="/findings">Full findings →</Link>
          </p>
        </Reveal>
      </Panel>

      <Panel id="rqs">
        <Reveal>
          <Kicker>Fixed research questions</Kicker>
          <h2>Four RQs. Wording frozen by the PI.</h2>
          <p className="lede">
            Representation, use, failure/recovery, and causal improvement — the
            spine of the mech-interp programme.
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
          <Kicker>Instrument</Kicker>
          <h2>StaleState-Py: rival explanations with execution-computed answers.</h2>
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
