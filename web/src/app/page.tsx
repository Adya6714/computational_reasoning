"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { Panel, Kicker } from "@/components/Section";
import { Reveal, Stagger, StaggerItem } from "@/components/Reveal";
import { StatusBadge } from "@/components/StatusBadge";
import { DecisionPair } from "@/components/DecisionPair";
import { CampaignDiagram } from "@/components/CampaignDiagram";
import { DataTable } from "@/components/DataTable";
import {
  campaignOverview,
  designStatusLine,
  exportExample,
  programmeSummary,
  researchQuestions,
} from "@/data/rqs";

const sectionLinks = [
  { href: "/programme", title: "Programme", blurb: "RQs, unit of study, discoveries, defeaters, paper map." },
  { href: "/benchmark", title: "Benchmark", blurb: "SWE-Bench Pro subset, eligibility, views, rubric, splits." },
  { href: "/experiments", title: "Experiments", blurb: "V0 through E6 across campaigns A, B, C and Repair." },
  { href: "/plan", title: "Plan and runs", blurb: "Build order, smoke runs, signal pilot, scaling ladder." },
  { href: "/models", title: "Models and compute", blurb: "Roles, compatibility gate, serving, cost model." },
  { href: "/training", title: "Training and repair", blurb: "BIND vs SHUF, optional RL, repair levers." },
  { href: "/timeline", title: "Timeline", blurb: "Milestones, budget gates, risks, open PI decisions." },
  { href: "/prior-work", title: "Prior work", blurb: "Overlaps and claims we do not make." },
  { href: "/atlas", title: "Model Atlas", blurb: "Demonstration instrument for architecture exploration." },
  { href: "/archive", title: "Archive", blurb: "Legacy RQ1 to RQ4 disposition; recoverable at 0062481." },
];

export default function HomePage() {
  return (
    <div>
      <Panel id="overview" center className="!justify-center overflow-hidden">
        <div className="lattice" aria-hidden />
        <motion.div
          className="ambient"
          style={{
            width: 340,
            height: 340,
            top: "10%",
            right: "6%",
            background: "var(--sky)",
            opacity: 0.35,
          }}
          animate={{ x: [0, 18, 0], y: [0, 12, 0] }}
          transition={{ duration: 14, repeat: Infinity, ease: "easeInOut" }}
        />
        <motion.div
          className="ambient"
          style={{
            width: 260,
            height: 260,
            bottom: "16%",
            left: "4%",
            background: "var(--mint)",
            opacity: 0.28,
          }}
          animate={{ x: [0, -14, 0], y: [0, -10, 0] }}
          transition={{ duration: 16, repeat: Infinity, ease: "easeInOut" }}
        />

        <div className="relative z-[2]">
          <Kicker>Computational Reasoning · research programme</Kicker>
          <h1>
            How language models hold competing computational states, and which one drives
            the next action.
          </h1>
          <p className="hero-author mt-3 !mb-0 text-[0.95rem]">
            Adya Srivastava (AI Resident, Lossfunk).
          </p>
          <p className="lede mt-5">{programmeSummary}</p>

          <div className="status-strip">
            <strong className="text-[var(--ink)]">{designStatusLine}</strong>
          </div>
        </div>
      </Panel>

      <Panel id="rqs">
        <Reveal>
          <Kicker>Fixed research questions</Kicker>
          <h2>Four RQs. Wording frozen by the PI.</h2>
          <p className="lede">
            Nothing below is a finding. Experiment cards elsewhere are Proposed until a run
            exists.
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
          <h2>One decision. Matched REL vs IRR evidence.</h2>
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
          <Kicker>Three campaigns</Kicker>
          <h2>Controlled replay, natural trajectories, controlled learning.</h2>
          <p className="lede">
            Repair is conditional. E2A is the first scientific stop/go.
          </p>
          <CampaignDiagram />
          <DataTable table={campaignOverview} />
        </Reveal>
      </Panel>

      <Panel id="sections">
        <Reveal>
          <Kicker>Site map</Kicker>
          <h2>Read the design by section.</h2>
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
