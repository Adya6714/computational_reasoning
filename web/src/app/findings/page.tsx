"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { Panel, Kicker } from "@/components/Section";
import { Reveal, Stagger, StaggerItem } from "@/components/Reveal";
import { DataTable } from "@/components/DataTable";
import {
  behaviouralReplication,
  findingsLead,
  findingsStatusLine,
  headlineFindings,
  predictorRanking,
  primaryNumbers,
  relatedCpuWork,
  whatIsNotYetClaimed,
} from "@/data/findings";

export default function FindingsPage() {
  return (
    <div>
      <Panel id="findings-hero" center className="overflow-hidden">
        <div className="lattice" aria-hidden />
        <motion.div
          className="ambient"
          style={{
            width: 300,
            height: 300,
            top: "12%",
            right: "8%",
            background: "var(--mint)",
            opacity: 0.2,
          }}
          animate={{ scale: [1, 1.06, 1] }}
          transition={{ duration: 12, repeat: Infinity, ease: "easeInOut" }}
        />
        <div className="relative z-[2]">
          <p className="brand-hero">Computational Reasoning</p>
          <Kicker>Findings · for visitors</Kicker>
          <h1>What is already confirmed — and what is still open.</h1>
          <p className="lede">
            This page is for other researchers and curious readers. Predictive
            history results are labelled as such; they are not quietly upgraded
            into circuit claims.             For the ambition and open holes, start at{" "}
            <Link href="/ambition">Ambition</Link>.
          </p>
          <p className="lede mt-4">{findingsLead}</p>
          <div className="status-strip support">
            <strong className="text-[var(--ink)]">{findingsStatusLine}</strong>
          </div>
        </div>
      </Panel>

      <Panel id="verdicts">
        <Reveal>
          <Kicker>What we know</Kicker>
          <h2>Four confirmed threads from the CPU campaign.</h2>
        </Reveal>
        <Stagger className="mt-6 grid gap-3">
          {headlineFindings.map((f) => (
            <StaggerItem key={f.id}>
              <article className="card static">
                <p className="finding-verdict">{f.verdict}</p>
                <h3 className="mt-1">{f.title}</h3>
                <p className="text-[0.95rem] text-[var(--muted)]">{f.summary}</p>
                <ul className="mt-3 max-w-[68ch] text-[0.9rem] text-[var(--muted)]">
                  {f.detail.map((d) => (
                    <li key={d}>{d}</li>
                  ))}
                </ul>
                <p className="caption !mb-0">{f.statusNote}</p>
              </article>
            </StaggerItem>
          ))}
        </Stagger>
      </Panel>

      <Panel id="primary-table">
        <Reveal>
          <Kicker>Primary estimand</Kicker>
          <h2>Brier(M3) − Brier(M4)</h2>
          <p className="lede">
            Cohort: DPO-correct DEAD. Event: final equals assigned incorrect
            value. Family-clustered bootstrap, seed 141228.
          </p>
          <DataTable table={primaryNumbers} />
        </Reveal>
      </Panel>

      <Panel id="predictors">
        <Reveal>
          <Kicker>Frozen predictors</Kicker>
          <h2>All models reported — including when M1 wins.</h2>
          <DataTable table={predictorRanking} />
          <DataTable table={behaviouralReplication} />
        </Reveal>
      </Panel>

      <Panel id="companions">
        <Reveal>
          <Kicker>Companion CPU analyses</Kicker>
          <h2>Persistence, transfer, timing.</h2>
        </Reveal>
        <Stagger className="link-grid mt-6">
          {relatedCpuWork.map((item) => (
            <StaggerItem key={item.title}>
              <div className="card static">
                <h3 className="mt-0">{item.title}</h3>
                <p className="text-[0.9rem] text-[var(--muted)]">{item.blurb}</p>
                <p className="caption !mb-0" style={{ fontFamily: "var(--mono)" }}>
                  {item.path}
                </p>
              </div>
            </StaggerItem>
          ))}
        </Stagger>
      </Panel>

      <Panel id="boundaries">
        <Reveal>
          <Kicker>Boundaries</Kicker>
          <h2>What this does not claim.</h2>
          <ul className="mt-4 max-w-[68ch]">
            {whatIsNotYetClaimed.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </Reveal>
      </Panel>
    </div>
  );
}
