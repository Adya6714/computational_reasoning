"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { Panel, Kicker } from "@/components/Section";
import { Reveal, Stagger, StaggerItem } from "@/components/Reveal";
import {
  ambitionHero,
  ambitions,
  solvingNow,
  visitorPath,
  whyPublic,
} from "@/data/ambition";
import { openQuestions, workingModel } from "@/data/story";

export default function AmbitionPage() {
  return (
    <div>
      <Panel id="ambition-hero" center className="overflow-hidden">
        <div className="lattice" aria-hidden />
        <motion.div
          className="ambient"
          style={{
            width: 320,
            height: 320,
            top: "10%",
            right: "6%",
            background: "var(--mint)",
            opacity: 0.2,
          }}
          animate={{ x: [0, 14, 0], y: [0, 8, 0] }}
          transition={{ duration: 14, repeat: Infinity, ease: "easeInOut" }}
        />
        <div className="relative z-[2]">
          <p className="brand-hero">Computational Reasoning</p>
          <Kicker>{ambitionHero.kicker}</Kicker>
          <h1>{ambitionHero.title}</h1>
          <p className="lede mt-5">{ambitionHero.lead}</p>
        </div>
      </Panel>

      <Panel id="solving">
        <Reveal>
          <Kicker>What I am solving</Kicker>
          <h2>Three sentences that define the work.</h2>
        </Reveal>
        <Stagger className="rq-grid mt-6">
          {solvingNow.map((s) => (
            <StaggerItem key={s.title}>
              <div className="card static">
                <span className="tag">{s.title}</span>
                <h3 className="mt-2">{s.text}</h3>
              </div>
            </StaggerItem>
          ))}
        </Stagger>
      </Panel>

      <Panel id="ambition-model">
        <Reveal>
          <Kicker>Working picture</Kicker>
          <h2>{workingModel.title}</h2>
          <p className="lede">{workingModel.lead}</p>
        </Reveal>
        <Stagger className="rq-grid mt-6">
          {workingModel.pillars.map((p) => (
            <StaggerItem key={p.title}>
              <div className="card static">
                <span className="tag">{p.title}</span>
                <p className="!mb-0 mt-2 text-[0.95rem] text-[var(--muted)]">
                  {p.text}
                </p>
              </div>
            </StaggerItem>
          ))}
        </Stagger>
      </Panel>

      <Panel id="roadmap">
        <Reveal>
          <Kicker>Ambitions</Kicker>
          <h2>Near, medium, longer.</h2>
        </Reveal>
        <Stagger className="mt-6 grid gap-3 md:grid-cols-3">
          {ambitions.map((block) => (
            <StaggerItem key={block.title}>
              <div className="card static h-full">
                <h3 className="mt-0">{block.title}</h3>
                <ul className="!mb-0 text-[0.9rem] text-[var(--muted)]">
                  {block.items.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>
            </StaggerItem>
          ))}
        </Stagger>
      </Panel>

      <Panel id="holes">
        <Reveal>
          <Kicker>Open holes</Kicker>
          <h2>What would falsify or complete the story.</h2>
          <p className="lede">
            These are public on purpose. Visitors should see the unsolved core,
            not only the confirmed tables.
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
      </Panel>

      <Panel id="path">
        <Reveal>
          <Kicker>How to read this site</Kicker>
          <h2>A short path for other people.</h2>
          <ul className="mt-4 max-w-[68ch] text-[0.95rem] text-[var(--muted)]">
            {whyPublic.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </Reveal>
        <Stagger className="link-grid mt-6">
          {visitorPath.map((item) => (
            <StaggerItem key={item.href}>
              <Link
                href={item.href}
                className="card group block !no-underline hover:!no-underline"
              >
                <h3 className="mt-0 group-hover:text-[var(--accent)]">
                  {item.title}
                </h3>
                <p className="!mb-0 text-[0.9rem] text-[var(--muted)]">
                  {item.blurb}
                </p>
              </Link>
            </StaggerItem>
          ))}
        </Stagger>
      </Panel>
    </div>
  );
}
