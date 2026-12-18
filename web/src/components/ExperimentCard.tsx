"use client";

import { useState } from "react";
import type { Experiment } from "@/data/types";
import { StatusBadge } from "./StatusBadge";

export function ExperimentCard({ experiment }: { experiment: Experiment }) {
  const [open, setOpen] = useState(experiment.stopGo === true);
  const e = experiment;

  return (
    <article className={`card experiment-card ${open ? "open" : ""} ${e.stopGo ? "stop-go" : ""}`}>
      <button
        type="button"
        className="experiment-card-toggle"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        <div className="experiment-card-head">
          <div>
            <div className="tag">
              {e.id}
              {e.study !== e.id ? ` · ${e.study}` : ""}
              {e.rqs.length ? ` · ${e.rqs.join(", ")}` : ""}
            </div>
            <h3 className="mt-1">{e.title}</h3>
            {e.stopGo ? (
              <p className="stop-go-label !mb-0">First stop/go</p>
            ) : null}
          </div>
          <StatusBadge status={e.status} note={e.statusNote} />
        </div>
        <span className="experiment-chevron" aria-hidden>
          {open ? "−" : "+"}
        </span>
      </button>

      {open ? (
        <div className="experiment-card-body">
          {e.resultSummary ? (
            <Field label="Result" text={e.resultSummary} />
          ) : null}
          <Field label="Question" text={e.question} />
          <Field label="Hypothesis" text={e.hypothesis} />
          <ListField label="Design" items={e.design} />
          <ListField label="Controls" items={e.controls} />
          {e.ablations.length ? (
            <ListField label="Ablations" items={e.ablations} />
          ) : null}
          <Field label="Estimand" text={e.estimand} />
          <ListField label="Decision rule" items={e.decisionRule} />
          <Field label="Claim if supported" text={e.claimIfSupported} />
          {e.doesNotEstablish ? (
            <Field label="Does not establish" text={e.doesNotEstablish} />
          ) : null}
        </div>
      ) : null}
    </article>
  );
}

function Field({ label, text }: { label: string; text: string }) {
  return (
    <div className="experiment-field">
      <div className="tag">{label}</div>
      <p className="!mb-0 text-[0.92rem]">{text}</p>
    </div>
  );
}

function ListField({ label, items }: { label: string; items: string[] }) {
  if (!items.length) return null;
  return (
    <div className="experiment-field">
      <div className="tag">{label}</div>
      <ul className="experiment-list">
        {items.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ul>
    </div>
  );
}
