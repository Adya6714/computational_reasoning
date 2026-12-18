import type { Metadata } from "next";
import { Panel, Kicker } from "@/components/Section";
import { Reveal } from "@/components/Reveal";
import { DataTable } from "@/components/DataTable";
import { StatusBadge } from "@/components/StatusBadge";
import {
  bindVsShuf,
  fixApproaches,
  matchedComparisons,
  optionalRl,
  repairLevers,
  repairOutcomes,
  supervisedProtocol,
} from "@/data/training";

export const metadata: Metadata = {
  title: "Training and repair",
  description:
    "BIND vs SHUF training arms, supervised protocol, optional RL environment, and E6 repair levers.",
};

export default function TrainingPage() {
  return (
    <div>
      <Panel id="training-hero" center>
        <div className="lattice" aria-hidden />
        <div className="relative z-[2]">
          <p className="brand-hero">Computational Reasoning</p>
          <Kicker>Training and repair</Kicker>
          <h1>Paper 2 arms and conditional E6 levers</h1>
          <p className="lede">
            Status: Built, not run. E4 cue-LoRA grid and E5 attribution are implemented;
            every arm needs its own format and clean-competence gate. E6 remains conditional.
          </p>
        </div>
      </Panel>

      <Panel id="bind-shuf">
        <Reveal>
          <Kicker>E4 corpora</Kicker>
          <h2>BIND vs SHUF</h2>
          <p className="lede">{bindVsShuf.source}</p>
          <pre className="card static overflow-x-auto text-[0.82rem] whitespace-pre-wrap">
            {bindVsShuf.exampleShape.join("\n")}
          </pre>
          <ul className="mt-4 max-w-[68ch]">
            {bindVsShuf.rules.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
        </Reveal>
      </Panel>

      <Panel id="supervised">
        <Reveal>
          <Kicker>Supervised protocol</Kicker>
          <h2>Training settings</h2>
          <DataTable table={supervisedProtocol} />
        </Reveal>
      </Panel>

      <Panel id="rl">
        <Reveal>
          <Kicker>Optional RL</Kicker>
          <div className="mb-3">
            <StatusBadge status={optionalRl.status} note={optionalRl.label} />
          </div>
          <h2>RL environment</h2>
          <p className="lede">{optionalRl.purpose}</p>
          <DataTable table={optionalRl.elements} />
          <ul className="mt-4 max-w-[68ch]">
            {optionalRl.arms.map((a) => (
              <li key={a}>{a}</li>
            ))}
          </ul>
          <ul className="mt-2 max-w-[68ch] text-[0.92rem] text-[var(--muted)]">
            {optionalRl.notes.map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
        </Reveal>
      </Panel>

      <Panel id="repair">
        <Reveal>
          <Kicker>E6</Kicker>
          <h2>Repair levers and matched comparisons</h2>
          <DataTable table={repairLevers} />
          <h3 className="mt-6">Comparisons at matched cost</h3>
          <ol className="max-w-[68ch]">
            {matchedComparisons.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ol>
          <h3 className="mt-6">Outcomes</h3>
          <ul className="max-w-[68ch]">
            {repairOutcomes.map((o) => (
              <li key={o}>{o}</li>
            ))}
          </ul>
          <h3 className="mt-6">Ways of fixing, summarized</h3>
          <DataTable table={fixApproaches} />
        </Reveal>
      </Panel>
    </div>
  );
}
