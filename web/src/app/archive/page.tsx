import type { Metadata } from "next";
import { Panel, Kicker } from "@/components/Section";
import { Reveal } from "@/components/Reveal";
import { DataTable } from "@/components/DataTable";
import {
  legacyCommit,
  legacyCommitUrl,
  legacyDisposition,
  legacyIntro,
} from "@/data/legacy";

export const metadata: Metadata = {
  title: "Archive",
  description:
    "Legacy RQ1 to RQ4 designs retired and recoverable at commit 0062481, with disposition table.",
};

export default function ArchivePage() {
  return (
    <div>
      <Panel id="archive-hero" center>
        <div className="lattice" aria-hidden />
        <div className="relative z-[2]">
          <Kicker>Archive</Kicker>
          <h1>Legacy designs retired</h1>
          <p className="lede">{legacyIntro}</p>
          <p className="mt-4">
            Recoverable at commit{" "}
            <a href={legacyCommitUrl} target="_blank" rel="noreferrer">
              {legacyCommit}
            </a>
            .
          </p>
        </div>
      </Panel>

      <Panel id="disposition">
        <Reveal>
          <Kicker>Disposition</Kicker>
          <h2>Where each legacy experiment went</h2>
          <DataTable table={legacyDisposition} />
        </Reveal>
      </Panel>
    </div>
  );
}
