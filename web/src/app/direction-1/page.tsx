import type { Metadata } from "next";
import Link from "next/link";
import { Panel, Kicker } from "@/components/Section";
import { MovedRedirect } from "@/components/MovedRedirect";

export const metadata: Metadata = {
  title: "Moved · Direction 1",
  description: "Direction 1 is retired. See the Archive for legacy disposition.",
};

export default function Direction1MovedPage() {
  return (
    <div className="moved-page">
      <Panel id="moved">
        <MovedRedirect href="/archive/" />
        <Kicker>Page moved</Kicker>
        <h1>Direction 1 is retired</h1>
        <p className="lede">
          The Direction 1 design (arithmetic error propagation, W/S/P read sites) is
          archived with the legacy RQ designs. See the Archive for disposition, or the
          Programme for the current RQs.
        </p>
        <p>
          <Link href="/archive">Go to Archive →</Link>
          {" · "}
          <Link href="/programme">Programme →</Link>
        </p>
      </Panel>
    </div>
  );
}
