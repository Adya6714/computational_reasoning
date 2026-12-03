import type { Metadata } from "next";
import Link from "next/link";
import { Panel, Kicker } from "@/components/Section";
import { MovedRedirect } from "@/components/MovedRedirect";

export const metadata: Metadata = {
  title: "Moved · Pipeline",
  description: "The research pipeline page has moved to Plan and runs.",
};

export default function PipelineMovedPage() {
  return (
    <div className="moved-page">
      <Panel id="moved">
        <MovedRedirect href="/plan/" />
        <Kicker>Page moved</Kicker>
        <h1>Research pipeline has moved</h1>
        <p className="lede">
          The ten-stage pipeline page is retired. Build order, smoke runs and the scaling
          ladder now live under Plan and runs.
        </p>
        <p>
          <Link href="/plan">Go to Plan and runs →</Link>
        </p>
      </Panel>
    </div>
  );
}
