import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Experiments",
  description:
    "E0–E6, P1 confirmatory, analysis lanes, and representation probes on StaleState-Py. P1 SUPPORT; E0–E5 built, GPU not yet run.",
};

export default function ExperimentsLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return children;
}
