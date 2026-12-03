import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Experiments",
  description:
    "V0 plus E1 to E6 as expandable cards grouped by campaign. All Proposed. E2A is the first stop/go.",
};

export default function ExperimentsLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return children;
}
