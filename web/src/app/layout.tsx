import type { Metadata } from "next";
import { Fraunces, Figtree, IBM_Plex_Mono } from "next/font/google";
import { Rail } from "@/components/Rail";
import { SiteFooter } from "@/components/SiteFooter";
import "./globals.css";

const display = Fraunces({
  variable: "--font-display",
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  style: ["normal", "italic"],
});

const sans = Figtree({
  variable: "--font-sans-body",
  subsets: ["latin"],
  weight: ["400", "500", "600"],
});

const mono = IBM_Plex_Mono({
  variable: "--font-mono",
  subsets: ["latin"],
  weight: ["400", "500"],
});

export const metadata: Metadata = {
  title: {
    default: "Computational Reasoning | Adya Srivastava",
    template: "%s | Computational Reasoning",
  },
  description:
    "Computational Reasoning (RC): Adya Srivastava's mechanistic interpretability programme on how language models execute programs, gated fetch of literals, and open questions around failure, recovery, and post-training.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${display.variable} ${sans.variable} ${mono.variable} h-full`}
    >
      <body className="min-h-full antialiased">
        <Rail />
        <div className="site-main">{children}</div>
        <SiteFooter />
      </body>
    </html>
  );
}
