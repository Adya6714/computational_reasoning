import type { Metadata } from "next";
import { Instrument_Serif, Inter } from "next/font/google";
import { Rail } from "@/components/Rail";
import { SiteFooter } from "@/components/SiteFooter";
import "./globals.css";

const instrument = Instrument_Serif({
  variable: "--font-instrument",
  subsets: ["latin"],
  weight: "400",
  style: ["normal", "italic"],
});

const inter = Inter({
  variable: "--font-inter",
  subsets: ["latin"],
  weight: ["400", "500", "600"],
});

export const metadata: Metadata = {
  title: {
    default: "Computational Reasoning | Adya Srivastava",
    template: "%s | Computational Reasoning",
  },
  description:
    "Research programme on how language models represent competing computational states, which state drives a dependent action, why natural errors persist, and whether the mechanism can be improved.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${instrument.variable} ${inter.variable} h-full`}>
      <body className="min-h-full antialiased">
        <Rail />
        <div className="site-main">{children}</div>
        <SiteFooter />
      </body>
    </html>
  );
}
