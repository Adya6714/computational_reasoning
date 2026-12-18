"use client";

import { usePathname } from "next/navigation";

export function SiteFooter() {
  const pathname = usePathname();
  if (pathname.startsWith("/atlas")) return null;

  return (
    <footer className="site-footer">
      <p>
        Computational Reasoning · mech interp on code. P1 Panel A: SUPPORT.
        Last updated 18 Dec 2026. Source of truth:{" "}
        <a
          href="https://github.com/Adya6714/computational_reasoning/tree/main/docs"
          target="_blank"
          rel="noreferrer"
        >
          docs/
        </a>{" "}
        and{" "}
        <a
          href="https://github.com/Adya6714/computational_reasoning/tree/main/research/p1"
          target="_blank"
          rel="noreferrer"
        >
          research/p1/
        </a>
        .
      </p>
      <p>
        <a
          href="https://github.com/Adya6714/computational_reasoning"
          target="_blank"
          rel="noreferrer"
        >
          GitHub
        </a>
      </p>
    </footer>
  );
}
