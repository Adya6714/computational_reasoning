"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const links = [
  { href: "/", label: "Overview" },
  { href: "/findings", label: "Findings" },
  { href: "/programme", label: "Programme" },
  { href: "/benchmark", label: "Benchmark" },
  { href: "/experiments", label: "Experiments" },
  { href: "/plan", label: "Plan" },
  { href: "/models", label: "Models" },
  { href: "/training", label: "Training" },
  { href: "/timeline", label: "Timeline" },
  { href: "/prior-work", label: "Prior work" },
  { href: "/atlas", label: "Atlas" },
];

export function Rail() {
  const pathname = usePathname();

  if (pathname.startsWith("/atlas")) {
    return null;
  }

  return (
    <>
      <nav className="rail" id="rail" aria-label="Section navigation">
        <div className="rail-brand">
          <span className="rail-brand-mark">RC</span>
          <span className="rail-brand-name">Computational Reasoning</span>
        </div>
        {links.map((link) => {
          const active =
            link.href === "/"
              ? pathname === "/"
              : pathname.startsWith(link.href);
          return (
            <Link
              key={link.href}
              href={link.href}
              className={active ? "active" : undefined}
            >
              {link.label}
            </Link>
          );
        })}
      </nav>

      <nav className="mobile-nav" aria-label="Mobile navigation">
        {links.map((link) => {
          const active =
            link.href === "/"
              ? pathname === "/"
              : pathname.startsWith(link.href);
          return (
            <Link
              key={link.href}
              href={link.href}
              className={active ? "active" : undefined}
            >
              {link.label}
            </Link>
          );
        })}
      </nav>
    </>
  );
}
