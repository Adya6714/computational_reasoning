"use client";

import { usePathname } from "next/navigation";

export function SiteFooter() {
  const pathname = usePathname();
  if (pathname.startsWith("/atlas")) return null;

  return (
    <footer className="site-footer">
      <p>
        Design status: proposed, pending PI sign-off. Last updated 3 Dec 2026.
        Source of truth:{" "}
        <a
          href="https://github.com/Adya6714/computational_reasoning/tree/main/docs"
          target="_blank"
          rel="noreferrer"
        >
          docs/
        </a>{" "}
        in this repository.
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
