"use client";

import { useEffect } from "react";
import { useRouter } from "next/navigation";

export function MovedRedirect({ href, seconds = 3 }: { href: string; seconds?: number }) {
  const router = useRouter();

  useEffect(() => {
    const t = window.setTimeout(() => router.replace(href), seconds * 1000);
    return () => window.clearTimeout(t);
  }, [href, router, seconds]);

  return (
    <meta httpEquiv="refresh" content={`${seconds};url=${href}`} />
  );
}
