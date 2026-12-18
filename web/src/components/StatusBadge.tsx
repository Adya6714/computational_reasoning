import type { Status } from "@/data/types";

const styles: Record<Status, string> = {
  Fixed: "badge-fixed",
  Proposed: "badge-proposed",
  Built: "badge-built",
  Confirmed: "badge-confirmed",
  Support: "badge-support",
  Infrastructure: "badge-infra",
  Run: "badge-run",
  Observed: "badge-observed",
  Option: "badge-option",
  "Not built": "badge-notbuilt",
};

export function StatusBadge({
  status,
  note,
}: {
  status: Status;
  note?: string;
}) {
  return (
    <span className={`status-badge ${styles[status]}`} title={note}>
      {note ?? status}
    </span>
  );
}
