import type { Status } from "@/data/types";

const styles: Record<Status, string> = {
  Fixed: "badge-fixed",
  Proposed: "badge-proposed",
  Infrastructure: "badge-infra",
  Run: "badge-run",
  Observed: "badge-observed",
  Option: "badge-option",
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
