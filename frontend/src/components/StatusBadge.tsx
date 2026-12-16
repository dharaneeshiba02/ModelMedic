interface StatusBadgeProps {
  status: string;
}

const BADGE_STYLES: Record<string, { label: string; cls: string }> = {
  accepted: {
    label: "Accepted",
    cls: "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-200",
  },
  awaiting_approval: {
    label: "Awaiting Approval",
    cls: "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-200",
  },
  approved: {
    label: "Approved",
    cls: "bg-teal-100 text-teal-800 dark:bg-teal-900/50 dark:text-teal-200",
  },
  completed: {
    label: "Completed",
    cls: "bg-sky-100 text-sky-800 dark:bg-sky-900/50 dark:text-sky-200",
  },
  no_failure_detected: {
    label: "No Failure Detected",
    cls: "bg-sky-100 text-sky-800 dark:bg-sky-900/50 dark:text-sky-200",
  },
  rejected: {
    label: "Rejected",
    cls: "bg-amber-100 text-amber-800 dark:bg-amber-900/50 dark:text-amber-200",
  },
  no_safe_repair: {
    label: "Original Kept",
    cls: "bg-amber-100 text-amber-800 dark:bg-amber-900/50 dark:text-amber-200",
  },
  vetoed: {
    label: "Critic Vetoed",
    cls: "bg-rose-100 text-rose-800 dark:bg-rose-900/50 dark:text-rose-200",
  },
  critic_veto: {
    label: "Critic Vetoed",
    cls: "bg-rose-100 text-rose-800 dark:bg-rose-900/50 dark:text-rose-200",
  },
  running: {
    label: "Running",
    cls: "bg-indigo-100 text-indigo-800 dark:bg-indigo-900/50 dark:text-indigo-200",
  },
  queued: {
    label: "Queued",
    cls: "bg-slate-200 text-slate-800 dark:bg-slate-800 dark:text-slate-200",
  },
  failed: {
    label: "Failed",
    cls: "bg-rose-100 text-rose-800 dark:bg-rose-900/50 dark:text-rose-200",
  },
};

export function StatusBadge({ status }: StatusBadgeProps) {
  const key = status.trim().toLowerCase();
  const entry = BADGE_STYLES[key] ?? {
    label: status || "Unknown",
    cls: "bg-slate-200 text-slate-800 dark:bg-slate-800 dark:text-slate-200",
  };
  return (
    <span
      className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold ${entry.cls}`}
    >
      {entry.label}
    </span>
  );
}
