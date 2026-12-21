interface StatusBadgeProps {
  status: string;
}

const BADGE_STYLE: Record<string, { className: string; label?: string; icon?: string }> = {
  queued: {
    className: "bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300",
  },
  running: {
    className: "bg-indigo-100 text-indigo-800 dark:bg-indigo-900/50 dark:text-indigo-200",
  },
  awaiting_approval: {
    className: "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-200",
    label: "Accepted, awaiting approval",
  },
  "accepted, awaiting approval": {
    className: "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-200",
  },
  completed: {
    className: "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-200",
    icon: "✓",
  },
  approved: {
    className: "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-200",
    label: "Approved",
    icon: "✓",
  },
  "accepted and approved": {
    className: "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-200",
    icon: "✓",
  },
  no_safe_repair: {
    className: "bg-amber-100 text-amber-800 dark:bg-amber-900/50 dark:text-amber-200",
    label: "Original kept",
  },
  rejected: {
    className: "bg-amber-100 text-amber-800 dark:bg-amber-900/50 dark:text-amber-200",
    label: "Rejected by reviewer",
  },
  "accepted but rejected by reviewer": {
    className: "bg-amber-100 text-amber-800 dark:bg-amber-900/50 dark:text-amber-200",
  },
  no_failure_detected: {
    className: "bg-sky-100 text-sky-800 dark:bg-sky-900/50 dark:text-sky-200",
    label: "No failure",
  },
  critic_veto: {
    className: "bg-rose-100 text-rose-800 dark:bg-rose-900/50 dark:text-rose-200",
    label: "Vetoed by critic",
  },
  failed: {
    className: "bg-rose-100 text-rose-800 dark:bg-rose-900/50 dark:text-rose-200",
  },
};

export function StatusBadge({ status }: StatusBadgeProps) {
  const key = status.trim().toLowerCase();
  const cfg = BADGE_STYLE[key] ?? {
    className: "bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300",
  };
  const label = cfg.label ?? status.replaceAll("_", " ");
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold ${cfg.className}`}
    >
      {cfg.icon && <span aria-hidden="true">{cfg.icon}</span>}
      <span>{label}</span>
    </span>
  );
}
