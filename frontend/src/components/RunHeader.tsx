import type { RunDetailResponse } from "../types/events";
import { StatusBadge } from "./StatusBadge";

interface RunHeaderProps {
  runId: number;
  runStatus: string;
  runDetail: RunDetailResponse | null;
  scenarioLabel?: string | null;
}

export function RunHeader({
  runId,
  runStatus,
  runDetail,
  scenarioLabel,
}: RunHeaderProps) {
  const verdict = runDetail?.changes?.display_status || runStatus || "queued";
  const topology = runDetail?.topology ?? "—";
  const elapsed =
    runDetail && runDetail.total_time_sec > 0
      ? `${runDetail.total_time_sec.toFixed(2)}s`
      : runStatus === "queued" || runStatus === "running"
      ? "Running..."
      : "—";

  return (
    <div
      aria-label="Active run summary header"
      className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white px-4 py-3 shadow-sm dark:border-slate-800 dark:bg-slate-900"
    >
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
        <span className="font-mono text-sm font-bold text-slate-900 dark:text-slate-100">
          Run #{runId}
        </span>
        {scenarioLabel && (
          <span className="text-xs font-medium text-slate-600 dark:text-slate-300">
            {scenarioLabel}
          </span>
        )}
        <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-xs text-slate-700 dark:bg-slate-800 dark:text-slate-300">
          {topology}
        </span>
        <span className="font-mono text-xs text-slate-500 dark:text-slate-400">
          Elapsed: {elapsed}
        </span>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <StatusBadge status={verdict} />
        {runDetail?.approval &&
          runDetail.approval.decision !== "not_applicable" &&
          runDetail.approval.decision !== "pending" && (
            <StatusBadge status={runDetail.approval.decision} />
          )}
      </div>
    </div>
  );
}
