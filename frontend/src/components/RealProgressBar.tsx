import type { RunEvent } from "../types/events";

interface RealProgressBarProps {
  events: RunEvent[];
  runStatus: string;
}

export function RealProgressBar({ events, runStatus }: RealProgressBarProps) {
  const hasTerminal = events.some(
    (e) => e.event_type === "run_finished" || e.event_type === "run_failed"
  );
  const isRunning = !hasTerminal && (runStatus === "running" || runStatus === "queued");

  const agentStates = new Map<string, string>();
  for (const ev of events) {
    if (ev.agent === "System") continue;
    const st = typeof ev.payload?.agent_status === "string" ? ev.payload.agent_status : "";
    if (st) {
      agentStates.set(ev.agent, st);
    }
  }

  const totalAgents = agentStates.size;
  let doneAgents = 0;
  for (const st of agentStates.values()) {
    if (st === "succeeded" || st === "failed") {
      doneAgents += 1;
    }
  }

  const latestText =
    events.length > 0
      ? events[events.length - 1].status_text
      : isRunning
      ? "Waiting for backend agent events..."
      : "No events recorded.";

  if (!isRunning && events.length === 0) {
    return null;
  }

  return (
    <div
      aria-label="Real backend run progress"
      className="mb-4 rounded-lg border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900"
    >
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-sm">
        <span className="font-medium text-slate-800 dark:text-slate-100">{latestText}</span>
        {totalAgents > 0 && (
          <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">
            {doneAgents} of {totalAgents} agent steps done
          </span>
        )}
      </div>
      {isRunning && (
        <div
          role="progressbar"
          aria-busy="true"
          aria-label="Run in progress"
          className="h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800"
        >
          <div className="h-full w-1/3 animate-pulse rounded-full bg-indigo-600 dark:bg-indigo-400" />
        </div>
      )}
    </div>
  );
}
