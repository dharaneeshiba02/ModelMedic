import React from "react";
import type { RunEvent } from "../types/events";
import { RealProgressBar } from "../components/RealProgressBar";
import { ReplayBanner } from "../components/ReplayBanner";

export interface AgentStepRow {
  key: string;
  agent: string;
  agentStatus: string;
  statusText: string;
  seqNo: number;
  timestamp: string;
  eventType: string;
  topFeatures: string[];
}

export function buildAgentSteps(events: RunEvent[]): AgentStepRow[] {
  const rows = new Map<string, AgentStepRow>();
  for (const ev of events) {
    const agentStatus =
      typeof ev.payload?.agent_status === "string" && ev.payload.agent_status.length > 0
        ? ev.payload.agent_status
        : "info";
    const key = `${ev.agent}::${agentStatus}`;
    const topFeatures = Array.isArray(ev.payload?.top_features)
      ? ev.payload.top_features.map((f) => String(f))
      : [];
    rows.set(key, {
      key,
      agent: ev.agent,
      agentStatus,
      statusText: ev.status_text,
      seqNo: ev.seq_no,
      timestamp: ev.timestamp,
      eventType: ev.event_type,
      topFeatures,
    });
  }
  return Array.from(rows.values()).sort((a, b) => a.seqNo - b.seqNo);
}

interface LiveAgentStepsProps {
  runId: number | null;
  runStatus: string;
  events: RunEvent[];
  streamError: string | null;
}

const STATUS_DOT: Record<string, string> = {
  started: "bg-blue-500 animate-pulse",
  succeeded: "bg-emerald-500",
  failed: "bg-rose-500",
};

export const LiveAgentSteps: React.FC<LiveAgentStepsProps> = ({
  runId,
  runStatus,
  events,
  streamError,
}) => {
  if (runId === null) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-6 text-sm text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
        Start a run or select a recent run first to view live agent steps.
      </div>
    );
  }

  const isFinished =
    runStatus !== "" && runStatus !== "queued" && runStatus !== "running";
  const steps = buildAgentSteps(events);

  return (
    <div className="space-y-4">
      <ReplayBanner runId={runId} isFinished={isFinished} />
      <RealProgressBar events={events} runStatus={runStatus} />

      {streamError && (
        <div
          role="alert"
          className="rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-800 dark:border-amber-800 dark:bg-amber-950/60 dark:text-amber-200"
        >
          {streamError}
        </div>
      )}

      <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h2 className="text-lg font-semibold">Agent Timeline (Run #{runId})</h2>
        {steps.length === 0 ? (
          <p className="mt-3 text-sm text-slate-500 dark:text-slate-400">
            Waiting for agent events...
          </p>
        ) : (
          <ol className="mt-4 space-y-3" aria-label="Agent timeline">
            {steps.map((step) => (
              <li
                key={step.key}
                data-step-key={step.key}
                className="flex items-start gap-3 rounded-md border border-slate-200 p-3 dark:border-slate-800"
              >
                <span
                  aria-hidden="true"
                  className={`mt-1.5 h-2.5 w-2.5 shrink-0 rounded-full ${
                    STATUS_DOT[step.agentStatus] ?? "bg-slate-400"
                  }`}
                />
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="font-medium text-slate-900 dark:text-slate-100">
                        {step.agent}
                      </span>
                      <span className="rounded bg-slate-100 px-1.5 py-0.5 text-xs font-medium text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                        {step.agentStatus}
                      </span>
                    </div>
                    <span className="font-mono text-xs text-slate-500 dark:text-slate-400">
                      seq #{step.seqNo}
                    </span>
                  </div>
                  <p className="mt-1 text-sm text-slate-700 dark:text-slate-300">
                    {step.statusText}
                  </p>
                  {step.topFeatures.length > 0 && (
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {step.topFeatures.map((feat) => (
                        <span
                          key={feat}
                          className="rounded bg-blue-50 px-1.5 py-0.5 font-mono text-xs text-blue-700 dark:bg-blue-950/60 dark:text-blue-300"
                        >
                          {feat}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </li>
            ))}
          </ol>
        )}
      </section>
    </div>
  );
};
