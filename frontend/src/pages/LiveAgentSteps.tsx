import React, { useState } from "react";
import type { RunDetailResponse, RunEvent } from "../types/events";
import { AgentPipelineDiagram, derivePipelineNodeStates } from "../components/AgentPipelineDiagram";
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
  runDetail?: RunDetailResponse | null;
  events: RunEvent[];
  streamError: string | null;
}

const STATUS_DOT: Record<string, string> = {
  started: "bg-indigo-500 animate-pulse",
  succeeded: "bg-emerald-500",
  failed: "bg-rose-500",
};

function buildAgentWhy(agent: string, detail: RunDetailResponse | null | undefined): string {
  if (!detail) return "Waiting for stored run summary.";
  const findings = detail.findings;
  const diag = detail.diagnosis ?? {};
  const ver = detail.verification_result;
  switch (agent) {
    case "Inspector":
      return findings.length > 0
        ? `Detectors flagged ${findings.length} finding(s): ${findings
            .map((f) => `${f.failure_type} (severity ${f.severity.toFixed(2)})`)
            .join(", ")}.`
        : "No failure detectors crossed their configured thresholds.";
    case "Investigator": {
      const primary = typeof diag.primary_failure === "string" ? diag.primary_failure : findings[0]?.failure_type ?? "none";
      const top = Array.isArray(diag.top_features) ? diag.top_features.map(String).slice(0, 5) : [];
      return `Primary failure identified as ${primary}${top.length ? `; top features: ${top.join(", ")}` : ""}.`;
    }
    case "Strategist": {
      const chooser = detail.chooser_used || "unknown";
      const isFallback = chooser === "fixed_playbook_fallback";
      return `Selected using ${chooser}${isFallback ? " (no saved learned chooser found, so the fixed playbook ran)" : ""}. Candidate submitted: ${detail.changes.submitted_candidate_id ?? "none"}.`;
    }
    case "Fixer":
      return detail.attempts.length > 0
        ? `Ran ${detail.attempts.length} repair attempt(s); best validation reward: ${Math.max(
            ...detail.attempts.map((a) => a.reward)
          ).toFixed(4)}.`
        : "No repair attempts were executed.";
    case "Critic":
      return detail.status === "critic_veto"
        ? `Vetoed before verification: ${detail.stop_reason || "Critic safety check failed."}`
        : ver
        ? "Passed pre-verification checks and forwarded candidate to the Verifier."
        : "No candidate reached verification.";
    case "Verifier":
      return ver
        ? ver.accepted
          ? `Accepted: targeted gain ${ver.targeted_gain >= 0 ? "+" : ""}${ver.targeted_gain.toFixed(4)} (95% CI [${ver.confidence_interval.lower.toFixed(4)}, ${ver.confidence_interval.upper.toFixed(4)}]), harm ${ver.harm_elsewhere.toFixed(4)}.`
          : `Rejected: ${ver.reason}`
        : "Verifier was not called because no candidate qualified.";
    default:
      return "";
  }
}

export const LiveAgentSteps: React.FC<LiveAgentStepsProps> = ({
  runId,
  runStatus,
  runDetail,
  events,
  streamError,
}) => {
  const [expanded, setExpanded] = useState<Record<string, boolean>>({
    Inspector: true,
    Verifier: true,
  });

  if (runId === null) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-6 text-sm text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
        Start a run or select a recent run first to inspect agent reasoning.
      </div>
    );
  }

  const isFinished =
    runStatus !== "" && runStatus !== "queued" && runStatus !== "running";
  const steps = buildAgentSteps(events);
  const nodeStates = derivePipelineNodeStates(events);
  const agents = ["Inspector", "Investigator", "Strategist", "Fixer", "Critic", "Verifier"] as const;

  const toggle = (name: string) =>
    setExpanded((prev) => ({ ...prev, [name]: !prev[name] }));

  return (
    <div className="space-y-4">
      <ReplayBanner runId={runId} isFinished={isFinished} />
      <AgentPipelineDiagram events={events} />
      <RealProgressBar events={events} runStatus={runStatus} />

      {streamError && (
        <div
          role="alert"
          className="rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-800 dark:border-amber-800 dark:bg-amber-950/60 dark:text-amber-200"
        >
          {streamError}
        </div>
      )}

      <section className="space-y-3" aria-label="Agent reasoning cards">
        <h2 className="text-lg font-semibold">Agent Reasoning (Run #{runId})</h2>
        {agents.map((agent) => {
          const isOpen = Boolean(expanded[agent]);
          const state = nodeStates[agent];
          const why = buildAgentWhy(agent, runDetail);
          return (
            <div
              key={agent}
              className="rounded-lg border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900"
            >
              <button
                type="button"
                aria-expanded={isOpen}
                onClick={() => toggle(agent)}
                className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left transition-colors hover:bg-slate-50 dark:hover:bg-slate-800/50"
              >
                <div className="flex items-center gap-2.5">
                  <span
                    aria-hidden="true"
                    className={`h-2.5 w-2.5 rounded-full ${
                      state === "running"
                        ? "bg-indigo-500 animate-pulse"
                        : state === "succeeded"
                        ? "bg-emerald-500"
                        : state === "failed"
                        ? "bg-rose-500"
                        : "bg-slate-300 dark:bg-slate-600"
                    }`}
                  />
                  <span className="font-semibold text-slate-900 dark:text-slate-100">{agent}</span>
                  <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[11px] font-medium capitalize text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                    {state}
                  </span>
                </div>
                <span className="text-xs text-slate-500">{isOpen ? "Hide" : "Details"}</span>
              </button>

              {isOpen && (
                <div className="border-t border-slate-100 px-4 py-3 text-sm dark:border-slate-800">
                  <p className="mb-3 rounded-md bg-slate-50 px-3 py-2 text-xs text-slate-700 dark:bg-slate-950/60 dark:text-slate-300">
                    <span className="font-semibold">Why: </span>
                    {why}
                  </p>

                  {agent === "Inspector" && runDetail && (
                    <div className="space-y-2 text-xs">
                      {runDetail.findings.length === 0 ? (
                        <p className="text-slate-500">No findings flagged.</p>
                      ) : (
                        runDetail.findings.map((f, i) => (
                          <div
                            key={`${f.failure_type}-${i}`}
                            className="rounded border border-slate-200 p-2.5 dark:border-slate-800"
                          >
                            <div className="font-semibold">{f.failure_type}</div>
                            <div className="mt-1 text-slate-600 dark:text-slate-400">
                              severity {f.severity.toFixed(2)} • n={f.sample_size} •{" "}
                              {Math.round(f.confidence_interval.level * 100)}% CI [
                              {f.confidence_interval.lower.toFixed(4)},{" "}
                              {f.confidence_interval.upper.toFixed(4)}]
                              {f.affected_group ? ` • group: ${f.affected_group}` : ""}
                            </div>
                          </div>
                        ))
                      )}
                    </div>
                  )}

                  {agent === "Investigator" && runDetail && (
                    <div className="space-y-1.5 text-xs text-slate-700 dark:text-slate-300">
                      <p>
                        <span className="font-medium">Diagnosis keys:</span>{" "}
                        {Object.keys(runDetail.diagnosis).length > 0
                          ? Object.keys(runDetail.diagnosis).join(", ")
                          : "none"}
                      </p>
                      {runDetail.findings.some((f) => Object.keys(f.per_class_rates).length > 0) && (
                        <p>
                          <span className="font-medium">Per-class rates:</span>{" "}
                          {JSON.stringify(
                            runDetail.findings.find((f) => Object.keys(f.per_class_rates).length > 0)
                              ?.per_class_rates
                          )}
                        </p>
                      )}
                    </div>
                  )}

                  {agent === "Strategist" && runDetail && (
                    <div className="text-xs text-slate-700 dark:text-slate-300">
                      <p>
                        Chooser used:{" "}
                        <span className="font-mono font-semibold">{runDetail.chooser_used || "—"}</span>
                      </p>
                      {runDetail.chooser_used === "fixed_playbook_fallback" && (
                        <p className="mt-1 text-amber-700 dark:text-amber-300">
                          Fallback active: the fixed playbook chose the action because no saved learned
                          chooser was loaded.
                        </p>
                      )}
                    </div>
                  )}

                  {agent === "Fixer" && runDetail && (
                    <div className="overflow-x-auto">
                      {runDetail.attempts.length === 0 ? (
                        <p className="text-xs text-slate-500">No repair attempts recorded.</p>
                      ) : (
                        <table className="min-w-full divide-y divide-slate-200 text-xs dark:divide-slate-800">
                          <thead>
                            <tr className="text-left text-slate-500">
                              <th className="py-1.5 pr-3">Action</th>
                              <th className="py-1.5 pr-3">Status</th>
                              <th className="py-1.5 pr-3">Val Δ (target)</th>
                              <th className="py-1.5 pr-3">Val Δ (overall)</th>
                              <th className="py-1.5 pr-3">Reward</th>
                              <th className="py-1.5">Time</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                            {runDetail.attempts.map((a, idx) => (
                              <tr key={`${a.action_id}-${idx}`}>
                                <td className="py-1.5 pr-3 font-mono">{a.action_id}</td>
                                <td className="py-1.5 pr-3">{a.status}</td>
                                <td className="py-1.5 pr-3 font-mono">
                                  {a.val_targeted_delta >= 0 ? "+" : ""}
                                  {a.val_targeted_delta.toFixed(4)}
                                </td>
                                <td className="py-1.5 pr-3 font-mono">
                                  {a.val_overall_delta >= 0 ? "+" : ""}
                                  {a.val_overall_delta.toFixed(4)}
                                </td>
                                <td className="py-1.5 pr-3 font-mono">{a.reward.toFixed(4)}</td>
                                <td className="py-1.5 font-mono">{a.time_cost_sec.toFixed(2)}s</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      )}
                    </div>
                  )}

                  {agent === "Verifier" && runDetail?.verification_result && (
                    <div className="space-y-1.5 text-xs text-slate-700 dark:text-slate-300">
                      <p>
                        <span className="font-medium">Reason:</span>{" "}
                        {runDetail.verification_result.reason}
                      </p>
                      <p className="font-mono">
                        Thresholds: {JSON.stringify(runDetail.verification_result.thresholds_used)}
                      </p>
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </section>

      <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h3 className="text-base font-semibold">Event Timeline (Run #{runId})</h3>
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
                className="mm-slide-in flex items-start gap-3 rounded-md border border-slate-200 p-3 dark:border-slate-800"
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
                          className="rounded bg-indigo-50 px-1.5 py-0.5 font-mono text-xs text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300"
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
