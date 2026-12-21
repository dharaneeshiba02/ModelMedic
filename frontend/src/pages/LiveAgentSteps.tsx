import React, { useEffect, useState } from "react";
import { approveRun, formatClientError, rejectRun } from "../api/client";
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
  paceMs?: number;
  onRunUpdated?: () => Promise<void> | void;
}

const STATUS_DOT: Record<string, string> = {
  started: "bg-indigo-500 animate-pulse",
  succeeded: "bg-emerald-500",
  failed: "bg-rose-500",
};

function prefersReducedMotion(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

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
      const primary =
        typeof diag.primary_failure === "string"
          ? diag.primary_failure
          : findings[0]?.failure_type ?? "none";
      const top = Array.isArray(diag.top_features)
        ? diag.top_features.map(String).slice(0, 5)
        : [];
      return `Primary failure identified as ${primary}${
        top.length ? `; top features: ${top.join(", ")}` : ""
      }.`;
    }
    case "Strategist": {
      const chooser = detail.chooser_used || "unknown";
      const isFallback = chooser === "fixed_playbook_fallback";
      return `Selected using ${chooser}${
        isFallback ? " (no saved learned chooser found, so the fixed playbook ran)" : ""
      }. Candidate submitted: ${detail.changes.submitted_candidate_id ?? "none"}.`;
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
          ? `Accepted: targeted gain ${ver.targeted_gain >= 0 ? "+" : ""}${ver.targeted_gain.toFixed(
              4
            )} (95% CI [${ver.confidence_interval.lower.toFixed(
              4
            )}, ${ver.confidence_interval.upper.toFixed(4)}]), harm ${ver.harm_elsewhere.toFixed(
              4
            )}.`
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
  paceMs = 800,
  onRunUpdated,
}) => {
  const [expanded, setExpanded] = useState<Record<string, boolean>>({
    Inspector: true,
    Verifier: true,
  });
  const [visibleCount, setVisibleCount] = useState<number>(() =>
    prefersReducedMotion() ? events.length : Math.min(1, events.length)
  );
  const [skipped, setSkipped] = useState<boolean>(prefersReducedMotion);
  const [showFullDetails, setShowFullDetails] = useState<boolean>(false);
  const [deciding, setDeciding] = useState<boolean>(false);
  const [decisionMsg, setDecisionMsg] = useState<string | null>(null);

  // Reset player state when switching runs
  useEffect(() => {
    const reduced = prefersReducedMotion();
    setSkipped(reduced);
    setShowFullDetails(false);
    setDecisionMsg(null);
    setVisibleCount(reduced ? events.length : Math.min(1, events.length));
  }, [runId]);

  // Honest display-only pacing queue (uses setTimeout, NEVER setInterval or fake progress)
  useEffect(() => {
    if (skipped || prefersReducedMotion()) {
      setVisibleCount(events.length);
      return;
    }
    if (events.length === 0) {
      setVisibleCount(0);
      return;
    }
    if (visibleCount === 0) {
      setVisibleCount(1);
      return;
    }
    if (visibleCount < events.length) {
      const timer = setTimeout(() => {
        setVisibleCount((prev) => Math.min(events.length, prev + 1));
      }, paceMs);
      return () => clearTimeout(timer);
    }
  }, [events.length, visibleCount, skipped, paceMs]);

  if (runId === null) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-6 text-sm text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
        Start a run or select a recent run first to inspect agent reasoning.
      </div>
    );
  }

  const effectiveStatus = runDetail?.status ?? runStatus;
  const isFinished =
    effectiveStatus !== "" && effectiveStatus !== "queued" && effectiveStatus !== "running";
  const clampedCount = Math.min(visibleCount, events.length);
  const visibleEvents = events.slice(0, clampedCount);
  const currentEvent = visibleEvents.length > 0 ? visibleEvents[visibleEvents.length - 1] : null;
  const playbackComplete = events.length === 0 ? isFinished : clampedCount >= events.length;
  const isVetoOrFailed =
    effectiveStatus === "critic_veto" ||
    effectiveStatus === "failed" ||
    currentEvent?.payload?.agent_status === "failed";
  const canApprove =
    playbackComplete && isFinished && runDetail?.approval?.decision === "pending";

  const steps = buildAgentSteps(events);
  const nodeStates = derivePipelineNodeStates(visibleEvents);
  const agents = [
    "Inspector",
    "Investigator",
    "Strategist",
    "Fixer",
    "Critic",
    "Verifier",
  ] as const;

  const toggle = (name: string) =>
    setExpanded((prev) => ({ ...prev, [name]: !prev[name] }));

  const handleQuickDecision = async (kind: "approve" | "reject") => {
    if (deciding || !runDetail) return;
    setDeciding(true);
    setDecisionMsg(null);
    try {
      const body = { reviewer: "reviewer" };
      const resp =
        kind === "approve"
          ? await approveRun(runDetail.run_id, body)
          : await rejectRun(runDetail.run_id, body);
      setDecisionMsg(`Recorded ${resp.decision} by ${resp.reviewer}.`);
      await onRunUpdated?.();
    } catch (err) {
      setDecisionMsg(formatClientError(err, "Failed to record decision."));
    } finally {
      setDeciding(false);
    }
  };

  return (
    <div className="space-y-4">
      <ReplayBanner runId={runId} isFinished={isFinished} />
      <AgentPipelineDiagram events={visibleEvents} />
      <RealProgressBar events={visibleEvents} runStatus={effectiveStatus} />

      {streamError && (
        <div
          role="alert"
          className="rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-800 dark:border-amber-800 dark:bg-amber-950/60 dark:text-amber-200"
        >
          {streamError}
        </div>
      )}

      {!showFullDetails ? (
        <section
          data-testid="run-player-focus-card"
          className={`mm-slide-in rounded-xl border p-6 shadow-sm transition-colors ${
            isVetoOrFailed
              ? "border-rose-300 bg-rose-50/40 dark:border-rose-800 dark:bg-rose-950/20"
              : "border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900"
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-medium uppercase tracking-wide text-slate-500 dark:text-slate-400">
              Showing events as they arrived
            </span>
            <div className="flex items-center gap-2">
              {clampedCount < events.length && (
                <button
                  type="button"
                  onClick={() => {
                    setSkipped(true);
                    setVisibleCount(events.length);
                  }}
                  className="rounded-md border border-slate-300 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
                >
                  Skip animation
                </button>
              )}
              {currentEvent && (
                <span className="font-mono text-xs text-slate-500 dark:text-slate-400">
                  seq #{currentEvent.seq_no} ({clampedCount}/{events.length})
                </span>
              )}
            </div>
          </div>

          {currentEvent === null ? (
            <div className="mt-4">
              <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
                {isFinished ? `Run #${runId} (${effectiveStatus})` : "Queued"}
              </h2>
              <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
                {isFinished
                  ? "No live events were recorded for this run."
                  : "Waiting for the first backend agent event..."}
              </p>
            </div>
          ) : (
            <div key={currentEvent.seq_no} className="mm-slide-in mt-4 space-y-3">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  aria-hidden="true"
                  className={`h-3 w-3 rounded-full ${
                    STATUS_DOT[String(currentEvent.payload?.agent_status ?? "")] ??
                    "bg-slate-400"
                  }`}
                />
                <h2 className="text-xl font-bold text-slate-900 dark:text-slate-100">
                  {currentEvent.agent}
                </h2>
                <span className="rounded bg-slate-100 px-2 py-0.5 text-xs font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                  {String(currentEvent.payload?.agent_status ?? currentEvent.event_type)}
                </span>
                <span className="ml-auto font-mono text-xs text-slate-500">
                  {new Date(currentEvent.timestamp).toLocaleTimeString()}
                </span>
              </div>
              <p className="text-sm text-slate-800 dark:text-slate-200">
                {currentEvent.status_text}
              </p>
              {Array.isArray(currentEvent.payload?.top_features) &&
                currentEvent.payload.top_features.length > 0 && (
                  <div className="flex flex-wrap gap-1.5">
                    {currentEvent.payload.top_features.map((feat) => (
                      <span
                        key={String(feat)}
                        className="rounded bg-indigo-50 px-2 py-0.5 font-mono text-xs text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300"
                      >
                        {String(feat)}
                      </span>
                    ))}
                  </div>
                )}
              {runDetail && (
                <p className="rounded-md bg-slate-50 px-3 py-2 text-xs text-slate-700 dark:bg-slate-950/60 dark:text-slate-300">
                  <span className="font-semibold">Why: </span>
                  {buildAgentWhy(currentEvent.agent, runDetail)}
                </p>
              )}
            </div>
          )}

          {decisionMsg && (
            <p className="mt-3 text-xs font-medium text-emerald-700 dark:text-emerald-300">
              {decisionMsg}
            </p>
          )}

          {playbackComplete && isFinished && (
            <div className="mt-6 flex flex-wrap items-center gap-3 border-t border-slate-100 pt-4 dark:border-slate-800">
              <button
                type="button"
                data-testid="view-full-results-btn"
                onClick={() => setShowFullDetails(true)}
                className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-indigo-700"
              >
                View full results
              </button>
              {canApprove && (
                <>
                  <button
                    type="button"
                    disabled={deciding}
                    onClick={() => void handleQuickDecision("approve")}
                    className="rounded-md bg-emerald-600 px-4 py-2 text-sm font-medium text-white hover:bg-emerald-700 disabled:opacity-50"
                  >
                    Approve
                  </button>
                  <button
                    type="button"
                    disabled={deciding}
                    onClick={() => void handleQuickDecision("reject")}
                    className="rounded-md bg-rose-600 px-4 py-2 text-sm font-medium text-white hover:bg-rose-700 disabled:opacity-50"
                  >
                    Reject
                  </button>
                </>
              )}
            </div>
          )}
        </section>
      ) : (
        <div className="mm-slide-in space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold">Detailed Agent Reasoning (Run #{runId})</h2>
            <button
              type="button"
              onClick={() => setShowFullDetails(false)}
              className="rounded-md border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              Back to player
            </button>
          </div>

          <section className="space-y-3" aria-label="Agent reasoning cards">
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
                      <span className="font-semibold text-slate-900 dark:text-slate-100">
                        {agent}
                      </span>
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
                                    <td className="py-1.5 font-mono">
                                      {a.time_cost_sec.toFixed(2)}s
                                    </td>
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
                            Thresholds:{" "}
                            {JSON.stringify(runDetail.verification_result.thresholds_used)}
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
                No agent events recorded.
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
                    </div>
                  </li>
                ))}
              </ol>
            )}
          </section>
        </div>
      )}
    </div>
  );
};
