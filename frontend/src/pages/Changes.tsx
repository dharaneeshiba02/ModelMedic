import React, { useEffect, useRef, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { approveRun, formatClientError, rejectRun } from "../api/client";
import type { RunDetailResponse } from "../types/events";
import { CountUpNumber } from "../components/CountUpNumber";
import { DataStoryCard } from "../components/DataStoryCard";
import { StatusBadge } from "../components/StatusBadge";
import type { DataStorySection } from "../types/events";

export interface ParsedMetricRow {
  rawKey: string;
  group: string;
  metric: string;
  before: number | null;
  after: number | null;
}

export function parseMetricKey(key: string): { group: string; metric: string } {
  const match = /^group:([^:]+):(.+)$/.exec(key);
  if (match) {
    return { group: match[1], metric: match[2] };
  }
  return { group: "Overall", metric: key };
}

export function buildGroupChartRows(
  beforeMap: Record<string, number>,
  afterMap: Record<string, number>
): ParsedMetricRow[] {
  const keys = Array.from(new Set([...Object.keys(beforeMap), ...Object.keys(afterMap)]));
  return keys.map((rawKey) => {
    const { group, metric } = parseMetricKey(rawKey);
    return {
      rawKey,
      group,
      metric,
      before: rawKey in beforeMap ? beforeMap[rawKey] : null,
      after: rawKey in afterMap ? afterMap[rawKey] : null,
    };
  });
}

export function formatSuspectRowIds(ids?: number[] | null): {
  total: number;
  shown: number[];
  truncated: boolean;
} {
  const list = Array.isArray(ids) ? ids : [];
  return {
    total: list.length,
    shown: list.slice(0, 10),
    truncated: list.length > 10,
  };
}

interface ChangesProps {
  run: RunDetailResponse | null;
  dataStory?: DataStorySection[];
  onRunUpdated: () => Promise<void> | void;
}

export const Changes: React.FC<ChangesProps> = ({ run, dataStory, onRunUpdated }) => {
  const [reviewer, setReviewer] = useState("reviewer");
  const [notes, setNotes] = useState("");
  const [confirmKind, setConfirmKind] = useState<"approve" | "reject" | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionSuccess, setActionSuccess] = useState<string | null>(null);
  const heroRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (run && run.status !== "queued" && run.status !== "running") {
      heroRef.current?.scrollIntoView?.({ behavior: "smooth", block: "nearest" });
    }
  }, [run?.status, run?.run_id]);

  if (!run) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-6 text-sm text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
        Start or select a run to inspect before/after changes and approval status.
      </div>
    );
  }

  const showApprovalControls = run.approval.decision === "pending";

  const chartRows = buildGroupChartRows(
    run.changes?.group_metrics_before ?? {},
    run.changes?.group_metrics_after ?? {}
  ).map((row) => ({
    label: row.group === "Overall" ? row.metric : `${row.group} (${row.metric})`,
    before: row.before ?? 0,
    after: row.after ?? 0,
  }));

  const vr = run.verification_result;
  const ci = vr?.confidence_interval;
  const harmLimit =
    typeof vr?.thresholds_used?.max_harm_tolerance === "number"
      ? vr.thresholds_used.max_harm_tolerance
      : null;

  // CI bar scaling across [-0.25, +0.35] or data range
  const ciMin = ci ? Math.min(-0.05, ci.lower - 0.02) : -0.05;
  const ciMax = ci ? Math.max(0.15, ci.upper + 0.02) : 0.15;
  const ciSpan = Math.max(0.01, ciMax - ciMin);
  const toPct = (v: number) => Math.max(0, Math.min(100, ((v - ciMin) / ciSpan) * 100));

  const handleDecision = async (kind: "approve" | "reject") => {
    if (submitting) return;
    setSubmitting(true);
    setActionError(null);
    setActionSuccess(null);
    try {
      const body = {
        reviewer: reviewer.trim() || "reviewer",
        ...(notes.trim() ? { notes: notes.trim() } : {}),
      };
      const resp =
        kind === "approve" ? await approveRun(run.run_id, body) : await rejectRun(run.run_id, body);
      setActionSuccess(`Recorded ${resp.decision} by ${resp.reviewer}.`);
      setConfirmKind(null);
      await onRunUpdated();
    } catch (err) {
      setActionError(formatClientError(err, "Failed to record decision."));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-6">
      <DataStoryCard sections={dataStory} />
      <section
        ref={heroRef}
        className="mm-slide-in rounded-lg border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-lg font-semibold">Changes &amp; Verification (Run #{run.run_id})</h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Demo only: single seed, synthetic data, not benchmark evidence.
            </p>
          </div>
          <StatusBadge status={run.changes.display_status || run.status} />
        </div>

        <dl className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-md border border-slate-200 p-3 dark:border-slate-800">
            <dt className="text-xs text-slate-500 dark:text-slate-400">Submitted Candidate</dt>
            <dd className="mt-1 font-mono text-sm font-medium">
              {run.changes?.submitted_candidate_id ?? run.accepted_repair ?? "None"}
            </dd>
          </div>
          <div className="rounded-md border border-slate-200 p-3 dark:border-slate-800">
            <dt className="text-xs text-slate-500 dark:text-slate-400">Targeted Gain</dt>
            <dd className="mt-1 font-mono text-sm font-semibold">
              {run.changes?.targeted_gain !== null && run.changes?.targeted_gain !== undefined ? (
                <CountUpNumber value={run.changes.targeted_gain} decimals={4} signed />
              ) : (
                "—"
              )}
            </dd>
            {ci && (
              <dd className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                {Math.round(ci.level * 100)}% CI: [{ci.lower.toFixed(4)}, {ci.upper.toFixed(4)}]
              </dd>
            )}
          </div>
          <div className="rounded-md border border-slate-200 p-3 dark:border-slate-800">
            <dt className="text-xs text-slate-500 dark:text-slate-400">Harm Elsewhere</dt>
            <dd className="mt-1 font-mono text-sm font-semibold">
              {run.changes?.harm_elsewhere !== null && run.changes?.harm_elsewhere !== undefined ? (
                <CountUpNumber value={run.changes.harm_elsewhere} decimals={4} />
              ) : (
                "—"
              )}
            </dd>
            {harmLimit !== null && (
              <dd className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                Limit: {harmLimit.toFixed(4)}
              </dd>
            )}
          </div>
          <div className="rounded-md border border-slate-200 p-3 dark:border-slate-800">
            <dt className="text-xs text-slate-500 dark:text-slate-400">Chooser Used</dt>
            <dd className="mt-1 font-mono text-sm font-medium">
              {run.chooser_used}
              {run.chooser_used === "fixed_playbook_fallback" && (
                <span className="ml-1.5 rounded bg-amber-100 px-1.5 py-0.5 text-[11px] text-amber-800 dark:bg-amber-900/50 dark:text-amber-200">
                  fallback
                </span>
              )}
            </dd>
          </div>
        </dl>

        {ci && run.changes.targeted_gain !== null && (
          <div className="mt-4 rounded-md border border-slate-200 p-3 dark:border-slate-800">
            <div className="mb-1.5 flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
              <span>Gain &amp; {Math.round(ci.level * 100)}% Confidence Interval</span>
              <span className="font-mono">0.0000 baseline</span>
            </div>
            <div className="relative h-6 w-full rounded bg-slate-100 dark:bg-slate-800">
              <div
                aria-hidden="true"
                className="absolute bottom-0 top-0 w-0.5 bg-slate-400 dark:bg-slate-500"
                style={{ left: `${toPct(0)}%` }}
              />
              <div
                className="absolute top-2 h-2 rounded bg-indigo-500/70"
                style={{
                  left: `${toPct(ci.lower)}%`,
                  width: `${Math.max(2, toPct(ci.upper) - toPct(ci.lower))}%`,
                }}
              />
              <div
                className="absolute top-1.5 h-3 w-3 -translate-x-1/2 rounded-full border-2 border-white bg-indigo-700 shadow dark:border-slate-900"
                style={{ left: `${toPct(run.changes.targeted_gain)}%` }}
              />
            </div>
          </div>
        )}

        <div className="mt-4 rounded-md bg-slate-50 p-3 text-sm dark:bg-slate-950/60">
          <span className="font-medium">Reason: </span>
          <span>{run.changes?.reason || run.stop_reason || "—"}</span>
        </div>
      </section>

      {(run.approval.decision === "approved" || run.approval.decision === "rejected") && (
        <section
          className={`rounded-lg border p-4 text-sm ${
            run.approval.decision === "approved"
              ? "border-emerald-300 bg-emerald-50/70 text-emerald-900 dark:border-emerald-800 dark:bg-emerald-950/40 dark:text-emerald-100"
              : "border-amber-300 bg-amber-50/70 text-amber-900 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-100"
          }`}
        >
          <div className="font-semibold">
            {run.approval.decision === "approved"
              ? "Accepted and approved by reviewer"
              : "Accepted but rejected by reviewer"}
          </div>
          <p className="mt-1 text-xs opacity-90">
            Reviewer: {run.approval.reviewer ?? "—"}
            {run.approval.decided_at ? ` • ${new Date(run.approval.decided_at).toLocaleString()}` : ""}
            {run.approval.notes ? ` • Notes: ${run.approval.notes}` : ""}
          </p>
        </section>
      )}

      <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h3 className="text-base font-semibold">Before / After Group Comparison</h3>
        {chartRows.length === 0 ? (
          <p className="mt-2 text-sm text-slate-500 dark:text-slate-400">
            No vault group metrics recorded for this run.
          </p>
        ) : (
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartRows} margin={{ top: 10, right: 20, left: 0, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.25} />
                <XAxis dataKey="label" tick={{ fontSize: 12 }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 12 }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="before" name="Before" fill="#94a3b8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="after" name="After" fill="#4f46e5" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </section>

      {run.findings.length > 0 && (
        <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h3 className="text-base font-semibold">Findings &amp; Suspect Rows</h3>
          <div className="mt-3 space-y-3">
            {run.findings.map((f, idx) => {
              const suspects = formatSuspectRowIds(f.suspect_row_ids);
              const fci = f.confidence_interval;
              return (
                <div
                  key={`${f.failure_type}-${idx}`}
                  className="rounded-md border border-slate-200 p-3 text-sm dark:border-slate-800"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-medium">{f.failure_type}</span>
                    <span className="text-xs text-slate-500 dark:text-slate-400">
                      severity: {f.severity.toFixed(2)} • n={f.sample_size} •{" "}
                      {Math.round(fci.level * 100)}% CI: [{fci.lower.toFixed(3)},{" "}
                      {fci.upper.toFixed(3)}]
                      {f.affected_group ? ` • group: ${f.affected_group}` : ""}
                    </span>
                  </div>
                  {suspects.total > 0 && (
                    <p className="mt-1.5 font-mono text-xs text-slate-600 dark:text-slate-400">
                      Suspect row IDs ({suspects.total} total): [{suspects.shown.join(", ")}
                      {suspects.truncated ? ", ..." : ""}]
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        </section>
      )}

      {showApprovalControls && (
        <section className="rounded-lg border border-emerald-300 bg-emerald-50/50 p-5 shadow-sm dark:border-emerald-900 dark:bg-emerald-950/20">
          <h3 className="text-base font-semibold">Human Approval</h3>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Approving records your decision only; no model is deployed or overwritten automatically.
          </p>

          {actionError && (
            <div
              role="alert"
              className="mt-3 rounded-md border border-rose-300 bg-rose-50 px-3 py-2 text-sm text-rose-800 dark:border-rose-800 dark:bg-rose-950/60 dark:text-rose-200"
            >
              {actionError}
            </div>
          )}
          {actionSuccess && (
            <div className="mt-3 rounded-md border border-emerald-300 bg-emerald-50 px-3 py-2 text-sm text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950/60 dark:text-emerald-200">
              {actionSuccess}
            </div>
          )}

          <div className="mt-3 grid gap-3 sm:grid-cols-2">
            <div>
              <label htmlFor="reviewer-input" className="block text-xs font-medium">
                Reviewer
              </label>
              <input
                id="reviewer-input"
                type="text"
                value={reviewer}
                onChange={(e) => setReviewer(e.target.value)}
                className="mt-1 block w-full rounded-md border border-slate-300 bg-white px-3 py-1.5 text-sm dark:border-slate-700 dark:bg-slate-950"
              />
            </div>
            <div>
              <label htmlFor="approval-notes-input" className="block text-xs font-medium">
                Notes (optional)
              </label>
              <input
                id="approval-notes-input"
                type="text"
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Verified group gains and harm bounds"
                className="mt-1 block w-full rounded-md border border-slate-300 bg-white px-3 py-1.5 text-sm dark:border-slate-700 dark:bg-slate-950"
              />
            </div>
          </div>

          {confirmKind === null ? (
            <div className="mt-4 flex gap-3">
              <button
                type="button"
                disabled={submitting}
                onClick={() => setConfirmKind("approve")}
                className="rounded-md bg-emerald-600 px-4 py-2 text-sm font-medium text-white transition-all hover:bg-emerald-700 active:scale-[0.98] disabled:opacity-50"
              >
                Approve
              </button>
              <button
                type="button"
                disabled={submitting}
                onClick={() => setConfirmKind("reject")}
                className="rounded-md bg-rose-600 px-4 py-2 text-sm font-medium text-white transition-all hover:bg-rose-700 active:scale-[0.98] disabled:opacity-50"
              >
                Reject
              </button>
            </div>
          ) : (
            <div className="mt-4 flex flex-wrap items-center gap-3 rounded-md border border-slate-300 bg-white p-3 text-sm dark:border-slate-700 dark:bg-slate-900">
              <span>
                Confirm <strong>{confirmKind}</strong> for Run #{run.run_id}?
              </span>
              <button
                type="button"
                disabled={submitting}
                onClick={() => void handleDecision(confirmKind)}
                className={`rounded-md px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-50 ${
                  confirmKind === "approve"
                    ? "bg-emerald-600 hover:bg-emerald-700"
                    : "bg-rose-600 hover:bg-rose-700"
                }`}
              >
                {submitting ? "Recording..." : `Confirm ${confirmKind}`}
              </button>
              <button
                type="button"
                disabled={submitting}
                onClick={() => setConfirmKind(null)}
                className="rounded-md border border-slate-300 px-3 py-1.5 text-xs font-medium hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
              >
                Cancel
              </button>
            </div>
          )}
        </section>
      )}
    </div>
  );
};
