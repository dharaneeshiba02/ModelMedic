import React, { useState } from "react";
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
import { StatusBadge } from "../components/StatusBadge";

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
  onRunUpdated: () => Promise<void> | void;
}

export const Changes: React.FC<ChangesProps> = ({ run, onRunUpdated }) => {
  const [reviewer, setReviewer] = useState("reviewer");
  const [notes, setNotes] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionSuccess, setActionSuccess] = useState<string | null>(null);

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
      await onRunUpdated();
    } catch (err) {
      setActionError(formatClientError(err, "Failed to record decision."));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-6">
      <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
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
            <dd className="mt-1 font-mono text-sm font-medium">
              {run.changes?.targeted_gain !== null && run.changes?.targeted_gain !== undefined
                ? run.changes.targeted_gain.toFixed(4)
                : "—"}
            </dd>
            {ci && (
              <dd className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                95% CI: [{ci.lower.toFixed(4)}, {ci.upper.toFixed(4)}]
              </dd>
            )}
          </div>
          <div className="rounded-md border border-slate-200 p-3 dark:border-slate-800">
            <dt className="text-xs text-slate-500 dark:text-slate-400">Harm Elsewhere</dt>
            <dd className="mt-1 font-mono text-sm font-medium">
              {run.changes?.harm_elsewhere !== null && run.changes?.harm_elsewhere !== undefined
                ? run.changes.harm_elsewhere.toFixed(4)
                : "—"}
            </dd>
          </div>
          <div className="rounded-md border border-slate-200 p-3 dark:border-slate-800">
            <dt className="text-xs text-slate-500 dark:text-slate-400">Chooser Used</dt>
            <dd className="mt-1 font-mono text-sm font-medium">
              {run.chooser_used || "—"}
              {run.chooser_used === "fixed_playbook_fallback" && (
                <span className="ml-1.5 rounded bg-amber-100 px-1.5 py-0.5 text-[11px] text-amber-800 dark:bg-amber-900/50 dark:text-amber-200">
                  fallback
                </span>
              )}
            </dd>
          </div>
        </dl>

        <div className="mt-4 rounded-md bg-slate-50 p-3 text-sm dark:bg-slate-950/60">
          <span className="font-medium">Reason: </span>
          <span>{run.changes?.reason || run.stop_reason || "—"}</span>
        </div>
      </section>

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
                <Bar dataKey="after" name="After" fill="#2563eb" radius={[4, 4, 0, 0]} />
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
              const fCi = f.confidence_interval;
              return (
                <div
                  key={`${f.failure_type}-${idx}`}
                  className="rounded-md border border-slate-200 p-3 text-sm dark:border-slate-800"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-medium">{f.failure_type}</span>
                    <span className="text-xs text-slate-500 dark:text-slate-400">
                      severity: {Number(f.severity).toFixed(2)} •{" "}
                      {Math.round(fCi.level * 100)}% CI: [{fCi.lower.toFixed(3)},{" "}
                      {fCi.upper.toFixed(3)}] • n={f.sample_size}
                      {f.affected_group ? ` • group: ${f.affected_group}` : ""}
                    </span>
                  </div>
                  {f.notes && (
                    <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">{f.notes}</p>
                  )}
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

          <div className="mt-4 flex gap-3">
            <button
              type="button"
              disabled={submitting}
              onClick={() => handleDecision("approve")}
              className="rounded-md bg-emerald-600 px-4 py-2 text-sm font-medium text-white hover:bg-emerald-700 disabled:opacity-50"
            >
              Approve
            </button>
            <button
              type="button"
              disabled={submitting}
              onClick={() => handleDecision("reject")}
              className="rounded-md bg-rose-600 px-4 py-2 text-sm font-medium text-white hover:bg-rose-700 disabled:opacity-50"
            >
              Reject
            </button>
          </div>
        </section>
      )}
    </div>
  );
};
