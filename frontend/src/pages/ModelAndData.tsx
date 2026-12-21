import React, { useEffect, useState } from "react";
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
import { formatClientError, getRunOverview } from "../api/client";
import type { RunOverviewResponse } from "../types/events";
import { DataStoryCard } from "../components/DataStoryCard";
import { buildGroupChartRows } from "./Changes";

interface ModelAndDataProps {
  runId: number | null;
}

const SPLIT_COLORS: Record<string, string> = {
  train: "bg-indigo-600",
  validation: "bg-sky-500",
  vault: "bg-emerald-600",
  test: "bg-slate-400",
};

export const ModelAndData: React.FC<ModelAndDataProps> = ({ runId }) => {
  const [overview, setOverview] = useState<RunOverviewResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (runId === null) {
      setOverview(null);
      return;
    }
    let cancelled = false;
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const data = await getRunOverview(runId!);
        if (!cancelled) setOverview(data);
      } catch (err) {
        if (!cancelled) setError(formatClientError(err, "Failed to load run overview."));
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, [runId]);

  if (runId === null) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-6 text-sm text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
        Start or select a run to inspect its model and dataset summary.
      </div>
    );
  }

  if (loading) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-6 text-sm text-slate-500 dark:border-slate-800 dark:bg-slate-900">
        Loading model and data overview...
      </div>
    );
  }

  if (error) {
    return (
      <div
        role="alert"
        className="rounded-md border border-rose-300 bg-rose-50 px-4 py-3 text-sm text-rose-800 dark:border-rose-800 dark:bg-rose-950/60 dark:text-rose-200"
      >
        {error}
      </div>
    );
  }

  if (!overview) return null;

  const totalRows = Math.max(
    1,
    Object.values(overview.split_sizes).reduce((a, b) => a + b, 0) || overview.dataset_row_count
  );
  const groupRows = buildGroupChartRows(
    overview.group_metrics_before,
    overview.group_metrics_after
  ).map((row) => ({
    label: row.group === "Overall" ? row.metric : `${row.group} (${row.metric})`,
    before: row.before ?? 0,
    after: row.after ?? 0,
  }));

  const dataHealthSummary =
    overview.detectors.length === 0
      ? "No data or model failures were flagged by detectors on this run."
      : `Detectors flagged ${overview.detectors.length} issue(s)${
          overview.noise_rate_estimate !== null
            ? ` including an estimated noise rate of ${(overview.noise_rate_estimate * 100).toFixed(1)}%`
            : ""
        }${
          overview.suspect_rows_count > 0
            ? ` (${overview.suspect_rows_count} suspect training/validation row(s))`
            : ""
        }. Holdout rows are never exposed.`;

  return (
    <div className="space-y-6">
      <DataStoryCard sections={overview.data_story} />
      <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h2 className="text-lg font-semibold">Data Health &amp; Overview (Run #{overview.run_id})</h2>
        <p className="mt-1.5 rounded-md bg-slate-50 px-3 py-2 text-sm text-slate-700 dark:bg-slate-950/60 dark:text-slate-300">
          {dataHealthSummary}
        </p>

        <dl className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4 text-sm">
          <div className="rounded-md border border-slate-200 p-3 dark:border-slate-800">
            <dt className="text-xs text-slate-500">Model</dt>
            <dd className="mt-1 font-mono font-medium">{overview.model_name || "—"}</dd>
            <dd className="text-xs text-slate-500">
              {overview.model_family} • {overview.adapter_level}
            </dd>
          </div>
          <div className="rounded-md border border-slate-200 p-3 dark:border-slate-800">
            <dt className="text-xs text-slate-500">Dataset</dt>
            <dd className="mt-1 font-mono font-medium">{overview.dataset_name || "—"}</dd>
            <dd className="text-xs text-slate-500">
              {overview.dataset_row_count.toLocaleString()} rows • {overview.dataset_col_count} cols
            </dd>
          </div>
          <div className="rounded-md border border-slate-200 p-3 dark:border-slate-800">
            <dt className="text-xs text-slate-500">Target / Sensitive</dt>
            <dd className="mt-1 font-mono font-medium">{overview.target_column ?? "—"}</dd>
            <dd className="text-xs text-slate-500">
              {overview.sensitive_columns.length > 0
                ? overview.sensitive_columns.join(", ")
                : "none"}
            </dd>
          </div>
          <div className="rounded-md border border-slate-200 p-3 dark:border-slate-800">
            <dt className="text-xs text-slate-500">Noise Rate Estimate</dt>
            <dd className="mt-1 font-mono font-medium">
              {overview.noise_rate_estimate !== null
                ? `${(overview.noise_rate_estimate * 100).toFixed(1)}%`
                : "—"}
            </dd>
            <dd className="text-xs text-slate-500">
              Suspect rows: {overview.suspect_rows_count}
            </dd>
          </div>
        </dl>

        {overview.scenario_description && (
          <p className="mt-3 text-xs text-slate-500 dark:text-slate-400">
            Scenario: {overview.scenario_description}
          </p>
        )}
      </section>

      <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-base font-semibold">Four-Way Split Sizes</h3>
          <span className="text-xs text-slate-500">
            {overview.split_sizes_exact ? "Exact counts" : "Estimated (50/15/20/15 split ratios)"}
          </span>
        </div>
        <div className="mt-3 flex h-4 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
          {Object.entries(overview.split_sizes).map(([name, count]) => (
            <div
              key={name}
              title={`${name}: ${count}`}
              className={`${SPLIT_COLORS[name] ?? "bg-slate-500"} h-full`}
              style={{ width: `${(count / totalRows) * 100}%` }}
            />
          ))}
        </div>
        <div className="mt-3 grid gap-2 sm:grid-cols-4 text-xs">
          {Object.entries(overview.split_sizes).map(([name, count]) => (
            <div key={name} className="flex items-center gap-2">
              <span className={`h-2.5 w-2.5 rounded-full ${SPLIT_COLORS[name] ?? "bg-slate-500"}`} />
              <span className="capitalize font-medium">{name}</span>
              <span className="ml-auto font-mono">{count.toLocaleString()}</span>
            </div>
          ))}
        </div>
      </section>

      {overview.top_features.length > 0 && (
        <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h3 className="text-base font-semibold">Top Features</h3>
          <div className="mt-3 flex flex-wrap gap-2">
            {overview.top_features.map((feat, i) => (
              <span
                key={feat}
                className="rounded-md border border-indigo-200 bg-indigo-50 px-2.5 py-1 font-mono text-xs font-medium text-indigo-800 dark:border-indigo-900 dark:bg-indigo-950/50 dark:text-indigo-200"
              >
                #{i + 1} {feat}
              </span>
            ))}
          </div>
        </section>
      )}

      <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h3 className="text-base font-semibold">Per-Group Accuracy (Before / After Verification)</h3>
        {groupRows.length === 0 ? (
          <p className="mt-2 text-sm text-slate-500">
            No post-verification group metrics recorded yet.
          </p>
        ) : (
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={groupRows} margin={{ top: 10, right: 20, left: 0, bottom: 20 }}>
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

      <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h3 className="text-base font-semibold">Detector Findings</h3>
        {overview.detectors.length === 0 ? (
          <p className="mt-2 text-sm text-slate-500">No findings flagged.</p>
        ) : (
          <div className="mt-3 overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-xs dark:divide-slate-800">
              <thead>
                <tr className="text-left uppercase text-slate-500">
                  <th className="py-2 pr-4">Failure Type</th>
                  <th className="py-2 pr-4">Group</th>
                  <th className="py-2 pr-4">Severity</th>
                  <th className="py-2 pr-4">Sample Size</th>
                  <th className="py-2">CI</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {overview.detectors.map((f, i) => (
                  <tr key={`${f.failure_type}-${i}`}>
                    <td className="py-2 pr-4 font-mono">{f.failure_type}</td>
                    <td className="py-2 pr-4">{f.affected_group ?? "—"}</td>
                    <td className="py-2 pr-4 font-mono">{f.severity.toFixed(2)}</td>
                    <td className="py-2 pr-4 font-mono">{f.sample_size}</td>
                    <td className="py-2 font-mono">
                      [{f.confidence_interval.lower.toFixed(4)},{" "}
                      {f.confidence_interval.upper.toFixed(4)}]
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {overview.suspect_row_ids_preview.length > 0 && (
          <p className="mt-3 font-mono text-xs text-slate-500">
            Suspect row IDs preview ({overview.suspect_rows_count} total): [
            {overview.suspect_row_ids_preview.join(", ")}
            {overview.suspect_rows_count > 10 ? ", ..." : ""}]
          </p>
        )}
      </section>
    </div>
  );
};
