import React, { useEffect, useState } from "react";
import { formatClientError, listRuns, listScenarios, startRun } from "../api/client";
import type { AgentTopology, RunListItem, ScenarioItem } from "../types/events";
import { StatusBadge } from "../components/StatusBadge";

interface StartRunProps {
  onRunStarted: (runId: number) => void;
  onSelectRun: (runId: number) => void;
}

const TOPOLOGIES: Array<{ value: AgentTopology; label: string; hint: string }> = [
  {
    value: "sequential_6",
    label: "sequential_6",
    hint: "Inspector → Investigator → Strategist → Fixer → Critic → Verifier",
  },
  {
    value: "parallel_critic",
    label: "parallel_critic",
    hint: "Critic and validation harm check run in parallel before Verifier",
  },
  {
    value: "plain_loop",
    label: "plain_loop",
    hint: "Baseline pipeline loop with minimal lifecycle events",
  },
];

export const StartRun: React.FC<StartRunProps> = ({ onRunStarted, onSelectRun }) => {
  const [scenarios, setScenarios] = useState<ScenarioItem[]>([]);
  const [recentRuns, setRecentRuns] = useState<RunListItem[]>([]);
  const [selectedScenario, setSelectedScenario] = useState<string>("");
  const [topology, setTopology] = useState<AgentTopology>("sequential_6");
  const [seedInput, setSeedInput] = useState<string>("42");
  const [loading, setLoading] = useState<boolean>(true);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const [scenResp, runsResp] = await Promise.all([
          listScenarios(),
          listRuns(10, 0).catch((err) => {
            console.error("[ModelMedic API] Failed to load recent runs:", err);
            return { items: [], total: 0, limit: 10, offset: 0 };
          }),
        ]);
        if (cancelled) return;
        setScenarios(scenResp.items);
        if (scenResp.items.length > 0) {
          setSelectedScenario((prev) => prev || scenResp.items[0].scenario_id);
        }
        setRecentRuns(runsResp.items);
      } catch (err) {
        if (!cancelled) {
          setError(formatClientError(err, "Failed to load scenarios."));
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedScenario || submitting) return;
    setSubmitting(true);
    setError(null);
    try {
      const parsedSeed = seedInput.trim() === "" ? undefined : Number(seedInput.trim());
      if (parsedSeed !== undefined && (!Number.isInteger(parsedSeed) || parsedSeed < 0)) {
        setError("Seed must be a non-negative integer.");
        setSubmitting(false);
        return;
      }
      const resp = await startRun({
        scenario_id: selectedScenario,
        topology,
        ...(parsedSeed !== undefined ? { seed: parsedSeed } : {}),
      });
      onRunStarted(resp.run_id);
    } catch (err) {
      setError(formatClientError(err, "Failed to start run."));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-6">
      <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h2 className="text-lg font-semibold">Start a Repair Run</h2>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Small scenarios (~360 rows) usually cannot prove a repair because the vault is too small,
          while large scenarios (~4,000 rows) have enough vault samples to verify gains.
        </p>

        {error && (
          <div
            role="alert"
            className="mt-4 rounded-md border border-rose-300 bg-rose-50 px-3 py-2 text-sm text-rose-800 dark:border-rose-800 dark:bg-rose-950/60 dark:text-rose-200"
          >
            {error}
          </div>
        )}

        {loading ? (
          <p className="mt-4 text-sm text-slate-500">Loading scenarios...</p>
        ) : (
          <form onSubmit={handleSubmit} className="mt-4 space-y-5">
            <fieldset>
              <legend className="text-sm font-medium text-slate-700 dark:text-slate-300">
                Built-in Demo Scenario
              </legend>
              <div className="mt-2 grid gap-3 sm:grid-cols-2">
                {scenarios.map((s) => {
                  const isSelected = s.scenario_id === selectedScenario;
                  const isSmall = s.n_rows < 1000;
                  return (
                    <label
                      key={s.scenario_id}
                      className={`flex cursor-pointer flex-col justify-between rounded-md border p-3 transition-colors ${
                        isSelected
                          ? "border-blue-600 bg-blue-50/70 dark:border-blue-500 dark:bg-blue-950/40"
                          : "border-slate-200 hover:border-slate-300 dark:border-slate-800 dark:hover:border-slate-700"
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <input
                            type="radio"
                            name="scenario_id"
                            value={s.scenario_id}
                            checked={isSelected}
                            onChange={() => setSelectedScenario(s.scenario_id)}
                            className="h-4 w-4 text-blue-600"
                          />
                          <span className="font-medium text-slate-900 dark:text-slate-100">
                            {s.title}
                          </span>
                        </div>
                        <span
                          className={`shrink-0 rounded px-1.5 py-0.5 text-xs font-medium ${
                            isSmall
                              ? "bg-amber-100 text-amber-800 dark:bg-amber-900/50 dark:text-amber-200"
                              : "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-200"
                          }`}
                        >
                          {s.n_rows.toLocaleString()} rows
                        </span>
                      </div>
                      <p className="mt-1.5 text-xs text-slate-600 dark:text-slate-400">
                        {s.description}
                      </p>
                      <div className="mt-2 flex flex-wrap gap-2 text-[11px] text-slate-500 dark:text-slate-400">
                        <span>family: {s.failure_family}</span>
                        <span>•</span>
                        <span>model: {s.model_family}</span>
                      </div>
                    </label>
                  );
                })}
              </div>
            </fieldset>

            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label
                  htmlFor="topology-select"
                  className="block text-sm font-medium text-slate-700 dark:text-slate-300"
                >
                  Agent Topology
                </label>
                <select
                  id="topology-select"
                  value={topology}
                  onChange={(e) => setTopology(e.target.value as AgentTopology)}
                  className="mt-1 block w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-500 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
                >
                  {TOPOLOGIES.map((t) => (
                    <option key={t.value} value={t.value}>
                      {t.label} — {t.hint}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label
                  htmlFor="seed-input"
                  className="block text-sm font-medium text-slate-700 dark:text-slate-300"
                >
                  Seed (optional)
                </label>
                <input
                  id="seed-input"
                  type="text"
                  inputMode="numeric"
                  value={seedInput}
                  onChange={(e) => setSeedInput(e.target.value)}
                  placeholder="42"
                  className="mt-1 block w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-500 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
                />
              </div>
            </div>

            <div className="flex items-center gap-3">
              <button
                type="submit"
                disabled={submitting || !selectedScenario}
                className="rounded-md bg-blue-600 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {submitting ? "Starting..." : "Start Repair Run"}
              </button>
            </div>
          </form>
        )}
      </section>

      {recentRuns.length > 0 && (
        <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h3 className="text-base font-semibold">Recent Runs</h3>
          <div className="mt-3 overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-sm dark:divide-slate-800">
              <thead>
                <tr className="text-left text-xs uppercase text-slate-500 dark:text-slate-400">
                  <th className="py-2 pr-4">Run</th>
                  <th className="py-2 pr-4">Topology</th>
                  <th className="py-2 pr-4">Status</th>
                  <th className="py-2 pr-4">Approval</th>
                  <th className="py-2 pr-4">Repair</th>
                  <th className="py-2">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {recentRuns.map((r) => (
                  <tr key={r.run_id}>
                    <td className="py-2 pr-4 font-mono">#{r.run_id}</td>
                    <td className="py-2 pr-4">{r.topology}</td>
                    <td className="py-2 pr-4">
                      <StatusBadge status={r.status} />
                    </td>
                    <td className="py-2 pr-4 text-xs capitalize">
                      {r.approval.decision.replace("_", " ")}
                    </td>
                    <td className="py-2 pr-4 font-mono text-xs">{r.accepted_repair ?? "—"}</td>
                    <td className="py-2">
                      <button
                        type="button"
                        onClick={() => onSelectRun(r.run_id)}
                        className="text-xs font-medium text-blue-600 hover:underline dark:text-blue-400"
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
};
