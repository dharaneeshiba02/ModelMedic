import type { ReactNode } from "react";
import type { RunListItem } from "../types/events";

export type DemoTab = "start" | "steps" | "model" | "chat" | "changes";

interface LayoutProps {
  activeTab: DemoTab;
  onTabChange: (tab: DemoTab) => void;
  activeRunId: number | null;
  recentRuns: RunListItem[];
  onSelectRun: (runId: number) => void;
  darkMode: boolean;
  onToggleDark: () => void;
  runHeader?: ReactNode;
  children: ReactNode;
}

const TABS: Array<{ id: DemoTab; label: string; requiresRun?: boolean }> = [
  { id: "start", label: "Start Run" },
  { id: "steps", label: "Agent Reasoning", requiresRun: true },
  { id: "model", label: "Model & Data", requiresRun: true },
  { id: "chat", label: "Chat", requiresRun: true },
  { id: "changes", label: "Changes", requiresRun: true },
];

export function Layout({
  activeTab,
  onTabChange,
  activeRunId,
  recentRuns,
  onSelectRun,
  darkMode,
  onToggleDark,
  runHeader,
  children,
}: LayoutProps) {
  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 transition-colors dark:bg-slate-950 dark:text-slate-100">
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur dark:border-slate-800 dark:bg-slate-900/95">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-3">
            <span className="text-lg font-bold tracking-tight text-indigo-700 dark:text-indigo-400">
              ModelMedic
            </span>
            {recentRuns.length > 0 && (
              <label className="flex items-center gap-1.5 text-xs text-slate-500 dark:text-slate-400">
                <span className="sr-only">Switch run</span>
                <select
                  aria-label="Switch run"
                  value={activeRunId ?? ""}
                  onChange={(e) => {
                    const id = Number(e.target.value);
                    if (Number.isInteger(id) && id > 0) onSelectRun(id);
                  }}
                  className="rounded-md border border-slate-300 bg-white px-2 py-1 font-mono text-xs text-slate-800 focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                >
                  <option value="" disabled>
                    Select run...
                  </option>
                  {recentRuns.map((r) => (
                    <option key={r.run_id} value={r.run_id}>
                      #{r.run_id} — {r.topology} ({r.status.replaceAll("_", " ")})
                    </option>
                  ))}
                </select>
              </label>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <nav aria-label="Primary views" className="flex flex-wrap gap-1">
              {TABS.map((tab) => {
                const disabled = Boolean(tab.requiresRun && activeRunId === null);
                const selected = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    disabled={disabled}
                    aria-current={selected ? "page" : undefined}
                    onClick={() => onTabChange(tab.id)}
                    className={`rounded-md px-3 py-1.5 text-sm font-medium transition-colors focus:outline-none focus:ring-2 focus:ring-indigo-500 ${
                      selected
                        ? "bg-indigo-600 text-white shadow-sm"
                        : disabled
                        ? "cursor-not-allowed text-slate-400 dark:text-slate-600"
                        : "text-slate-700 hover:bg-slate-100 dark:text-slate-200 dark:hover:bg-slate-800"
                    }`}
                  >
                    {tab.label}
                  </button>
                );
              })}
            </nav>
            <button
              type="button"
              onClick={onToggleDark}
              aria-label={darkMode ? "Switch to light theme" : "Switch to dark theme"}
              className="rounded-md border border-slate-300 px-2.5 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              {darkMode ? "Light" : "Dark"}
            </button>
          </div>
        </div>
      </header>
      <main className="mx-auto max-w-6xl px-4 py-6">
        {runHeader}
        {children}
      </main>
    </div>
  );
}
