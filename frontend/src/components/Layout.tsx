import type { ReactNode } from "react";

export type DemoTab = "start" | "steps" | "chat" | "changes";

interface LayoutProps {
  activeTab: DemoTab;
  onTabChange: (tab: DemoTab) => void;
  activeRunId: number | null;
  darkMode: boolean;
  onToggleDark: () => void;
  children: ReactNode;
}

const TABS: Array<{ id: DemoTab; label: string; requiresRun?: boolean }> = [
  { id: "start", label: "Start Run" },
  { id: "steps", label: "Live Agent Steps", requiresRun: true },
  { id: "chat", label: "Chat", requiresRun: true },
  { id: "changes", label: "Changes", requiresRun: true },
];

export function Layout({
  activeTab,
  onTabChange,
  activeRunId,
  darkMode,
  onToggleDark,
  children,
}: LayoutProps) {
  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 transition-colors dark:bg-slate-950 dark:text-slate-100">
      <header className="border-b border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-3">
          <div className="flex items-center gap-3">
            <span className="text-lg font-bold tracking-tight text-indigo-700 dark:text-indigo-400">
              ModelMedic
            </span>
            <span className="rounded bg-slate-100 px-2 py-0.5 text-xs font-medium text-slate-600 dark:bg-slate-800 dark:text-slate-300">
              M3 Demo Cut Line
            </span>
            {activeRunId !== null && (
              <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                Active Run #{activeRunId}
              </span>
            )}
          </div>
          <div className="flex items-center gap-2">
            <nav aria-label="Primary views" className="flex flex-wrap gap-1">
              {TABS.map((tab) => {
                const disabled = Boolean(tab.requiresRun && activeRunId === null);
                const selected = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    disabled={disabled}
                    onClick={() => onTabChange(tab.id)}
                    className={`rounded-md px-3 py-1.5 text-sm font-medium focus:outline-none focus:ring-2 focus:ring-indigo-500 ${
                      selected
                        ? "bg-indigo-600 text-white"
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
              className="ml-2 rounded-md border border-slate-300 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              {darkMode ? "Light" : "Dark"}
            </button>
          </div>
        </div>
      </header>
      <main className="mx-auto max-w-6xl px-4 py-6">{children}</main>
    </div>
  );
}
