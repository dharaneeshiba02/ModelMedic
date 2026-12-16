import React, { useCallback, useEffect, useState } from "react";
import { getRun, subscribeRunEvents } from "./api/client";
import { Layout, type DemoTab } from "./components/Layout";
import { Changes } from "./pages/Changes";
import { Chat } from "./pages/Chat";
import { LiveAgentSteps } from "./pages/LiveAgentSteps";
import { StartRun } from "./pages/StartRun";
import type { RunDetailResponse, RunEvent } from "./types/events";

function isTerminalStatus(status: string): boolean {
  return status !== "" && status !== "queued" && status !== "running";
}

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<DemoTab>("start");
  const [activeRunId, setActiveRunId] = useState<number | null>(null);
  const [runDetail, setRunDetail] = useState<RunDetailResponse | null>(null);
  const [runStatus, setRunStatus] = useState<string>("");
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [darkMode, setDarkMode] = useState<boolean>(false);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
  }, [darkMode]);

  const refreshRunDetail = useCallback(async (runId: number) => {
    try {
      const detail = await getRun(runId);
      setRunDetail(detail);
      setRunStatus(detail.status);
    } catch {
      // Ignore transient errors while run is still initializing
    }
  }, []);

  useEffect(() => {
    if (activeRunId === null) {
      setRunDetail(null);
      setRunStatus("");
      setEvents([]);
      setStreamError(null);
      return;
    }

    let cancelled = false;
    setEvents([]);
    setStreamError(null);
    setRunStatus("queued");
    void refreshRunDetail(activeRunId);

    const unsubscribe = subscribeRunEvents(activeRunId, {
      onEvents: (incoming) => {
        if (cancelled) return;
        setEvents((prev) => {
          const seen = new Set(prev.map((e) => e.seq_no));
          const merged = [...prev];
          for (const ev of incoming) {
            if (!seen.has(ev.seq_no)) {
              seen.add(ev.seq_no);
              merged.push(ev);
            }
          }
          merged.sort((a, b) => a.seq_no - b.seq_no);
          return merged;
        });
      },
      onStatusChange: (_mode, status) => {
        if (cancelled || !status) return;
        setRunStatus(status);
        if (isTerminalStatus(status)) {
          void refreshRunDetail(activeRunId);
        }
      },
      onError: (msg) => {
        if (!cancelled) setStreamError(msg);
      },
    });

    return () => {
      cancelled = true;
      unsubscribe();
    };
  }, [activeRunId, refreshRunDetail]);

  const handleRunSelected = (runId: number) => {
    setActiveRunId(runId);
    setActiveTab("steps");
  };

  return (
    <Layout
      activeTab={activeTab}
      onTabChange={setActiveTab}
      activeRunId={activeRunId}
      darkMode={darkMode}
      onToggleDark={() => setDarkMode((d) => !d)}
    >
      {activeTab === "start" && (
        <StartRun onRunStarted={handleRunSelected} onSelectRun={handleRunSelected} />
      )}
      {activeTab === "steps" && (
        <LiveAgentSteps
          runId={activeRunId}
          runStatus={runStatus}
          events={events}
          streamError={streamError}
        />
      )}
      {activeTab === "chat" && <Chat runId={activeRunId} runStatus={runStatus} />}
      {activeTab === "changes" && (
        <Changes
          run={runDetail}
          onRunUpdated={async () => {
            if (activeRunId !== null) await refreshRunDetail(activeRunId);
          }}
        />
      )}
    </Layout>
  );
};

export default App;
