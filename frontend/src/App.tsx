import React, { useCallback, useEffect, useState } from "react";
import { formatClientError, getRun, getRunOverview, listRuns, subscribeRunEvents } from "./api/client";
import { Layout, type DemoTab } from "./components/Layout";
import { RunHeader } from "./components/RunHeader";
import { Changes } from "./pages/Changes";
import { Chat } from "./pages/Chat";
import { LiveAgentSteps } from "./pages/LiveAgentSteps";
import { ModelAndData } from "./pages/ModelAndData";
import { StartRun } from "./pages/StartRun";
import type { DataStorySection, RunDetailResponse, RunEvent, RunListItem } from "./types/events";

function isTerminalStatus(status: string): boolean {
  return status !== "" && status !== "queued" && status !== "running";
}

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<DemoTab>("start");
  const [activeRunId, setActiveRunId] = useState<number | null>(null);
  const [recentRuns, setRecentRuns] = useState<RunListItem[]>([]);
  const [runDetail, setRunDetail] = useState<RunDetailResponse | null>(null);
  const [dataStory, setDataStory] = useState<DataStorySection[] | undefined>(undefined);
  const [runStatus, setRunStatus] = useState<string>("");
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [darkMode, setDarkMode] = useState<boolean>(false);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
  }, [darkMode]);

  const refreshRecentRuns = useCallback(async () => {
    try {
      const resp = await listRuns(15, 0);
      setRecentRuns(resp.items);
    } catch (err) {
      console.error("[ModelMedic App] Failed to load recent runs:", err);
    }
  }, []);

  useEffect(() => {
    void refreshRecentRuns();
  }, [refreshRecentRuns]);

  const refreshRunDetail = useCallback(async (runId: number) => {
    try {
      const detail = await getRun(runId);
      setRunDetail(detail);
      setRunStatus(detail.status);
      return detail;
    } catch (err) {
      setStreamError(formatClientError(err, `Failed to load run #${runId}.`));
      return null;
    }
  }, []);

  // Source of truth: poll GET /api/runs/{id} every 1.5s while queued/running, stop when terminal.
  useEffect(() => {
    if (activeRunId === null) {
      setRunDetail(null);
      setDataStory(undefined);
      setRunStatus("");
      setEvents([]);
      setStreamError(null);
      return;
    }

    let cancelled = false;
    let pollId: ReturnType<typeof setTimeout> | null = null;

    setEvents([]);
    setStreamError(null);
    setRunStatus("queued");

    const pollRunState = async () => {
      const detail = await refreshRunDetail(activeRunId);
      if (cancelled) return;
      if (detail && isTerminalStatus(detail.status)) {
        void refreshRecentRuns();
        void getRunOverview(activeRunId)
          .then((ov) => {
            if (!cancelled) setDataStory(ov.data_story);
          })
          .catch(() => {});
        return;
      }
      pollId = setTimeout(() => {
        void pollRunState();
      }, 1500);
    };
    void pollRunState();

    // SSE is only an enhancement for live event details.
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
      onStatusChange: (mode, status) => {
        if (cancelled) return;
        if (status) {
          setRunStatus(status);
        }
        if (mode === "closed" || (status && isTerminalStatus(status))) {
          void refreshRunDetail(activeRunId);
          void refreshRecentRuns();
        }
      },
      onError: (msg) => {
        if (!cancelled) setStreamError(msg);
      },
    });

    return () => {
      cancelled = true;
      if (pollId) clearTimeout(pollId);
      unsubscribe();
    };
  }, [activeRunId, refreshRunDetail, refreshRecentRuns]);

  const handleRunSelected = (runId: number) => {
    setActiveRunId(runId);
    setActiveTab("steps");
    void refreshRecentRuns();
  };

  const runHeader =
    activeRunId !== null ? (
      <RunHeader runId={activeRunId} runStatus={runStatus} runDetail={runDetail} />
    ) : undefined;

  return (
    <Layout
      activeTab={activeTab}
      onTabChange={setActiveTab}
      activeRunId={activeRunId}
      recentRuns={recentRuns}
      onSelectRun={handleRunSelected}
      darkMode={darkMode}
      onToggleDark={() => setDarkMode((d) => !d)}
      runHeader={runHeader}
    >
      {activeTab === "start" && (
        <StartRun onRunStarted={handleRunSelected} onSelectRun={handleRunSelected} />
      )}
      {activeTab === "steps" && (
        <LiveAgentSteps
          runId={activeRunId}
          runStatus={runStatus}
          runDetail={runDetail}
          events={events}
          streamError={streamError}
          onRunUpdated={async () => {
            if (activeRunId !== null) {
              await refreshRunDetail(activeRunId);
              await refreshRecentRuns();
            }
          }}
        />
      )}
      {activeTab === "model" && <ModelAndData runId={activeRunId} />}
      {activeTab === "chat" && (
        <Chat runId={activeRunId} runStatus={runStatus} runDetail={runDetail} />
      )}
      {activeTab === "changes" && (
        <Changes
          run={runDetail}
          dataStory={dataStory}
          onRunUpdated={async () => {
            if (activeRunId !== null) {
              await refreshRunDetail(activeRunId);
              await refreshRecentRuns();
            }
          }}
        />
      )}
    </Layout>
  );
};

export default App;
