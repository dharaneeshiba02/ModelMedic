import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { getApiBaseUrl, listScenarios, subscribeRunEvents } from "../api/client";
import { RealProgressBar } from "../components/RealProgressBar";
import { ReplayBanner } from "../components/ReplayBanner";
import { Changes, formatSuspectRowIds, parseMetricKey } from "../pages/Changes";
import { Chat } from "../pages/Chat";
import { LiveAgentSteps, buildAgentSteps } from "../pages/LiveAgentSteps";
import { StartRun } from "../pages/StartRun";
import type { PollEventsResponse, RunDetailResponse, RunEvent } from "../types/events";
import approveRunFixture from "./fixtures/approve_run.json";
import chatHistoryFixture from "./fixtures/chat_history.json";
import chatPostFallbackFixture from "./fixtures/chat_post_fallback.json";
import eventsPollFixture from "./fixtures/events_poll.json";
import runDetailApprovedFixture from "./fixtures/run_detail_approved.json";
import runDetailAwaitingFixture from "./fixtures/run_detail_awaiting_approval.json";
import runDetailCleanFixture from "./fixtures/run_detail_clean.json";
import runsListFixture from "./fixtures/runs_list.json";
import scenariosFixture from "./fixtures/scenarios.json";
import startRunFixture from "./fixtures/start_run.json";

const realPoll = eventsPollFixture as PollEventsResponse;
const realEvents = realPoll.events;
const realAwaitingRun = runDetailAwaitingFixture as RunDetailResponse;
const realApprovedRun = runDetailApprovedFixture as RunDetailResponse;
const realCleanRun = runDetailCleanFixture as RunDetailResponse;

describe("M3-D1 minimal demo cut-line UI (real backend fixtures)", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("StartRun loads real scenario and recent-run fixtures without Content-Type on GET", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => scenariosFixture,
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => runsListFixture,
      });
    vi.stubGlobal("fetch", fetchMock);

    render(<StartRun onRunStarted={vi.fn()} onSelectRun={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByText("Noisy Labels (25% uniform)")).toBeInTheDocument();
    });
    expect(screen.getByText("Recent Runs")).toBeInTheDocument();
    expect(screen.getByText("downweight_noise@0.2")).toBeInTheDocument();

    const firstCallInit = fetchMock.mock.calls[0]?.[1] as RequestInit | undefined;
    expect((firstCallInit?.headers as Record<string, string>)?.["Content-Type"]).toBeUndefined();
  });

  it("client reports specific network, HTTP status, and unexpected-shape errors and logs via console.error", async () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});

    // 1. Network / CORS failure
    vi.stubGlobal("fetch", vi.fn().mockRejectedValueOnce(new TypeError("Failed to fetch")));
    await expect(listScenarios()).rejects.toThrow(
      /Network error: could not reach same-origin \/api proxy for GET \/api\/scenarios \(is the backend running\? CORS\?\)/
    );
    expect(errorSpy).toHaveBeenCalled();

    // 2. HTTP 500 error
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValueOnce({
        ok: false,
        status: 500,
        statusText: "Internal Server Error",
        json: async () => ({ detail: "Internal server error." }),
      })
    );
    await expect(listScenarios()).rejects.toThrow(
      /GET \/api\/scenarios failed \(500\): Internal server error\./
    );

    // 3. Unexpected shape (e.g. plain array instead of { items, total }) rendered in StartRun
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValueOnce({
          ok: true,
          status: 200,
          json: async () => scenariosFixture.items,
        })
        .mockResolvedValueOnce({
          ok: true,
          status: 200,
          json: async () => runsListFixture,
        })
    );
    render(<StartRun onRunStarted={vi.fn()} onSelectRun={vi.fn()} />);
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(
        /Unexpected response shape from GET \/api\/scenarios/
      );
    });
  });

  it("getApiBaseUrl defaults to same-origin /api proxy and honors VITE_API_BASE_URL override", () => {
    expect(getApiBaseUrl()).toBe("");
    vi.stubEnv("VITE_API_BASE_URL", "http://127.0.0.1:8000/");
    expect(getApiBaseUrl()).toBe("http://127.0.0.1:8000");
    vi.unstubAllEnvs();
  });

  it("RealProgressBar renders only from real RunEvents and never percentages or timers", () => {
    vi.useFakeTimers();
    const { rerender } = render(<RealProgressBar events={[]} runStatus="running" />);
    expect(screen.getByText(/Waiting for backend agent events/i)).toBeInTheDocument();
    expect(screen.getByRole("progressbar", { name: "Run in progress" })).toBeInTheDocument();
    expect(screen.queryByText(/%/)).not.toBeInTheDocument();

    act(() => {
      vi.advanceTimersByTime(10000);
    });
    expect(screen.queryByText(/agent steps done/)).not.toBeInTheDocument();

    // Partial real events: Inspector succeeded, Investigator started (not yet succeeded)
    const partial = realEvents.slice(0, 7);
    rerender(<RealProgressBar events={partial} runStatus="running" />);
    expect(screen.getByText(/1 of 2 agent steps done/)).toBeInTheDocument();
    expect(screen.queryByText(/%/)).not.toBeInTheDocument();
  });

  it("ReplayBanner renders 'Replay of run #N' only for finished runs", () => {
    const { rerender } = render(<ReplayBanner runId={realAwaitingRun.run_id} isFinished={false} />);
    expect(screen.queryByText(/Replay of run #1/)).not.toBeInTheDocument();

    rerender(<ReplayBanner runId={realAwaitingRun.run_id} isFinished={true} />);
    expect(screen.getByText(/Replay of run #1/)).toBeInTheDocument();
  });

  it("subscribeRunEvents listens to named SSE events from format_sse and refreshes run on completion", async () => {
    class MockEventSource {
      static instances: MockEventSource[] = [];
      listeners = new Map<string, Array<(ev: Event) => void>>();
      onmessage: ((ev: MessageEvent<string>) => void) | null = null;
      onerror: (() => void) | null = null;
      close = vi.fn();
      constructor(public url: string) {
        MockEventSource.instances.push(this);
      }
      addEventListener(type: string, cb: (ev: Event) => void) {
        const list = this.listeners.get(type) ?? [];
        list.push(cb);
        this.listeners.set(type, list);
      }
      emitNamed(ev: RunEvent) {
        const cbs = this.listeners.get(ev.event_type) ?? [];
        const msg = { data: JSON.stringify(ev) } as MessageEvent<string>;
        for (const cb of cbs) cb(msg);
      }
    }
    vi.stubGlobal("EventSource", MockEventSource);

    let getRunCount = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes("/api/scenarios")) {
        return { ok: true, status: 200, json: async () => scenariosFixture };
      }
      if (url.includes("/api/runs?limit=")) {
        return { ok: true, status: 200, json: async () => runsListFixture };
      }
      if (init?.method === "POST" && url.endsWith("/api/runs")) {
        return { ok: true, status: 202, json: async () => startRunFixture };
      }
      getRunCount += 1;
      if (getRunCount === 1) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            ...realCleanRun,
            run_id: startRunFixture.run_id,
            status: "queued",
            chooser_used: "",
          }),
        };
      }
      return { ok: true, status: 200, json: async () => realAwaitingRun };
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Start Repair Run" })).toBeEnabled();
    });

    fireEvent.click(screen.getByRole("button", { name: "Start Repair Run" }));

    await waitFor(() => {
      expect(MockEventSource.instances).toHaveLength(1);
    });

    const diagEvent = realEvents.find((e) => e.event_type === "diagnostic_result" && e.payload.top_features)!;
    const finEvent = realEvents.find((e) => e.event_type === "run_finished")!;

    act(() => {
      MockEventSource.instances[0].emitNamed(diagEvent);
      MockEventSource.instances[0].emitNamed(finEvent);
    });

    await waitFor(() => {
      expect(screen.getByText(/Replay of run #1/)).toBeInTheDocument();
      expect(screen.getByText("x1")).toBeInTheDocument();
      expect(screen.getByText("x2")).toBeInTheDocument();
    });
    expect(MockEventSource.instances[0].close).toHaveBeenCalled();
  });

  it("subscribeRunEvents falls back to polling /api/runs/{id}/events/poll when EventSource errors", async () => {
    vi.useFakeTimers();

    class MockEventSource {
      static instances: MockEventSource[] = [];
      listeners = new Map<string, Array<(ev: Event) => void>>();
      onerror: (() => void) | null = null;
      close = vi.fn();
      constructor(public url: string) {
        MockEventSource.instances.push(this);
      }
      addEventListener(type: string, cb: (ev: Event) => void) {
        const list = this.listeners.get(type) ?? [];
        list.push(cb);
        this.listeners.set(type, list);
      }
    }
    vi.stubGlobal("EventSource", MockEventSource);

    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => realPoll,
    });
    vi.stubGlobal("fetch", fetchMock);

    const received: RunEvent[] = [];
    const statuses: string[] = [];
    const unsub = subscribeRunEvents(realPoll.run_id, {
      onEvents: (evs) => received.push(...evs),
      onStatusChange: (mode, rs) => statuses.push(rs ?? mode),
      pollIntervalMs: 50,
    });

    expect(MockEventSource.instances).toHaveLength(1);
    act(() => {
      MockEventSource.instances[0].onerror?.();
    });

    await act(async () => {
      await vi.runOnlyPendingTimersAsync();
    });

    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining(`/api/runs/${realPoll.run_id}/events/poll?after_seq=0`),
      expect.anything()
    );
    expect(received).toHaveLength(realEvents.length);
    expect(statuses).toContain(realPoll.run_status);
    unsub();
  });

  it("LiveAgentSteps keys rows on agent + payload.agent_status from real backend RunEvents", () => {
    const built = buildAgentSteps(realEvents);
    const expectedKeys = new Set(
      realEvents.map((e) => `${e.agent}::${e.payload.agent_status ?? "info"}`)
    );
    expect(built).toHaveLength(expectedKeys.size);
    expect(built.some((r) => r.key === "Investigator::succeeded")).toBe(true);
    expect(built.some((r) => r.key === "Critic::succeeded")).toBe(true);

    render(
      <LiveAgentSteps
        runId={realPoll.run_id}
        runStatus={realPoll.run_status}
        events={realEvents}
        streamError={null}
      />
    );
    fireEvent.click(screen.getByRole("button", { name: "Skip animation" }));
    fireEvent.click(screen.getByTestId("view-full-results-btn"));
    const timeline = screen.getByRole("list", { name: "Agent timeline" });
    expect(within(timeline).getByText("Diagnostics completed for noisy_labels.")).toBeInTheDocument();
    expect(
      within(timeline).getByText("Critic passed: All independent VALIDATION critic sanity checks passed.")
    ).toBeInTheDocument();
  });

  it("Changes renders real findings without NaN and shows Approve/Reject only when awaiting_approval", async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => approveRunFixture,
    });
    vi.stubGlobal("fetch", fetchMock);
    const onRunUpdated = vi.fn();

    const { rerender } = render(
      <Changes run={realAwaitingRun} onRunUpdated={onRunUpdated} />
    );
    expect(screen.getByRole("button", { name: "Approve" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Reject" })).toBeInTheDocument();
    expect(screen.getByText(/95% CI: \[0\.214, 0\.247\]/)).toBeInTheDocument();
    expect(screen.queryByText(/NaN/)).not.toBeInTheDocument();
    expect(
      screen.getByText("Demo only: single seed, synthetic data, not benchmark evidence.")
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Approve" }));
    fireEvent.click(screen.getByRole("button", { name: /Confirm approve/i }));
    await waitFor(() => {
      expect(screen.getByText(/Recorded approved by reviewer\./)).toBeInTheDocument();
      expect(onRunUpdated).toHaveBeenCalled();
    });

    rerender(<Changes run={realApprovedRun} onRunUpdated={onRunUpdated} />);
    expect(screen.queryByRole("button", { name: "Approve" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Reject" })).not.toBeInTheDocument();

    rerender(<Changes run={realCleanRun} onRunUpdated={onRunUpdated} />);
    expect(screen.queryByRole("button", { name: "Approve" })).not.toBeInTheDocument();
  });

  it("parses metric keys and truncates real suspect_row_ids to count + first 10 IDs", () => {
    expect(parseMetricKey("group:grp=B:accuracy")).toEqual({
      group: "grp=B",
      metric: "accuracy",
    });
    expect(parseMetricKey("overall_accuracy")).toEqual({
      group: "Overall",
      metric: "overall_accuracy",
    });

    const realIds = realAwaitingRun.findings[0].suspect_row_ids;
    const formatted = formatSuspectRowIds(realIds);
    expect(formatted.total).toBe(realIds.length);
    expect(formatted.shown).toEqual(realIds.slice(0, 10));
    expect(formatted.truncated).toBe(true);

    render(<Changes run={realAwaitingRun} onRunUpdated={vi.fn()} />);
    expect(
      screen.getByText(
        new RegExp(`Suspect row IDs \\(${realIds.length} total\\): \\[${realIds.slice(0, 10).join(", ")}, \\.\\.\\.\\]`)
      )
    ).toBeInTheDocument();
  });

  it("Chat displays real history/template-fallback fixtures and specific 409 and 429 errors", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const fetchMock = vi
      .fn()
      // Initial history load from real fixture
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => chatHistoryFixture,
      })
      // 1st question -> real template fallback fixture
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => chatPostFallbackFixture,
      })
      // 2nd question -> 409
      .mockResolvedValueOnce({
        ok: false,
        status: 409,
        json: async () => ({ detail: "Run 1 is still running; wait until it finishes before chatting." }),
      })
      // 3rd question -> 429
      .mockResolvedValueOnce({
        ok: false,
        status: 429,
        json: async () => ({ detail: "Chat rate limit exceeded for run 1." }),
      });

    vi.stubGlobal("fetch", fetchMock);

    render(<Chat runId={1} runStatus="awaiting_approval" />);

    await waitFor(() => {
      expect(screen.getByText("What happened during this run?")).toBeInTheDocument();
    });

    const input = screen.getByPlaceholderText(/Why was this repair/i);
    const button = screen.getByRole("button", { name: "Ask" });

    fireEvent.change(input, { target: { value: "Explain again" } });
    fireEvent.click(button);

    await waitFor(() => {
      expect(screen.getAllByText("Template fallback").length).toBeGreaterThanOrEqual(1);
    });

    fireEvent.change(input, { target: { value: "Still running?" } });
    fireEvent.click(button);
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(
        /POST \/api\/runs\/1\/chat failed \(409\)/
      );
    });

    fireEvent.change(input, { target: { value: "Rate limit?" } });
    fireEvent.click(button);
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(
        /POST \/api\/runs\/1\/chat failed \(429\)/
      );
    });
  });
});
