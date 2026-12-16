import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { subscribeRunEvents } from "../api/client";
import { RealProgressBar } from "../components/RealProgressBar";
import { ReplayBanner } from "../components/ReplayBanner";
import { Changes, formatSuspectRowIds, parseMetricKey } from "../pages/Changes";
import { Chat } from "../pages/Chat";
import { LiveAgentSteps, buildAgentSteps } from "../pages/LiveAgentSteps";
import type { RunDetailResponse, RunEvent } from "../types/events";

function makeEvent(overrides: Partial<RunEvent> = {}): RunEvent {
  return {
    run_id: 7,
    seq_no: 1,
    timestamp: "2026-12-16T00:00:00Z",
    agent: "Inspector",
    event_type: "detector_result",
    status_text: "Detectors completed",
    progress: null,
    payload: { agent_status: "succeeded" },
    ...overrides,
  };
}

function makeRunDetail(overrides: Partial<RunDetailResponse> = {}): RunDetailResponse {
  return {
    run_id: 7,
    status: "awaiting_approval",
    display_status: "awaiting_approval",
    approval: { decision: "pending" },
    topology: "sequential_6",
    accepted_repair: "group_balance_oversample",
    findings: [
      {
        failure_type: "subgroup_underperformance",
        severity: 0.42,
        confidence: 0.91,
        affected_group: "grp=B",
        suspect_row_ids: Array.from({ length: 15 }, (_, i) => i + 100),
      },
    ],
    diagnosis: {},
    attempts: [],
    verification_result: {
      accepted: true,
      reason: "Accepted: targeted gain +0.1200 with 95% CI > 0 and harm 0.0000",
      targeted_gain: 0.12,
      harm_elsewhere: 0.0,
      confidence_interval: { lower: 0.04, upper: 0.2 },
      run_id: "7",
      vault_before: { "group:grp=B:accuracy": 0.62 },
      vault_after: { "group:grp=B:accuracy": 0.74 },
    },
    changes: {
      run_id: 7,
      status: "awaiting_approval",
      submitted_candidate_id: "group_balance_oversample",
      accepted: true,
      targeted_gain: 0.12,
      harm_elsewhere: 0.0,
      reason: "Accepted: targeted gain +0.1200 with 95% CI > 0 and harm 0.0000",
      group_metrics_before: { "group:grp=B:accuracy": 0.62 },
      group_metrics_after: { "group:grp=B:accuracy": 0.74 },
    },
    stop_reason: "Accepted",
    total_time_sec: 1.4,
    chooser_used: "fixed_playbook_fallback",
    ...overrides,
  };
}

describe("M3-D1 minimal demo cut-line UI", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("RealProgressBar renders only from real RunEvents and never percentages or timers", () => {
    vi.useFakeTimers();
    const { rerender } = render(<RealProgressBar events={[]} runStatus="running" />);
    expect(screen.getByText(/Waiting for backend agent events/i)).toBeInTheDocument();
    expect(screen.getByRole("progressbar", { name: "Run in progress" })).toBeInTheDocument();
    expect(screen.queryByText(/%/)).not.toBeInTheDocument();

    // Advancing timers does not fabricate progress
    act(() => {
      vi.advanceTimersByTime(10000);
    });
    expect(screen.queryByText(/agent steps done/)).not.toBeInTheDocument();

    rerender(
      <RealProgressBar
        events={[
          makeEvent({ seq_no: 1, agent: "Inspector", payload: { agent_status: "succeeded" } }),
          makeEvent({ seq_no: 2, agent: "Investigator", payload: { agent_status: "started" } }),
        ]}
        runStatus="running"
      />
    );
    expect(screen.getByText(/1 of 2 agent steps done/)).toBeInTheDocument();
    expect(screen.queryByText(/%/)).not.toBeInTheDocument();
  });

  it("ReplayBanner renders 'Replay of run #N' only for finished runs", () => {
    const { rerender } = render(<ReplayBanner runId={12} isFinished={false} />);
    expect(screen.queryByText(/Replay of run #12/)).not.toBeInTheDocument();

    rerender(<ReplayBanner runId={12} isFinished={true} />);
    expect(screen.getByText(/Replay of run #12/)).toBeInTheDocument();
  });

  it("subscribeRunEvents falls back to polling /api/runs/{id}/events/poll when EventSource errors", async () => {
    vi.useFakeTimers();

    class MockEventSource {
      static instances: MockEventSource[] = [];
      onerror: (() => void) | null = null;
      addEventListener = vi.fn();
      close = vi.fn();
      constructor(public url: string) {
        MockEventSource.instances.push(this);
      }
    }
    vi.stubGlobal("EventSource", MockEventSource);

    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        run_id: 7,
        events: [makeEvent({ seq_no: 1, status_text: "Polled event" })],
        closed: true,
        run_status: "awaiting_approval",
      }),
    });
    vi.stubGlobal("fetch", fetchMock);

    const received: RunEvent[] = [];
    const statuses: string[] = [];
    const unsub = subscribeRunEvents(7, {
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
      expect.stringContaining("/api/runs/7/events/poll?after_seq=0"),
      expect.anything()
    );
    expect(received.some((e) => e.status_text === "Polled event")).toBe(true);
    expect(statuses).toContain("awaiting_approval");
    unsub();
  });

  it("LiveAgentSteps keys rows on agent + payload.agent_status, NOT event_type", () => {
    const events: RunEvent[] = [
      makeEvent({
        seq_no: 1,
        agent: "Inspector",
        event_type: "diagnostic_result",
        status_text: "Inspector done",
        payload: { agent_status: "succeeded" },
      }),
      makeEvent({
        seq_no: 2,
        agent: "Investigator",
        event_type: "diagnostic_result",
        status_text: "Investigator done",
        payload: { agent_status: "succeeded" },
      }),
    ];

    const built = buildAgentSteps(events);
    expect(built).toHaveLength(2);
    expect(built.map((r) => r.key)).toEqual([
      "Inspector::succeeded",
      "Investigator::succeeded",
    ]);

    render(
      <LiveAgentSteps runId={7} runStatus="running" events={events} streamError={null} />
    );
    const timeline = screen.getByRole("list", { name: "Agent timeline" });
    expect(within(timeline).getByText("Inspector done")).toBeInTheDocument();
    expect(within(timeline).getByText("Investigator done")).toBeInTheDocument();
  });

  it("Changes shows Approve/Reject ONLY when approval.decision === 'pending'", () => {
    const { rerender } = render(
      <Changes
        run={makeRunDetail({ approval: { decision: "pending" } })}
        onRunUpdated={vi.fn()}
      />
    );
    expect(screen.getByRole("button", { name: "Approve" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Reject" })).toBeInTheDocument();
    expect(screen.getByText(/fixed_playbook_fallback/)).toBeInTheDocument();
    expect(
      screen.getByText("Demo only: single seed, synthetic data, not benchmark evidence.")
    ).toBeInTheDocument();

    rerender(
      <Changes
        run={makeRunDetail({ status: "approved", approval: { decision: "approved" } })}
        onRunUpdated={vi.fn()}
      />
    );
    expect(screen.queryByRole("button", { name: "Approve" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Reject" })).not.toBeInTheDocument();

    rerender(
      <Changes
        run={makeRunDetail({ status: "rejected", approval: { decision: "rejected" } })}
        onRunUpdated={vi.fn()}
      />
    );
    expect(screen.queryByRole("button", { name: "Approve" })).not.toBeInTheDocument();
  });

  it("parses metric keys and truncates suspect_row_ids to count + first 10 IDs", () => {
    expect(parseMetricKey("group:grp=B:accuracy")).toEqual({
      group: "grp=B",
      metric: "accuracy",
    });
    expect(parseMetricKey("overall_accuracy")).toEqual({
      group: "Overall",
      metric: "overall_accuracy",
    });

    const ids = Array.from({ length: 15 }, (_, i) => i + 100);
    const formatted = formatSuspectRowIds(ids);
    expect(formatted.total).toBe(15);
    expect(formatted.shown).toEqual([100, 101, 102, 103, 104, 105, 106, 107, 108, 109]);
    expect(formatted.truncated).toBe(true);

    render(<Changes run={makeRunDetail()} onRunUpdated={vi.fn()} />);
    expect(
      screen.getByText(/Suspect row IDs \(15 total\): \[100, 101, 102, 103, 104, 105, 106, 107, 108, 109, \.\.\.\]/)
    ).toBeInTheDocument();
  });

  it("Chat displays template-fallback indicator and handles 409 and 429 errors", async () => {
    const fetchMock = vi
      .fn()
      // Initial history load
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ items: [], total: 0, limit: 50, offset: 0 }),
      })
      // 1st question -> template fallback
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          run_id: 7,
          answer: "Template answer based on run 7.",
          provider: "template",
          fallback_used: true,
          numbers_verified: true,
          unsupported_numbers: [],
        }),
      })
      // 2nd question -> 409
      .mockResolvedValueOnce({
        ok: false,
        status: 409,
        json: async () => ({ detail: "Run still running" }),
      })
      // 3rd question -> 429
      .mockResolvedValueOnce({
        ok: false,
        status: 429,
        json: async () => ({ detail: "Rate limit exceeded" }),
      });

    vi.stubGlobal("fetch", fetchMock);

    render(<Chat runId={7} runStatus="awaiting_approval" />);

    await waitFor(() => {
      expect(screen.getByPlaceholderText(/Why was this repair/i)).toBeInTheDocument();
    });

    const input = screen.getByPlaceholderText(/Why was this repair/i);
    const button = screen.getByRole("button", { name: "Ask" });

    fireEvent.change(input, { target: { value: "What happened?" } });
    fireEvent.click(button);

    await waitFor(() => {
      expect(screen.getByText("Template answer based on run 7.")).toBeInTheDocument();
      expect(screen.getByText("Template fallback")).toBeInTheDocument();
    });

    fireEvent.change(input, { target: { value: "Still running?" } });
    fireEvent.click(button);
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/409/);
    });

    fireEvent.change(input, { target: { value: "Rate limit?" } });
    fireEvent.click(button);
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/429/);
    });
  });
});
