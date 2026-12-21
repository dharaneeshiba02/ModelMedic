import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DataStoryCard } from "../components/DataStoryCard";
import { LiveAgentSteps } from "../pages/LiveAgentSteps";
import type { RunDetailResponse, RunEvent } from "../types/events";
import runDetailAwaitingFixture from "./fixtures/run_detail_awaiting_approval.json";

const awaitingRun = runDetailAwaitingFixture as RunDetailResponse;

function makeEvents(): RunEvent[] {
  return [
    {
      run_id: 1,
      seq_no: 1,
      timestamp: "2026-12-21T00:00:00Z",
      agent: "Inspector",
      event_type: "detector_result",
      status_text: "Detectors completed",
      progress: null,
      payload: { agent_status: "succeeded" },
    },
    {
      run_id: 1,
      seq_no: 2,
      timestamp: "2026-12-21T00:00:01Z",
      agent: "Investigator",
      event_type: "diagnostic_result",
      status_text: "Diagnosis ready",
      progress: null,
      payload: { agent_status: "succeeded" },
    },
    {
      run_id: 1,
      seq_no: 3,
      timestamp: "2026-12-21T00:00:02Z",
      agent: "Verifier",
      event_type: "verifier_result",
      status_text: "Accepted by verifier",
      progress: null,
      payload: { agent_status: "succeeded" },
    },
  ];
}

describe("Run Player & Data Story UI", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("shows Queued state before the first event arrives", () => {
    render(
      <LiveAgentSteps
        runId={1}
        runStatus="queued"
        events={[]}
        streamError={null}
      />
    );
    expect(screen.getByText("Queued")).toBeInTheDocument();
    expect(screen.queryByTestId("view-full-results-btn")).not.toBeInTheDocument();
  });

  it("paces a burst of real events in order, supports Skip animation, and toggles full results", () => {
    vi.useFakeTimers();
    const events = makeEvents();

    render(
      <LiveAgentSteps
        runId={1}
        runStatus="awaiting_approval"
        runDetail={awaitingRun}
        events={events}
        streamError={null}
        paceMs={500}
      />
    );

    // Replay banner visible for finished run
    expect(screen.getByText(/Replay of run #1/)).toBeInTheDocument();
    // Only 1 focus card shown; detailed reasoning hidden until clicked
    expect(screen.getAllByTestId("run-player-focus-card")).toHaveLength(1);
    expect(screen.queryByRole("list", { name: "Agent timeline" })).not.toBeInTheDocument();
    expect(within(screen.getByTestId("run-player-focus-card")).getByText("Detectors completed")).toBeInTheDocument();
    expect(screen.queryByTestId("view-full-results-btn")).not.toBeInTheDocument();

    // Advance one pace step -> seq #2
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(within(screen.getByTestId("run-player-focus-card")).getByText("Diagnosis ready")).toBeInTheDocument();
    expect(screen.queryByTestId("view-full-results-btn")).not.toBeInTheDocument();

    // Skip animation jumps directly to final event, shows View full results + Approve/Reject
    fireEvent.click(screen.getByRole("button", { name: "Skip animation" }));
    expect(within(screen.getByTestId("run-player-focus-card")).getByText("Accepted by verifier")).toBeInTheDocument();
    expect(screen.getByTestId("view-full-results-btn")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Approve" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Reject" })).toBeInTheDocument();

    // Clicking View full results reveals detailed cards & Back to player
    fireEvent.click(screen.getByTestId("view-full-results-btn"));
    expect(screen.getByRole("list", { name: "Agent timeline" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Back to player" }));
    expect(screen.queryByRole("list", { name: "Agent timeline" })).not.toBeInTheDocument();
  });

  it("hides View full results while run is still running", () => {
    render(
      <LiveAgentSteps
        runId={1}
        runStatus="running"
        events={makeEvents().slice(0, 1)}
        streamError={null}
      />
    );
    expect(screen.queryByTestId("view-full-results-btn")).not.toBeInTheDocument();
  });

  it("respects prefers-reduced-motion by showing final state immediately", () => {
    const orig = window.matchMedia;
    window.matchMedia = vi.fn().mockImplementation((query: string) => ({
      matches: query.includes("prefers-reduced-motion"),
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    }));
    try {
      render(
        <LiveAgentSteps
          runId={1}
          runStatus="critic_veto"
          events={makeEvents()}
          streamError={null}
          paceMs={900}
        />
      );
      expect(within(screen.getByTestId("run-player-focus-card")).getByText("Accepted by verifier")).toBeInTheDocument();
      expect(screen.getByTestId("view-full-results-btn")).toBeInTheDocument();
    } finally {
      window.matchMedia = orig;
    }
  });

  it("renders DataStoryCard sections cleanly", () => {
    render(
      <DataStoryCard
        sections={[
          { key: "data_snapshot", title: "What the data looked like", body: "4000 rows used." },
          { key: "verdict", title: "Verdict", body: "Accepted. This reflects one dataset and one seed." },
        ]}
      />
    );
    expect(screen.getByText("What happened to your data")).toBeInTheDocument();
    expect(screen.getByText("4000 rows used.")).toBeInTheDocument();
    expect(screen.getByText(/one dataset and one seed/)).toBeInTheDocument();
  });
});
