import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { derivePipelineNodeStates, AgentPipelineDiagram } from "../components/AgentPipelineDiagram";
import { Changes } from "../pages/Changes";
import { Chat, SUGGESTED_QUESTIONS } from "../pages/Chat";
import { ModelAndData } from "../pages/ModelAndData";
import type { RunDetailResponse, RunEvent, RunOverviewResponse } from "../types/events";
import runDetailAwaitingFixture from "./fixtures/run_detail_awaiting_approval.json";
import runsListFixture from "./fixtures/runs_list.json";
import scenariosFixture from "./fixtures/scenarios.json";

const awaitingRun = runDetailAwaitingFixture as RunDetailResponse;

describe("Product UI (A–H)", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("derives pipeline node states strictly from real agent_status events", () => {
    const events: RunEvent[] = [
      {
        run_id: 1,
        seq_no: 1,
        timestamp: "2026-12-21T00:00:00Z",
        agent: "Inspector",
        event_type: "detector_result",
        status_text: "Detectors finished",
        progress: null,
        payload: { agent_status: "succeeded" },
      },
      {
        run_id: 1,
        seq_no: 2,
        timestamp: "2026-12-21T00:00:01Z",
        agent: "Investigator",
        event_type: "diagnostic_result",
        status_text: "Running diagnostics",
        progress: null,
        payload: { agent_status: "started" },
      },
      {
        run_id: 1,
        seq_no: 3,
        timestamp: "2026-12-21T00:00:02Z",
        agent: "Critic",
        event_type: "verifier_result",
        status_text: "Critic vetoed",
        progress: null,
        payload: { agent_status: "failed" },
      },
    ];
    const states = derivePipelineNodeStates(events);
    expect(states.Inspector).toBe("succeeded");
    expect(states.Investigator).toBe("running");
    expect(states.Critic).toBe("failed");
    expect(states.Verifier).toBe("pending");

    render(<AgentPipelineDiagram events={events} />);
    expect(document.querySelector('[data-agent-node="Inspector"]')).toHaveAttribute(
      "data-agent-state",
      "succeeded"
    );
    expect(document.querySelector('[data-agent-node="Investigator"]')).toHaveAttribute(
      "data-agent-state",
      "running"
    );
    expect(document.querySelector('[data-agent-node="Critic"]')).toHaveAttribute(
      "data-agent-state",
      "failed"
    );
  });

  it("polling GET /api/runs/{id} moves UI to terminal state even when SSE never closes", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });

    class SilentEventSource {
      onerror: (() => void) | null = null;
      onmessage: ((e: MessageEvent) => void) | null = null;
      addEventListener = vi.fn();
      close = vi.fn();
      constructor(public url: string) {}
    }
    vi.stubGlobal("EventSource", SilentEventSource);

    const runningDetail: RunDetailResponse = {
      ...awaitingRun,
      status: "running",
      approval: { decision: "not_applicable", decided_at: null, reviewer: null, notes: null },
    };
    let detailCalls = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/api/scenarios")) {
        return { ok: true, json: async () => scenariosFixture };
      }
      if (url.includes("/api/runs?limit=")) {
        return { ok: true, json: async () => runsListFixture };
      }
      if (/\/api\/runs\/\d+$/.test(url)) {
        detailCalls += 1;
        return {
          ok: true,
          json: async () => (detailCalls === 1 ? runningDetail : awaitingRun),
        };
      }
      return { ok: true, json: async () => ({ items: [], total: 0, limit: 50, offset: 0 }) };
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    const inspectBtns = await screen.findAllByRole("button", { name: "Inspect" });
    await act(async () => {
      fireEvent.click(inspectBtns[0]);
      await Promise.resolve();
      await Promise.resolve();
    });

    // Advance past the 1.5s source-of-truth poll interval
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1600);
      await Promise.resolve();
    });

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Changes" }));
      await Promise.resolve();
    });

    expect(screen.getByRole("button", { name: "Approve" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Reject" })).toBeInTheDocument();
  });

  it("Changes requires inline confirmation before sending Approve/Reject", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);

    render(<Changes run={awaitingRun} onRunUpdated={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "Approve" }));
    expect(screen.getByRole("button", { name: /Confirm approve/i })).toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("button", { name: /Confirm approve/i })).not.toBeInTheDocument();
  });

  it("Chat suggested-question chips send grounded questions and render badges", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ items: [], total: 0, limit: 50, offset: 0 }),
      })
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          run_id: 7,
          answer: "Verified targeted gain was +0.1200.",
          provider: "template",
          fallback_used: true,
          numbers_verified: true,
          unsupported_numbers: [],
        }),
      });
    vi.stubGlobal("fetch", fetchMock);

    render(<Chat runId={7} runStatus="awaiting_approval" runDetail={awaitingRun} />);
    const chip = await screen.findByRole("button", { name: SUGGESTED_QUESTIONS[0] });
    fireEvent.click(chip);

    await waitFor(() => {
      expect(screen.getByText("Verified targeted gain was +0.1200.")).toBeInTheDocument();
      expect(screen.getByText("Template fallback")).toBeInTheDocument();
      expect(screen.getByText("Numbers verified")).toBeInTheDocument();
    });
  });

  it("ModelAndData renders split bar, noise estimate, and suspect preview from /overview", async () => {
    const overview: RunOverviewResponse = {
      run_id: 7,
      status: "awaiting_approval",
      topology: "sequential_6",
      scenario_id: "demo_noisy_labels_large",
      scenario_description: "Synthetic noisy labels scenario",
      model_name: "demo::logreg",
      model_family: "sklearn",
      adapter_level: "refittable",
      task_type: "classification",
      dataset_name: "demo::demo_noisy_labels_large",
      dataset_row_count: 4000,
      dataset_col_count: 4,
      target_column: "target",
      sensitive_columns: ["grp"],
      split_sizes: { train: 2000, validation: 600, vault: 800, test: 600 },
      split_sizes_exact: false,
      top_features: ["f1", "f2"],
      noise_rate_estimate: 0.25,
      suspect_rows_count: 12,
      suspect_row_ids_preview: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
      group_metrics_before: { "group:grp=B:accuracy": 0.62 },
      group_metrics_after: { "group:grp=B:accuracy": 0.74 },
      detectors: [],
      diagnosis: {},
    };
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValueOnce({ ok: true, json: async () => overview })
    );

    render(<ModelAndData runId={7} />);
    await waitFor(() => {
      expect(screen.getByText(/Four-Way Split Sizes/i)).toBeInTheDocument();
      expect(screen.getByText(/Estimated \(50\/15\/20\/15 split ratios\)/i)).toBeInTheDocument();
      expect(screen.getByText(/25\.0%/)).toBeInTheDocument();
      expect(screen.getByText(/Suspect row IDs preview \(12 total\)/i)).toBeInTheDocument();
    });
  });
});
