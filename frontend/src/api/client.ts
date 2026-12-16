import type {
  ApprovalRequest,
  ApprovalResponse,
  ChatHistoryResponse,
  ChatPostResponse,
  PollEventsResponse,
  RunDetailResponse,
  RunEvent,
  RunListResponse,
  ScenarioListResponse,
  StartRunRequest,
  StartRunResponse,
} from "../types/events";

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

export function getApiBaseUrl(): string {
  const raw = import.meta.env?.VITE_API_BASE_URL;
  return (typeof raw === "string" && raw.trim() ? raw.trim() : "http://127.0.0.1:8000").replace(
    /\/+$/,
    ""
  );
}

function formatHttpError(status: number, rawDetail: string): string {
  if (status === 409) return rawDetail || "Run is not in a valid state for this action (409).";
  if (status === 422) return rawDetail || "Invalid request parameters (422).";
  if (status === 429) return rawDetail || "Rate limit exceeded; please wait a moment (429).";
  if (status >= 500) return rawDetail || "Backend server error (500).";
  return rawDetail || `Request failed (${status}).`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${getApiBaseUrl()}${path}`;
  const res = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = "";
    try {
      const data = (await res.json()) as { detail?: unknown };
      if (typeof data.detail === "string") {
        detail = data.detail;
      } else if (Array.isArray(data.detail)) {
        detail = data.detail
          .map((d) => (typeof d === "object" && d && "msg" in d ? String((d as { msg: unknown }).msg) : JSON.stringify(d)))
          .join("; ");
      }
    } catch {
      detail = res.statusText;
    }
    throw new ApiError(res.status, formatHttpError(res.status, detail));
  }
  return (await res.json()) as T;
}

export function listScenarios(): Promise<ScenarioListResponse> {
  return requestJson<ScenarioListResponse>("/api/scenarios");
}

export function startRun(body: StartRunRequest): Promise<StartRunResponse> {
  return requestJson<StartRunResponse>("/api/runs", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function listRuns(limit = 20, offset = 0): Promise<RunListResponse> {
  return requestJson<RunListResponse>(`/api/runs?limit=${limit}&offset=${offset}`);
}

export function getRun(runId: number): Promise<RunDetailResponse> {
  return requestJson<RunDetailResponse>(`/api/runs/${runId}`);
}

export function pollRunEvents(runId: number, afterSeq = 0): Promise<PollEventsResponse> {
  return requestJson<PollEventsResponse>(`/api/runs/${runId}/events/poll?after_seq=${afterSeq}`);
}

export function approveRun(runId: number, body: ApprovalRequest): Promise<ApprovalResponse> {
  return requestJson<ApprovalResponse>(`/api/runs/${runId}/approve`, {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function rejectRun(runId: number, body: ApprovalRequest): Promise<ApprovalResponse> {
  return requestJson<ApprovalResponse>(`/api/runs/${runId}/reject`, {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function getChatHistory(runId: number): Promise<ChatHistoryResponse> {
  return requestJson<ChatHistoryResponse>(`/api/runs/${runId}/chat`);
}

export function postChat(runId: number, question: string): Promise<ChatPostResponse> {
  return requestJson<ChatPostResponse>(`/api/runs/${runId}/chat`, {
    method: "POST",
    body: JSON.stringify({ question }),
  });
}

export interface StreamHandlers {
  onEvents: (events: RunEvent[]) => void;
  onStatusChange?: (mode: "sse" | "polling" | "closed", runStatus?: string) => void;
  onError?: (message: string) => void;
  pollIntervalMs?: number;
}

/**
 * Subscribe to real backend RunEvents via SSE, falling back cleanly to JSON polling
 * (`/api/runs/{id}/events/poll?after_seq=N`) whenever SSE fails or is unavailable.
 */
export function subscribeRunEvents(runId: number, handlers: StreamHandlers): () => void {
  let active = true;
  let lastSeq = 0;
  let es: EventSource | null = null;
  let pollTimer: ReturnType<typeof setTimeout> | null = null;
  const pollDelay = handlers.pollIntervalMs ?? 500;

  const emitBatch = (batch: RunEvent[]) => {
    const fresh = batch.filter((ev) => ev.seq_no > lastSeq).sort((a, b) => a.seq_no - b.seq_no);
    if (fresh.length > 0) {
      lastSeq = fresh[fresh.length - 1].seq_no;
      handlers.onEvents(fresh);
    }
  };

  const runPollLoop = async () => {
    if (!active) return;
    handlers.onStatusChange?.("polling");
    try {
      const res = await pollRunEvents(runId, lastSeq);
      if (!active) return;
      emitBatch(res.events);
      if (res.closed) {
        handlers.onStatusChange?.("closed", res.run_status);
        return;
      }
      pollTimer = setTimeout(() => {
        void runPollLoop();
      }, pollDelay);
    } catch (err) {
      if (!active) return;
      const msg = err instanceof Error ? err.message : "Polling failed.";
      handlers.onError?.(msg);
      pollTimer = setTimeout(() => {
        void runPollLoop();
      }, pollDelay * 2);
    }
  };

  const startPollingFallback = () => {
    if (es) {
      es.close();
      es = null;
    }
    if (!active) return;
    void runPollLoop();
  };

  if (typeof EventSource === "undefined") {
    startPollingFallback();
  } else {
    try {
      handlers.onStatusChange?.("sse");
      es = new EventSource(`${getApiBaseUrl()}/api/runs/${runId}/events`);
      es.onmessage = (msg: MessageEvent<string>) => {
        if (!active) return;
        try {
          const ev = JSON.parse(msg.data) as RunEvent;
          emitBatch([ev]);
          if (ev.event_type === "run_finished" || ev.event_type === "run_failed") {
            es?.close();
            es = null;
            handlers.onStatusChange?.("closed");
          }
        } catch {
          // Ignore malformed keepalive frames
        }
      };
      es.onerror = () => {
        startPollingFallback();
      };
    } catch {
      startPollingFallback();
    }
  }

  return () => {
    active = false;
    if (es) {
      es.close();
      es = null;
    }
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
  };
}
