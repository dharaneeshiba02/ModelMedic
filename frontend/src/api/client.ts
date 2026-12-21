import {
  RUN_EVENT_TYPES,
  type AgentTopology,
  type ApprovalRequest,
  type ApprovalResponse,
  type ApprovalStatus,
  type ChangesSummaryResponse,
  type ChatHistoryResponse,
  type ChatMessageItem,
  type ChatPostResponse,
  type ConfidenceInterval,
  type FindingSummary,
  type PipelineAttempt,
  type PollEventsResponse,
  type RunDetailResponse,
  type RunEvent,
  type RunEventType,
  type RunListItem,
  type RunListResponse,
  type RunOverviewResponse,
  type ScenarioItem,
  type ScenarioListResponse,
  type StartRunRequest,
  type StartRunResponse,
  type VerificationResult,
} from "../types/events";

export type ApiErrorKind = "http" | "network" | "shape";

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;
  readonly kind: ApiErrorKind;

  constructor(status: number, detail: string, kind: ApiErrorKind = "http") {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.kind = kind;
  }
}

export function formatClientError(err: unknown, fallback: string): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error && err.message) return err.message;
  return fallback;
}

export function getApiBaseUrl(): string {
  const raw = import.meta.env?.VITE_API_BASE_URL;
  return typeof raw === "string" && raw.trim() ? raw.trim().replace(/\/+$/, "") : "";
}

function formatHttpError(label: string, status: number, rawDetail: string): string {
  if (status === 409) {
    return `${label} failed (409): ${rawDetail || "Run is not in a valid state for this action."}`;
  }
  if (status === 422) {
    return `${label} failed (422): ${rawDetail || "Invalid request parameters."}`;
  }
  if (status === 429) {
    return `${label} failed (429): ${rawDetail || "Rate limit exceeded; please wait a moment."}`;
  }
  if (status >= 500) {
    return `${label} failed (${status}): ${rawDetail || "Backend server error."}`;
  }
  return `${label} failed (${status}): ${rawDetail || "Request failed."}`;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function isFiniteNum(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

function isNullableNum(v: unknown): v is number | null {
  return v === null || isFiniteNum(v);
}

function isNullableStr(v: unknown): v is string | null {
  return v === null || typeof v === "string";
}

function isStrArray(v: unknown): v is string[] {
  return Array.isArray(v) && v.every((x) => typeof x === "string");
}

function isNumArray(v: unknown): v is number[] {
  return Array.isArray(v) && v.every((x) => isFiniteNum(x));
}

function isNumRecord(v: unknown): v is Record<string, number> {
  return isRecord(v) && Object.values(v).every((x) => isFiniteNum(x));
}

function isTopology(v: unknown): v is AgentTopology {
  return v === "plain_loop" || v === "sequential_6" || v === "parallel_critic";
}

function isRunEventType(v: unknown): v is RunEventType {
  return typeof v === "string" && (RUN_EVENT_TYPES as readonly string[]).includes(v);
}

function isConfidenceInterval(v: unknown): v is ConfidenceInterval {
  return isRecord(v) && isFiniteNum(v.lower) && isFiniteNum(v.upper) && isFiniteNum(v.level);
}

export function isScenarioItem(v: unknown): v is ScenarioItem {
  return (
    isRecord(v) &&
    typeof v.scenario_id === "string" &&
    typeof v.title === "string" &&
    typeof v.failure_family === "string" &&
    typeof v.model_family === "string" &&
    isFiniteNum(v.severity) &&
    isFiniteNum(v.n_rows) &&
    typeof v.description === "string"
  );
}

export function isScenarioListResponse(v: unknown): v is ScenarioListResponse {
  return (
    isRecord(v) &&
    Array.isArray(v.items) &&
    v.items.every(isScenarioItem) &&
    isFiniteNum(v.total)
  );
}

export function isStartRunResponse(v: unknown): v is StartRunResponse {
  return (
    isRecord(v) &&
    isFiniteNum(v.run_id) &&
    typeof v.scenario_id === "string" &&
    isTopology(v.topology) &&
    typeof v.status === "string"
  );
}

export function isApprovalStatus(v: unknown): v is ApprovalStatus {
  return (
    isRecord(v) &&
    (v.decision === "approved" ||
      v.decision === "rejected" ||
      v.decision === "pending" ||
      v.decision === "not_applicable") &&
    isNullableStr(v.decided_at) &&
    isNullableStr(v.reviewer) &&
    isNullableStr(v.notes)
  );
}

export function isRunListItem(v: unknown): v is RunListItem {
  return (
    isRecord(v) &&
    isFiniteNum(v.run_id) &&
    isFiniteNum(v.dataset_id) &&
    isFiniteNum(v.model_id) &&
    typeof v.topology === "string" &&
    typeof v.status === "string" &&
    isNullableStr(v.accepted_repair) &&
    isApprovalStatus(v.approval) &&
    typeof v.created_at === "string" &&
    isNullableStr(v.finished_at)
  );
}

export function isRunListResponse(v: unknown): v is RunListResponse {
  return (
    isRecord(v) &&
    Array.isArray(v.items) &&
    v.items.every(isRunListItem) &&
    isFiniteNum(v.total) &&
    isFiniteNum(v.limit) &&
    isFiniteNum(v.offset)
  );
}

export function isRunEvent(v: unknown): v is RunEvent {
  if (!isRecord(v)) return false;
  const progressOk =
    v.progress === null ||
    (isRecord(v.progress) && isFiniteNum(v.progress.current) && isFiniteNum(v.progress.total));
  return (
    isFiniteNum(v.run_id) &&
    isFiniteNum(v.seq_no) &&
    typeof v.timestamp === "string" &&
    typeof v.agent === "string" &&
    isRunEventType(v.event_type) &&
    typeof v.status_text === "string" &&
    progressOk &&
    isRecord(v.payload)
  );
}

export function isPollEventsResponse(v: unknown): v is PollEventsResponse {
  return (
    isRecord(v) &&
    isFiniteNum(v.run_id) &&
    Array.isArray(v.events) &&
    v.events.every(isRunEvent) &&
    typeof v.closed === "boolean" &&
    typeof v.run_status === "string"
  );
}

export function isFindingSummary(v: unknown): v is FindingSummary {
  return (
    isRecord(v) &&
    typeof v.failure_type === "string" &&
    isNullableStr(v.affected_group) &&
    isStrArray(v.affected_columns) &&
    isNumRecord(v.evidence_numbers) &&
    isFiniteNum(v.severity) &&
    isFiniteNum(v.sample_size) &&
    isConfidenceInterval(v.confidence_interval) &&
    typeof v.used_sampling === "boolean" &&
    isNumArray(v.suspect_row_ids) &&
    isNumRecord(v.per_class_rates) &&
    isNullableStr(v.suspect_concentration_group) &&
    typeof v.notes === "string"
  );
}

export function isPipelineAttempt(v: unknown): v is PipelineAttempt {
  return (
    isRecord(v) &&
    typeof v.action_id === "string" &&
    typeof v.repair_name === "string" &&
    typeof v.status === "string" &&
    isFiniteNum(v.time_cost_sec) &&
    isFiniteNum(v.reward) &&
    isFiniteNum(v.val_targeted_delta) &&
    isFiniteNum(v.val_overall_delta) &&
    typeof v.reason === "string"
  );
}

export function isVerificationResult(v: unknown): v is VerificationResult {
  return (
    isRecord(v) &&
    typeof v.accepted === "boolean" &&
    typeof v.reason === "string" &&
    isFiniteNum(v.targeted_gain) &&
    isFiniteNum(v.harm_elsewhere) &&
    isConfidenceInterval(v.confidence_interval) &&
    typeof v.run_id === "string" &&
    isNumRecord(v.thresholds_used) &&
    isNumRecord(v.vault_before) &&
    isNumRecord(v.vault_after) &&
    typeof v.cached === "boolean"
  );
}

export function isChangesSummaryResponse(v: unknown): v is ChangesSummaryResponse {
  return (
    isRecord(v) &&
    isFiniteNum(v.run_id) &&
    typeof v.status === "string" &&
    typeof v.display_status === "string" &&
    isNullableStr(v.submitted_candidate_id) &&
    typeof v.accepted === "boolean" &&
    isNullableNum(v.targeted_gain) &&
    isNullableNum(v.harm_elsewhere) &&
    typeof v.reason === "string" &&
    isNumRecord(v.group_metrics_before) &&
    isNumRecord(v.group_metrics_after)
  );
}

export function isRunDetailResponse(v: unknown): v is RunDetailResponse {
  return (
    isRecord(v) &&
    isFiniteNum(v.run_id) &&
    typeof v.status === "string" &&
    typeof v.topology === "string" &&
    isNullableStr(v.accepted_repair) &&
    isApprovalStatus(v.approval) &&
    Array.isArray(v.findings) &&
    v.findings.every(isFindingSummary) &&
    isRecord(v.diagnosis) &&
    Array.isArray(v.attempts) &&
    v.attempts.every(isPipelineAttempt) &&
    (v.verification_result === null || isVerificationResult(v.verification_result)) &&
    isChangesSummaryResponse(v.changes) &&
    typeof v.stop_reason === "string" &&
    isFiniteNum(v.total_time_sec) &&
    typeof v.chooser_used === "string"
  );
}

export function isApprovalResponse(v: unknown): v is ApprovalResponse {
  return (
    isRecord(v) &&
    isFiniteNum(v.run_id) &&
    (v.decision === "approved" || v.decision === "rejected") &&
    typeof v.reviewer === "string" &&
    isNullableStr(v.notes) &&
    typeof v.run_status === "string" &&
    typeof v.decided_at === "string"
  );
}

export function isChatMessageItem(v: unknown): v is ChatMessageItem {
  return (
    isRecord(v) &&
    isFiniteNum(v.id) &&
    isFiniteNum(v.run_id) &&
    typeof v.role === "string" &&
    isNullableStr(v.provider) &&
    typeof v.content === "string" &&
    typeof v.numbers_verified === "boolean" &&
    typeof v.created_at === "string"
  );
}

export function isChatHistoryResponse(v: unknown): v is ChatHistoryResponse {
  return (
    isRecord(v) &&
    Array.isArray(v.items) &&
    v.items.every(isChatMessageItem) &&
    isFiniteNum(v.total) &&
    isFiniteNum(v.limit) &&
    isFiniteNum(v.offset)
  );
}

export function isChatPostResponse(v: unknown): v is ChatPostResponse {
  return (
    isRecord(v) &&
    isFiniteNum(v.run_id) &&
    typeof v.answer === "string" &&
    typeof v.provider === "string" &&
    typeof v.fallback_used === "boolean" &&
    typeof v.numbers_verified === "boolean" &&
    isStrArray(v.unsupported_numbers)
  );
}

async function requestJson<T>(
  path: string,
  validate: (data: unknown) => data is T,
  expectedShape: string,
  init?: RequestInit
): Promise<T> {
  const baseUrl = getApiBaseUrl();
  const url = `${baseUrl}${path}`;
  const method = (init?.method ?? "GET").toUpperCase();
  const label = `${method} ${path}`;
  const hasBody = init?.body !== undefined;
  const headers: HeadersInit = {
    ...(hasBody ? { "Content-Type": "application/json" } : {}),
    ...(init?.headers ?? {}),
  };

  let res: Response;
  try {
    res = await fetch(url, { ...init, headers });
  } catch (err) {
    const target = baseUrl || "same-origin /api proxy";
    const msg = `Network error: could not reach ${target} for ${label} (is the backend running? CORS?)`;
    console.error(`[ModelMedic API] ${msg}`, err);
    throw new ApiError(0, msg, "network");
  }

  if (!res.ok) {
    let detail = "";
    try {
      const data = (await res.json()) as { detail?: unknown };
      if (typeof data.detail === "string") {
        detail = data.detail;
      } else if (Array.isArray(data.detail)) {
        detail = data.detail
          .map((d) =>
            typeof d === "object" && d && "msg" in d
              ? String((d as { msg: unknown }).msg)
              : JSON.stringify(d)
          )
          .join("; ");
      }
    } catch {
      detail = res.statusText ?? "";
    }
    const msg = formatHttpError(label, res.status, detail);
    console.error(`[ModelMedic API] ${msg}`, { status: res.status, url, detail });
    throw new ApiError(res.status, msg, "http");
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch (err) {
    const msg = `Unexpected response shape from ${label} (${res.status}): invalid JSON`;
    console.error(`[ModelMedic API] ${msg}`, err);
    throw new ApiError(res.status, msg, "shape");
  }

  if (!validate(data)) {
    const msg = `Unexpected response shape from ${label}: expected ${expectedShape}`;
    console.error(`[ModelMedic API] ${msg}`, data);
    throw new ApiError(res.status, msg, "shape");
  }

  return data;
}

export function listScenarios(): Promise<ScenarioListResponse> {
  return requestJson(
    "/api/scenarios",
    isScenarioListResponse,
    "{ items: ScenarioItem[], total: number }"
  );
}

export function startRun(body: StartRunRequest): Promise<StartRunResponse> {
  return requestJson(
    "/api/runs",
    isStartRunResponse,
    "StartRunResponse",
    {
      method: "POST",
      body: JSON.stringify(body),
    }
  );
}

export function listRuns(limit = 20, offset = 0): Promise<RunListResponse> {
  return requestJson(
    `/api/runs?limit=${limit}&offset=${offset}`,
    isRunListResponse,
    "{ items: RunListItem[], total: number, limit: number, offset: number }"
  );
}

export function getRun(runId: number): Promise<RunDetailResponse> {
  return requestJson(
    `/api/runs/${runId}`,
    isRunDetailResponse,
    "RunDetailResponse"
  );
}

export function isRunOverviewResponse(v: unknown): v is RunOverviewResponse {
  return (
    isRecord(v) &&
    isFiniteNum(v.run_id) &&
    typeof v.status === "string" &&
    typeof v.topology === "string" &&
    isNullableStr(v.scenario_id) &&
    isNullableStr(v.scenario_description) &&
    typeof v.model_name === "string" &&
    typeof v.model_family === "string" &&
    typeof v.adapter_level === "string" &&
    typeof v.task_type === "string" &&
    typeof v.dataset_name === "string" &&
    isFiniteNum(v.dataset_row_count) &&
    isFiniteNum(v.dataset_col_count) &&
    isNullableStr(v.target_column) &&
    isStrArray(v.sensitive_columns) &&
    isNumRecord(v.split_sizes) &&
    typeof v.split_sizes_exact === "boolean" &&
    isStrArray(v.top_features) &&
    isNullableNum(v.noise_rate_estimate) &&
    isFiniteNum(v.suspect_rows_count) &&
    isNumArray(v.suspect_row_ids_preview) &&
    isNumRecord(v.group_metrics_before) &&
    isNumRecord(v.group_metrics_after) &&
    Array.isArray(v.detectors) &&
    isRecord(v.diagnosis)
  );
}

export function getRunOverview(runId: number): Promise<RunOverviewResponse> {
  return requestJson(
    `/api/runs/${runId}/overview`,
    isRunOverviewResponse,
    "RunOverviewResponse"
  );
}

export function pollRunEvents(runId: number, afterSeq = 0): Promise<PollEventsResponse> {
  return requestJson(
    `/api/runs/${runId}/events/poll?after_seq=${afterSeq}`,
    isPollEventsResponse,
    "PollEventsResponse"
  );
}

export function approveRun(runId: number, body: ApprovalRequest): Promise<ApprovalResponse> {
  return requestJson(
    `/api/runs/${runId}/approve`,
    isApprovalResponse,
    "ApprovalResponse",
    {
      method: "POST",
      body: JSON.stringify(body),
    }
  );
}

export function rejectRun(runId: number, body: ApprovalRequest): Promise<ApprovalResponse> {
  return requestJson(
    `/api/runs/${runId}/reject`,
    isApprovalResponse,
    "ApprovalResponse",
    {
      method: "POST",
      body: JSON.stringify(body),
    }
  );
}

export function getChatHistory(runId: number): Promise<ChatHistoryResponse> {
  return requestJson(
    `/api/runs/${runId}/chat`,
    isChatHistoryResponse,
    "{ items: ChatMessageItem[], total: number, limit: number, offset: number }"
  );
}

export function postChat(runId: number, question: string): Promise<ChatPostResponse> {
  return requestJson(
    `/api/runs/${runId}/chat`,
    isChatPostResponse,
    "ChatPostResponse",
    {
      method: "POST",
      body: JSON.stringify({ question }),
    }
  );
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
  let closedByTerminal = false;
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
      const msg = formatClientError(err, `GET /api/runs/${runId}/events/poll failed.`);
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
    if (!active || closedByTerminal) return;
    void runPollLoop();
  };

  const handleSseMessage = (msg: Event) => {
    if (!active) return;
    const rawData = (msg as MessageEvent<string>).data;
    if (typeof rawData !== "string" || !rawData.trim()) return;
    let parsed: unknown;
    try {
      parsed = JSON.parse(rawData);
    } catch {
      return;
    }
    if (!isRunEvent(parsed)) {
      console.error("[ModelMedic API] Unexpected SSE RunEvent shape:", parsed);
      return;
    }
    emitBatch([parsed]);
    if (parsed.event_type === "run_finished" || parsed.event_type === "run_failed") {
      closedByTerminal = true;
      es?.close();
      es = null;
      handlers.onStatusChange?.("closed", parsed.event_type === "run_failed" ? "failed" : undefined);
    }
  };

  if (typeof EventSource === "undefined") {
    startPollingFallback();
  } else {
    try {
      handlers.onStatusChange?.("sse");
      es = new EventSource(`${getApiBaseUrl()}/api/runs/${runId}/events`);
      for (const eventType of RUN_EVENT_TYPES) {
        es.addEventListener(eventType, handleSseMessage);
      }
      es.onmessage = handleSseMessage;
      es.onerror = () => {
        if (!closedByTerminal) {
          startPollingFallback();
        }
      };
    } catch (err) {
      console.error("[ModelMedic API] EventSource setup failed; falling back to polling:", err);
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
