export type AgentTopology = "plain_loop" | "sequential_6" | "parallel_critic";

export const RUN_EVENT_TYPES = [
  "run_started",
  "detector_progress",
  "detector_result",
  "diagnostic_result",
  "chooser_selected",
  "repair_started",
  "repair_attempt_result",
  "verifier_result",
  "stop_triggered",
  "run_finished",
  "run_failed",
] as const;

export type RunEventType = (typeof RUN_EVENT_TYPES)[number];

export interface RunEventPayload {
  agent_status?: "started" | "succeeded" | "failed" | string;
  top_features?: string[];
  [key: string]: unknown;
}

export interface RunEvent {
  run_id: number;
  seq_no: number;
  timestamp: string;
  agent: string;
  event_type: RunEventType;
  status_text: string;
  progress: { current: number; total: number } | null;
  payload: RunEventPayload;
}

export interface ScenarioItem {
  scenario_id: string;
  title: string;
  failure_family: string;
  model_family: string;
  severity: number;
  n_rows: number;
  description: string;
}

export interface ScenarioListResponse {
  items: ScenarioItem[];
  total: number;
}

export interface StartRunRequest {
  scenario_id: string;
  topology: AgentTopology;
  seed?: number;
}

export interface StartRunResponse {
  run_id: number;
  scenario_id: string;
  topology: AgentTopology;
  status: string;
}

export type ApprovalDecision = "approved" | "rejected" | "pending" | "not_applicable";

export interface ApprovalStatus {
  decision: ApprovalDecision;
  decided_at: string | null;
  reviewer: string | null;
  notes: string | null;
}

export interface RunListItem {
  run_id: number;
  dataset_id: number;
  model_id: number;
  topology: string;
  status: string;
  accepted_repair: string | null;
  approval: ApprovalStatus;
  created_at: string;
  finished_at: string | null;
}

export interface RunListResponse {
  items: RunListItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface ConfidenceInterval {
  lower: number;
  upper: number;
  level: number;
}

export interface VerificationResult {
  accepted: boolean;
  reason: string;
  targeted_gain: number;
  harm_elsewhere: number;
  confidence_interval: ConfidenceInterval;
  run_id: string;
  thresholds_used: Record<string, number>;
  vault_before: Record<string, number>;
  vault_after: Record<string, number>;
  cached: boolean;
}

export interface ChangesSummaryResponse {
  run_id: number;
  status: string;
  display_status: string;
  submitted_candidate_id: string | null;
  accepted: boolean;
  targeted_gain: number | null;
  harm_elsewhere: number | null;
  reason: string;
  group_metrics_before: Record<string, number>;
  group_metrics_after: Record<string, number>;
}

export interface FindingSummary {
  failure_type: string;
  affected_group: string | null;
  affected_columns: string[];
  evidence_numbers: Record<string, number>;
  severity: number;
  sample_size: number;
  confidence_interval: ConfidenceInterval;
  used_sampling: boolean;
  suspect_row_ids: number[];
  per_class_rates: Record<string, number>;
  suspect_concentration_group: string | null;
  notes: string;
}

export interface PipelineAttempt {
  action_id: string;
  repair_name: string;
  status: string;
  time_cost_sec: number;
  reward: number;
  val_targeted_delta: number;
  val_overall_delta: number;
  reason: string;
}

export interface RunDetailResponse {
  run_id: number;
  status: string;
  topology: string;
  accepted_repair: string | null;
  approval: ApprovalStatus;
  findings: FindingSummary[];
  diagnosis: Record<string, unknown>;
  attempts: PipelineAttempt[];
  verification_result: VerificationResult | null;
  changes: ChangesSummaryResponse;
  stop_reason: string;
  total_time_sec: number;
  chooser_used: string;
}

export interface PollEventsResponse {
  run_id: number;
  events: RunEvent[];
  closed: boolean;
  run_status: string;
}

export interface ApprovalRequest {
  reviewer: string;
  notes?: string;
}

export interface ApprovalResponse {
  run_id: number;
  decision: "approved" | "rejected";
  reviewer: string;
  notes: string | null;
  run_status: string;
  decided_at: string;
}

export interface ChatPostResponse {
  run_id: number;
  answer: string;
  provider: string;
  fallback_used: boolean;
  numbers_verified: boolean;
  unsupported_numbers: string[];
}

export interface ChatMessageItem {
  id: number;
  run_id: number;
  role: "user" | "assistant" | "system" | string;
  provider: string | null;
  content: string;
  numbers_verified: boolean;
  created_at: string;
}

export interface ChatHistoryResponse {
  items: ChatMessageItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface DataStorySection {
  key: string;
  title: string;
  body: string;
}

export interface RunOverviewResponse {
  run_id: number;
  status: string;
  topology: string;
  scenario_id: string | null;
  scenario_description: string | null;
  model_name: string;
  model_family: string;
  adapter_level: string;
  task_type: string;
  dataset_name: string;
  dataset_row_count: number;
  dataset_col_count: number;
  target_column: string | null;
  sensitive_columns: string[];
  split_sizes: Record<string, number>;
  split_sizes_exact: boolean;
  top_features: string[];
  noise_rate_estimate: number | null;
  suspect_rows_count: number;
  suspect_row_ids_preview: number[];
  group_metrics_before: Record<string, number>;
  group_metrics_after: Record<string, number>;
  detectors: FindingSummary[];
  diagnosis: Record<string, unknown>;
  data_story?: DataStorySection[];
}
