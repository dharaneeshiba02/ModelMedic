import { describe, expect, it } from "vitest";
import {
  isApprovalResponse,
  isChatHistoryResponse,
  isChatPostResponse,
  isPollEventsResponse,
  isRunDetailResponse,
  isRunListResponse,
  isScenarioListResponse,
  isStartRunResponse,
} from "../api/client";
import type {
  ApprovalResponse,
  ChangesSummaryResponse,
  ChatHistoryResponse,
  ChatMessageItem,
  ChatPostResponse,
  ConfidenceInterval,
  FindingSummary,
  PipelineAttempt,
  PollEventsResponse,
  RunDetailResponse,
  RunEvent,
  RunListItem,
  RunListResponse,
  ScenarioItem,
  ScenarioListResponse,
  StartRunResponse,
  VerificationResult,
} from "../types/events";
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

type AssertTrue<T extends true> = T;
type ExactKeys<A, B> = Exclude<keyof A, keyof B> extends never
  ? Exclude<keyof B, keyof A> extends never
    ? true
    : { missingFromFixture: Exclude<keyof B, keyof A> }
  : { missingFromTsType: Exclude<keyof A, keyof B> };

// Compile-time checks: `tsc --noEmit` fails if real backend fixtures and TS types diverge.
const _scenariosTypeCheck: ScenarioListResponse = scenariosFixture;
type WidenApproval = { decision: string; decided_at: string | null; reviewer: string | null; notes: string | null };
const _runsListTypeCheck: Omit<RunListResponse, "items"> & {
  items: Array<Omit<RunListItem, "approval"> & { approval: WidenApproval }>;
} = runsListFixture;
const _runDetailAwaitingTypeCheck: Omit<RunDetailResponse, "approval"> & { approval: WidenApproval } =
  runDetailAwaitingFixture;
const _runDetailApprovedTypeCheck: Omit<RunDetailResponse, "approval"> & { approval: WidenApproval } =
  runDetailApprovedFixture;
const _runDetailCleanTypeCheck: Omit<RunDetailResponse, "approval"> & { approval: WidenApproval } =
  runDetailCleanFixture;
const _chatPostTypeCheck: ChatPostResponse = chatPostFallbackFixture;
const _chatHistoryTypeCheck: ChatHistoryResponse = chatHistoryFixture;
const _startRunStructCheck: Omit<StartRunResponse, "topology"> & { topology: string } =
  startRunFixture;
const _pollStructCheck: Omit<PollEventsResponse, "events"> & {
  events: Array<Omit<RunEvent, "event_type"> & { event_type: string; progress: null }>;
} = eventsPollFixture;
const _approveStructCheck: Omit<ApprovalResponse, "decision"> & { decision: string } =
  approveRunFixture;

type _K1 = AssertTrue<ExactKeys<typeof scenariosFixture, ScenarioListResponse>>;
type _K2 = AssertTrue<ExactKeys<(typeof scenariosFixture.items)[number], ScenarioItem>>;
type _K3 = AssertTrue<ExactKeys<typeof startRunFixture, StartRunResponse>>;
type _K4 = AssertTrue<ExactKeys<typeof runsListFixture, RunListResponse>>;
type _K5 = AssertTrue<ExactKeys<(typeof runsListFixture.items)[number], RunListItem>>;
type _K6 = AssertTrue<ExactKeys<typeof runDetailAwaitingFixture, RunDetailResponse>>;
type _K7 = AssertTrue<
  ExactKeys<(typeof runDetailAwaitingFixture.findings)[number], FindingSummary>
>;
type _K8 = AssertTrue<
  ExactKeys<
    (typeof runDetailAwaitingFixture.findings)[number]["confidence_interval"],
    ConfidenceInterval
  >
>;
type _K9 = AssertTrue<
  ExactKeys<(typeof runDetailAwaitingFixture.attempts)[number], PipelineAttempt>
>;
type _K10 = AssertTrue<
  ExactKeys<NonNullable<typeof runDetailAwaitingFixture.verification_result>, VerificationResult>
>;
type _K11 = AssertTrue<
  ExactKeys<typeof runDetailAwaitingFixture.changes, ChangesSummaryResponse>
>;
type _K12 = AssertTrue<ExactKeys<typeof eventsPollFixture, PollEventsResponse>>;
type _K13 = AssertTrue<ExactKeys<(typeof eventsPollFixture.events)[number], RunEvent>>;
type _K14 = AssertTrue<ExactKeys<typeof approveRunFixture, ApprovalResponse>>;
type _K15 = AssertTrue<ExactKeys<typeof chatPostFallbackFixture, ChatPostResponse>>;
type _K16 = AssertTrue<ExactKeys<typeof chatHistoryFixture, ChatHistoryResponse>>;
type _K17 = AssertTrue<ExactKeys<(typeof chatHistoryFixture.items)[number], ChatMessageItem>>;

// Keep compile-time witness bindings referenced so `noUnusedLocals` stays happy.
void [
  _scenariosTypeCheck,
  _runsListTypeCheck,
  _runDetailAwaitingTypeCheck,
  _runDetailApprovedTypeCheck,
  _runDetailCleanTypeCheck,
  _chatPostTypeCheck,
  _chatHistoryTypeCheck,
  _startRunStructCheck,
  _pollStructCheck,
  _approveStructCheck,
];
type _KeyWitness = [
  _K1,
  _K2,
  _K3,
  _K4,
  _K5,
  _K6,
  _K7,
  _K8,
  _K9,
  _K10,
  _K11,
  _K12,
  _K13,
  _K14,
  _K15,
  _K16,
  _K17,
];
const _keyWitness: _KeyWitness | null = null;
void _keyWitness;

function assertExactKeys(obj: Record<string, unknown>, expectedKeys: readonly string[], label: string) {
  expect(Object.keys(obj).sort(), label).toEqual([...expectedKeys].sort());
}

describe("Backend-to-Frontend API contract fixtures", () => {
  it("validates every real TestClient JSON fixture against client guards and exact keys", () => {
    expect(isScenarioListResponse(scenariosFixture)).toBe(true);
    assertExactKeys(scenariosFixture, ["items", "total"], "ScenarioListResponse");
    assertExactKeys(
      scenariosFixture.items[0],
      ["scenario_id", "title", "failure_family", "model_family", "severity", "n_rows", "description"],
      "ScenarioItem"
    );

    expect(isStartRunResponse(startRunFixture)).toBe(true);
    assertExactKeys(
      startRunFixture,
      ["run_id", "scenario_id", "topology", "status"],
      "StartRunResponse"
    );

    expect(isRunListResponse(runsListFixture)).toBe(true);
    assertExactKeys(runsListFixture, ["items", "total", "limit", "offset"], "RunListResponse");
    assertExactKeys(
      runsListFixture.items[0],
      [
        "run_id",
        "dataset_id",
        "model_id",
        "topology",
        "status",
        "accepted_repair",
        "approval",
        "created_at",
        "finished_at",
      ],
      "RunListItem"
    );

    expect(isPollEventsResponse(eventsPollFixture)).toBe(true);
    assertExactKeys(
      eventsPollFixture,
      ["run_id", "events", "closed", "run_status"],
      "PollEventsResponse"
    );
    for (const ev of eventsPollFixture.events) {
      assertExactKeys(
        ev,
        ["run_id", "seq_no", "timestamp", "agent", "event_type", "status_text", "progress", "payload"],
        "RunEvent"
      );
    }

    for (const detail of [runDetailAwaitingFixture, runDetailApprovedFixture, runDetailCleanFixture]) {
      expect(isRunDetailResponse(detail)).toBe(true);
      assertExactKeys(
        detail,
        [
          "run_id",
          "status",
          "topology",
          "accepted_repair",
          "approval",
          "findings",
          "diagnosis",
          "attempts",
          "verification_result",
          "changes",
          "stop_reason",
          "total_time_sec",
          "chooser_used",
        ],
        "RunDetailResponse"
      );
      assertExactKeys(
        detail.approval,
        ["decision", "decided_at", "reviewer", "notes"],
        "ApprovalStatus"
      );
      expect("display_status" in detail.changes).toBe(true);
      expect("display_status" in detail).toBe(false);
    }

    const finding = runDetailAwaitingFixture.findings[0];
    assertExactKeys(
      finding,
      [
        "failure_type",
        "affected_group",
        "affected_columns",
        "evidence_numbers",
        "severity",
        "sample_size",
        "confidence_interval",
        "used_sampling",
        "suspect_row_ids",
        "per_class_rates",
        "suspect_concentration_group",
        "notes",
      ],
      "FindingSummary"
    );
    expect("confidence" in finding).toBe(false);

    const ver = runDetailAwaitingFixture.verification_result!;
    assertExactKeys(
      ver,
      [
        "accepted",
        "reason",
        "targeted_gain",
        "harm_elsewhere",
        "confidence_interval",
        "run_id",
        "thresholds_used",
        "vault_before",
        "vault_after",
        "cached",
      ],
      "VerificationResult"
    );

    expect(isApprovalResponse(approveRunFixture)).toBe(true);
    assertExactKeys(
      approveRunFixture,
      ["run_id", "decision", "reviewer", "notes", "run_status", "decided_at"],
      "ApprovalResponse"
    );

    expect(isChatPostResponse(chatPostFallbackFixture)).toBe(true);
    assertExactKeys(
      chatPostFallbackFixture,
      ["run_id", "answer", "provider", "fallback_used", "numbers_verified", "unsupported_numbers"],
      "ChatPostResponse"
    );

    expect(isChatHistoryResponse(chatHistoryFixture)).toBe(true);
    assertExactKeys(chatHistoryFixture, ["items", "total", "limit", "offset"], "ChatHistoryResponse");
    assertExactKeys(
      chatHistoryFixture.items[0],
      ["id", "run_id", "role", "provider", "content", "numbers_verified", "created_at"],
      "ChatMessageItem"
    );
  });

  it("rejects mismatched shapes such as plain arrays or stale confidence/approval fields", () => {
    // Plain arrays must be rejected where paginated { items, total } objects are expected
    expect(isScenarioListResponse(scenariosFixture.items)).toBe(false);
    expect(isRunListResponse(runsListFixture.items)).toBe(false);
    expect(isChatHistoryResponse(chatHistoryFixture.items)).toBe(false);

    // Finding missing confidence_interval (stale `confidence` schema) must fail
    const badFindingDetail = structuredClone(runDetailAwaitingFixture) as unknown as Record<
      string,
      unknown
    >;
    const firstFinding = {
      ...(badFindingDetail.findings as Array<Record<string, unknown>>)[0],
    };
    delete firstFinding.confidence_interval;
    firstFinding.confidence = 0.91;
    badFindingDetail.findings = [firstFinding];
    expect(isRunDetailResponse(badFindingDetail)).toBe(false);

    // VerificationResult missing thresholds_used must fail
    const badVerDetail = structuredClone(runDetailAwaitingFixture) as unknown as Record<
      string,
      unknown
    >;
    const badVer = { ...(badVerDetail.verification_result as Record<string, unknown>) };
    delete badVer.thresholds_used;
    badVerDetail.verification_result = badVer;
    expect(isRunDetailResponse(badVerDetail)).toBe(false);

    // Unknown event_type must fail
    const badPoll = structuredClone(eventsPollFixture) as unknown as Record<string, unknown>;
    const badEv = { ...(badPoll.events as Array<Record<string, unknown>>)[0] };
    badEv.event_type = "invented_event_type";
    badPoll.events = [badEv];
    expect(isPollEventsResponse(badPoll)).toBe(false);
  });
});
