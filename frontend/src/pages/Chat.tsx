import React, { useEffect, useRef, useState } from "react";
import { ApiError, formatClientError, getChatHistory, postChat } from "../api/client";
import type { ChatMessageItem, RunDetailResponse } from "../types/events";
import { StatusBadge } from "../components/StatusBadge";

interface ChatProps {
  runId: number | null;
  runStatus: string;
  runDetail?: RunDetailResponse | null;
}

interface DisplayMessage {
  id: string;
  role: string;
  content: string;
  provider?: string | null;
  fallbackUsed?: boolean;
  numbersVerified?: boolean;
}

export const SUGGESTED_QUESTIONS = [
  "Why was it accepted or rejected?",
  "What was wrong with the model?",
  "Which repair was tried?",
  "How much better is it?",
  "Was any group harmed?",
  "What data was used?",
] as const;

export const Chat: React.FC<ChatProps> = ({ runId, runStatus, runDetail }) => {
  const [messages, setMessages] = useState<DisplayMessage[]>([]);
  const [question, setQuestion] = useState("");
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (runId === null) {
      setMessages([]);
      return;
    }
    let cancelled = false;
    async function load() {
      setLoadingHistory(true);
      setError(null);
      try {
        const hist = await getChatHistory(runId!);
        if (cancelled) return;
        setMessages(
          hist.items.map((m: ChatMessageItem) => ({
            id: `hist-${m.id}`,
            role: m.role,
            content: m.content,
            provider: m.provider,
            fallbackUsed: m.provider === "template",
            numbersVerified: m.numbers_verified,
          }))
        );
      } catch (err) {
        if (!cancelled) {
          setError(formatClientError(err, "Failed to load chat history."));
        }
      } finally {
        if (!cancelled) setLoadingHistory(false);
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, [runId]);

  useEffect(() => {
    endRef.current?.scrollIntoView?.({ behavior: "smooth" });
  }, [messages.length, sending]);

  if (runId === null) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-6 text-sm text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
        Start or select a run first to ask questions about it.
      </div>
    );
  }

  const effectiveStatus = runDetail?.status ?? runStatus;
  const isRunning = effectiveStatus === "queued" || effectiveStatus === "running";

  const sendQuestion = async (text: string) => {
    const trimmed = text.trim();
    if (!trimmed || sending) return;

    setSending(true);
    setError(null);
    try {
      const resp = await postChat(runId, trimmed);
      setMessages((prev) => [
        ...prev,
        { id: `u-${Date.now()}`, role: "user", content: trimmed },
        {
          id: `a-${Date.now()}`,
          role: "assistant",
          content: resp.answer,
          provider: resp.provider,
          fallbackUsed: resp.fallback_used,
          numbersVerified: resp.numbers_verified,
        },
      ]);
      setQuestion("");
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
      } else {
        setError(formatClientError(err, "Failed to send chat message."));
      }
    } finally {
      setSending(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await sendQuestion(question);
  };

  const handleCopy = async (id: string, content: string) => {
    try {
      await navigator.clipboard.writeText(content);
      setCopiedId(id);
      setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1500);
    } catch {
      // Clipboard may be unavailable in non-HTTPS contexts
    }
  };

  return (
    <div className="grid gap-5 lg:grid-cols-3">
      <section className="flex min-h-[28rem] flex-col rounded-lg border border-slate-200 bg-white shadow-sm lg:col-span-2 dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-5 py-3 dark:border-slate-800">
          <h2 className="text-base font-semibold">Grounded Chat (Run #{runId})</h2>
          <span className="text-xs text-slate-500 dark:text-slate-400">
            Explain-only • numbers verified against run evidence
          </span>
        </div>

        <div className="flex-1 space-y-3 overflow-y-auto p-5">
          {isRunning && (
            <div className="rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-800 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-200">
              Run #{runId} is still {effectiveStatus}. Grounded chat is available once the run finishes.
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="rounded-md border border-rose-300 bg-rose-50 px-3 py-2 text-sm text-rose-800 dark:border-rose-800 dark:bg-rose-950/60 dark:text-rose-200"
            >
              {error}
            </div>
          )}

          {loadingHistory ? (
            <p className="text-sm text-slate-500">Loading chat history...</p>
          ) : messages.length === 0 ? (
            <div className="space-y-3">
              <p className="text-sm text-slate-500 dark:text-slate-400">
                Ask a grounded question about findings, repairs, or the Verifier decision:
              </p>
              <div className="flex flex-wrap gap-2">
                {SUGGESTED_QUESTIONS.map((q) => (
                  <button
                    key={q}
                    type="button"
                    onClick={() => void sendQuestion(q)}
                    className="rounded-full border border-indigo-200 bg-indigo-50 px-3 py-1 text-xs font-medium text-indigo-700 transition-colors hover:bg-indigo-100 dark:border-indigo-900 dark:bg-indigo-950/50 dark:text-indigo-300 dark:hover:bg-indigo-900/60"
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((m) => {
              const isUser = m.role === "user";
              return (
                <div
                  key={m.id}
                  className={`mm-slide-in flex ${isUser ? "justify-end" : "justify-start"}`}
                >
                  <div
                    className={`max-w-[85%] rounded-2xl px-4 py-2.5 text-sm shadow-sm ${
                      isUser
                        ? "bg-indigo-600 text-white"
                        : "border border-slate-200 bg-slate-50 text-slate-800 dark:border-slate-800 dark:bg-slate-950/70 dark:text-slate-200"
                    }`}
                  >
                    {!isUser && (
                      <div className="mb-1.5 flex flex-wrap items-center gap-1.5 text-[11px] text-slate-500 dark:text-slate-400">
                        {m.provider && (
                          <span className="rounded bg-slate-200/70 px-1.5 py-0.5 font-mono dark:bg-slate-800">
                            {m.provider}
                          </span>
                        )}
                        <span
                          className={`rounded px-1.5 py-0.5 font-medium ${
                            m.fallbackUsed || m.provider === "template"
                              ? "bg-amber-100 text-amber-800 dark:bg-amber-900/50 dark:text-amber-200"
                              : "bg-indigo-100 text-indigo-800 dark:bg-indigo-900/50 dark:text-indigo-200"
                          }`}
                        >
                          {m.fallbackUsed || m.provider === "template"
                            ? "Template fallback"
                            : "LLM answer"}
                        </span>
                        {m.numbersVerified !== undefined && (
                          <span
                            className={`rounded px-1.5 py-0.5 font-medium ${
                              m.numbersVerified
                                ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-200"
                                : "bg-rose-100 text-rose-800 dark:bg-rose-900/50 dark:text-rose-200"
                            }`}
                          >
                            {m.numbersVerified ? "Numbers verified" : "Unverified numbers"}
                          </span>
                        )}
                        <button
                          type="button"
                          onClick={() => void handleCopy(m.id, m.content)}
                          className="ml-auto text-[11px] text-slate-500 hover:text-slate-800 dark:hover:text-slate-200"
                        >
                          {copiedId === m.id ? "Copied" : "Copy"}
                        </button>
                      </div>
                    )}
                    <p className="whitespace-pre-wrap">{m.content}</p>
                  </div>
                </div>
              );
            })
          )}

          {sending && (
            <div
              aria-label="Assistant typing"
              className="flex justify-start"
            >
              <div className="rounded-2xl border border-slate-200 bg-slate-50 px-4 py-2 text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-950/70">
                Thinking...
              </div>
            </div>
          )}
          <div ref={endRef} />
        </div>

        <form
          onSubmit={handleSubmit}
          className="sticky bottom-0 flex gap-2 border-t border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900"
        >
          <label htmlFor="chat-question-input" className="sr-only">
            Ask a question about this run
          </label>
          <input
            id="chat-question-input"
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Why was this repair accepted or rejected?"
            className="flex-1 rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
          />
          <button
            type="submit"
            disabled={sending || question.trim().length === 0}
            className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {sending ? "Sending..." : "Ask"}
          </button>
        </form>
      </section>

      <aside className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h3 className="text-sm font-semibold">Run Summary</h3>
        <div className="mt-3 space-y-3 text-xs">
          <div>
            <span className="text-slate-500 dark:text-slate-400">Verdict</span>
            <div className="mt-1">
              <StatusBadge status={runDetail?.changes?.display_status || effectiveStatus} />
            </div>
          </div>
          <div>
            <span className="text-slate-500 dark:text-slate-400">Submitted Repair</span>
            <p className="mt-0.5 font-mono font-medium">
              {runDetail?.changes?.submitted_candidate_id ?? runDetail?.accepted_repair ?? "None"}
            </p>
          </div>
          {runDetail?.changes?.targeted_gain !== null &&
            runDetail?.changes?.targeted_gain !== undefined && (
              <div>
                <span className="text-slate-500 dark:text-slate-400">Targeted Gain</span>
                <p className="mt-0.5 font-mono font-medium">
                  {runDetail.changes.targeted_gain >= 0 ? "+" : ""}
                  {runDetail.changes.targeted_gain.toFixed(4)}
                </p>
              </div>
            )}
          {runDetail?.changes?.harm_elsewhere !== null &&
            runDetail?.changes?.harm_elsewhere !== undefined && (
              <div>
                <span className="text-slate-500 dark:text-slate-400">Harm Elsewhere</span>
                <p className="mt-0.5 font-mono font-medium">
                  {runDetail.changes.harm_elsewhere.toFixed(4)}
                </p>
              </div>
            )}
          {messages.length > 0 && (
            <div className="border-t border-slate-100 pt-3 dark:border-slate-800">
              <span className="text-slate-500 dark:text-slate-400">Quick Prompts</span>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {SUGGESTED_QUESTIONS.slice(0, 4).map((q) => (
                  <button
                    key={q}
                    type="button"
                    onClick={() => void sendQuestion(q)}
                    className="rounded border border-slate-200 px-2 py-1 text-[11px] hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800"
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </aside>
    </div>
  );
};
