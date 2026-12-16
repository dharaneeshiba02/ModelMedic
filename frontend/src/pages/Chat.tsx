import React, { useEffect, useState } from "react";
import { ApiError, getChatHistory, postChat } from "../api/client";
import type { ChatMessageItem } from "../types/events";

interface ChatProps {
  runId: number | null;
  runStatus: string;
}

interface DisplayMessage {
  id: string;
  role: string;
  content: string;
  provider?: string | null;
  fallbackUsed?: boolean;
  numbersVerified?: boolean;
}

export const Chat: React.FC<ChatProps> = ({ runId, runStatus }) => {
  const [messages, setMessages] = useState<DisplayMessage[]>([]);
  const [question, setQuestion] = useState("");
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);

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
          setError(err instanceof ApiError ? err.message : "Failed to load chat history.");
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

  if (runId === null) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-6 text-sm text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
        Start or select a run first to ask questions about it.
      </div>
    );
  }

  const isRunning = runStatus === "queued" || runStatus === "running";

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = question.trim();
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
        if (err.status === 409) {
          setError("Run is still running (409). Wait until it finishes before chatting.");
        } else if (err.status === 429) {
          setError("Chat rate limit reached (429). Please wait before asking another question.");
        } else {
          setError(err.message);
        }
      } else {
        setError("Failed to send chat message.");
      }
    } finally {
      setSending(false);
    }
  };

  return (
    <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-lg font-semibold">Grounded Chat (Run #{runId})</h2>
        <span className="text-xs text-slate-500 dark:text-slate-400">
          Explain-only • numbers checked against run evidence
        </span>
      </div>

      {isRunning && (
        <div className="mt-3 rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-800 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-200">
          Run #{runId} is still {runStatus}. Grounded chat is available once the run finishes.
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="mt-3 rounded-md border border-rose-300 bg-rose-50 px-3 py-2 text-sm text-rose-800 dark:border-rose-800 dark:bg-rose-950/60 dark:text-rose-200"
        >
          {error}
        </div>
      )}

      <div className="mt-4 space-y-3">
        {loadingHistory ? (
          <p className="text-sm text-slate-500">Loading chat history...</p>
        ) : messages.length === 0 ? (
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Ask a question about findings, repairs, or the Verifier decision.
          </p>
        ) : (
          messages.map((m) => (
            <div
              key={m.id}
              className={`rounded-md border p-3 text-sm ${
                m.role === "user"
                  ? "border-blue-200 bg-blue-50/60 dark:border-blue-900 dark:bg-blue-950/30"
                  : "border-slate-200 bg-slate-50 dark:border-slate-800 dark:bg-slate-950/60"
              }`}
            >
              <div className="mb-1 flex flex-wrap items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
                <span className="font-semibold uppercase">{m.role}</span>
                {m.role === "assistant" && m.provider && <span>provider: {m.provider}</span>}
                {m.role === "assistant" && m.fallbackUsed && (
                  <span className="rounded bg-amber-100 px-1.5 py-0.5 font-medium text-amber-800 dark:bg-amber-900/50 dark:text-amber-200">
                    Template fallback
                  </span>
                )}
                {m.role === "assistant" && m.numbersVerified !== undefined && (
                  <span>{m.numbersVerified ? "numbers verified" : "unverified numbers"}</span>
                )}
              </div>
              <p className="whitespace-pre-wrap text-slate-800 dark:text-slate-200">{m.content}</p>
            </div>
          ))
        )}
      </div>

      <form onSubmit={handleSubmit} className="mt-4 flex gap-2">
        <label htmlFor="chat-question-input" className="sr-only">
          Ask a question about this run
        </label>
        <input
          id="chat-question-input"
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Why was this repair accepted or rejected?"
          className="flex-1 rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-500 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
        />
        <button
          type="submit"
          disabled={sending || question.trim().length === 0}
          className="rounded-md bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {sending ? "Sending..." : "Ask"}
        </button>
      </form>
    </section>
  );
};
