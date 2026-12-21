import type { RunEvent } from "../types/events";

export const PIPELINE_AGENTS = [
  "Inspector",
  "Investigator",
  "Strategist",
  "Fixer",
  "Critic",
  "Verifier",
] as const;

export type PipelineNodeState = "pending" | "running" | "succeeded" | "failed";

export function derivePipelineNodeStates(
  events: RunEvent[]
): Record<(typeof PIPELINE_AGENTS)[number], PipelineNodeState> {
  const states: Record<string, PipelineNodeState> = {};
  for (const name of PIPELINE_AGENTS) {
    states[name] = "pending";
  }
  for (const ev of events) {
    const match = PIPELINE_AGENTS.find(
      (a) => a.toLowerCase() === ev.agent.toLowerCase()
    );
    if (!match) continue;
    const raw = typeof ev.payload?.agent_status === "string" ? ev.payload.agent_status : "";
    if (raw === "started") {
      states[match] = "running";
    } else if (raw === "succeeded") {
      states[match] = "succeeded";
    } else if (raw === "failed") {
      states[match] = "failed";
    }
  }
  return states as Record<(typeof PIPELINE_AGENTS)[number], PipelineNodeState>;
}

const NODE_STYLE: Record<PipelineNodeState, string> = {
  pending:
    "border-slate-200 bg-slate-50 text-slate-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400",
  running:
    "border-indigo-500 bg-indigo-50 text-indigo-800 ring-2 ring-indigo-200 animate-pulse dark:border-indigo-400 dark:bg-indigo-950/60 dark:text-indigo-200 dark:ring-indigo-900",
  succeeded:
    "border-emerald-500 bg-emerald-50 text-emerald-800 dark:border-emerald-600 dark:bg-emerald-950/50 dark:text-emerald-200",
  failed:
    "border-rose-500 bg-rose-50 text-rose-800 dark:border-rose-600 dark:bg-rose-950/50 dark:text-rose-200",
};

const NODE_ICON: Record<PipelineNodeState, string> = {
  pending: "○",
  running: "●",
  succeeded: "✓",
  failed: "✕",
};

interface AgentPipelineDiagramProps {
  events: RunEvent[];
}

export function AgentPipelineDiagram({ events }: AgentPipelineDiagramProps) {
  const states = derivePipelineNodeStates(events);

  return (
    <div
      aria-label="Agent pipeline diagram"
      className="flex flex-wrap items-center gap-2 rounded-lg border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900"
    >
      {PIPELINE_AGENTS.map((agent, idx) => {
        const st = states[agent];
        return (
          <div key={agent} className="flex items-center gap-2">
            <div
              data-agent-node={agent}
              data-agent-state={st}
              className={`flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-xs font-semibold transition-all duration-200 ${NODE_STYLE[st]}`}
            >
              <span aria-hidden="true">{NODE_ICON[st]}</span>
              <span>{agent}</span>
            </div>
            {idx < PIPELINE_AGENTS.length - 1 && (
              <span aria-hidden="true" className="text-slate-300 dark:text-slate-600">
                →
              </span>
            )}
          </div>
        );
      })}
    </div>
  );
}
