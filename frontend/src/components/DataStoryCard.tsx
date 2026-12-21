import type { DataStorySection } from "../types/events";

interface DataStoryCardProps {
  sections?: DataStorySection[];
  heading?: string;
}

export function DataStoryCard({
  sections,
  heading = "What happened to your data",
}: DataStoryCardProps) {
  if (!sections || sections.length === 0) {
    return null;
  }

  return (
    <section
      aria-label={heading}
      className="mm-slide-in rounded-lg border border-indigo-200 bg-white p-5 shadow-sm dark:border-indigo-900/70 dark:bg-slate-900"
    >
      <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">{heading}</h2>
      <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
        Evidence-grounded summary built deterministically from stored run metrics.
      </p>
      <ol className="mt-4 space-y-3">
        {sections.map((sec, idx) => (
          <li
            key={sec.key}
            className="flex gap-3 rounded-md border border-slate-100 bg-slate-50/70 p-3 text-sm dark:border-slate-800 dark:bg-slate-950/50"
          >
            <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-indigo-100 font-mono text-[11px] font-bold text-indigo-700 dark:bg-indigo-950 dark:text-indigo-300">
              {idx + 1}
            </span>
            <div>
              <div className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                {sec.title}
              </div>
              <p className="mt-0.5 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                {sec.body}
              </p>
            </div>
          </li>
        ))}
      </ol>
    </section>
  );
}
