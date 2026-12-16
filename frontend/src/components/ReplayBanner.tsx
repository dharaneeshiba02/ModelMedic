interface ReplayBannerProps {
  runId: number;
  isFinished: boolean;
}

export function ReplayBanner({ runId, isFinished }: ReplayBannerProps) {
  if (!isFinished) return null;
  return (
    <div
      role="status"
      className="mb-4 rounded-lg border border-sky-300 bg-sky-50 px-4 py-2.5 text-sm font-medium text-sky-900 dark:border-sky-800 dark:bg-sky-950/60 dark:text-sky-200"
    >
      Replay of run #{runId} (loaded from stored backend events)
    </div>
  );
}
