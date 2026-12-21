import { useEffect, useState } from "react";

interface CountUpNumberProps {
  value: number;
  decimals?: number;
  prefix?: string;
  suffix?: string;
  signed?: boolean;
  className?: string;
}

function prefersReducedMotion(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

export function CountUpNumber({
  value,
  decimals = 4,
  prefix = "",
  suffix = "",
  signed = false,
  className,
}: CountUpNumberProps) {
  const [display, setDisplay] = useState<number>(() =>
    prefersReducedMotion() ? value : 0
  );

  useEffect(() => {
    if (prefersReducedMotion()) {
      setDisplay(value);
      return;
    }
    const start = performance.now();
    const durationMs = 450;
    let rafId = 0;
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / durationMs);
      const eased = 1 - Math.pow(1 - t, 3);
      setDisplay(value * eased);
      if (t < 1) {
        rafId = requestAnimationFrame(tick);
      } else {
        setDisplay(value);
      }
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [value]);

  const sign = signed && display > 0 ? "+" : "";
  return (
    <span className={className}>
      {prefix}
      {sign}
      {display.toFixed(decimals)}
      {suffix}
    </span>
  );
}
