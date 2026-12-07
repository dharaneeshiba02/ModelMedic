"""Shared formatting for benchmark rates derived from integer counts."""


def format_rate_percent(count: int, total: int) -> str:
    """Format a non-negative count rate using round-half-up to one decimal place."""
    if total <= 0:
        return "0.0%"
    tenths = (count * 1000 + total // 2) // total
    return f"{tenths / 10:.1f}%"
