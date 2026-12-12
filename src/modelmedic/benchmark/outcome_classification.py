"""Shared benchmark outcome classification and stratum summary helpers.

Used by both ``scripts/why_25_of_99.py`` and ``src/modelmedic/benchmark/report.py``
so report numbers and diagnostic breakdowns never diverge. Reads only aggregate benchmark result columns (no protected holdout splits).
"""

from __future__ import annotations

import math
from typing import Any

import polars as pl


def pick_column(cols: list[str], options: list[str]) -> str | None:
    """Return the first matching column name (case-insensitive) from *options*."""
    lower = {c.lower(): c for c in cols}
    for opt in options:
        if opt in lower:
            return lower[opt]
    return None


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return the 95% Wilson score confidence interval for ``k / n``."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def classify_benchmark_outcome(status: str, reason: str) -> str:
    """Map ``(final_status, stop_reason)`` into a canonical diagnostic bucket."""
    r = (reason or "").lower()
    if status == "accepted_awaiting_approval" or status == "ACCEPTED_AWAITING_APPROVAL":
        return "ACCEPTED"
    if status in ("no_failure_detected", "NO_FAILURE_DETECTED"):
        return "no failure detected (nothing to repair)"
    if status in ("critic_veto", "CRITIC_VETO"):
        return "critic veto on validation (holdout not read)"
    if status in ("no_safe_repair_original_kept", "NO_SAFE_REPAIR_ORIGINAL_KEPT"):
        if "no candidate beat original" in r:
            return "A: no attempt improved on VALIDATION (holdout never read)"
        if "insufficient" in r and "evidence" in r:
            return "B1: target group too small in holdout"
        has_margin = "below required margin" in r
        has_ci = "does not exclude zero" in r
        has_harm = "harm elsewhere" in r
        if has_harm and (has_margin or has_ci):
            return "B4: holdout gain too small AND harm over tolerance"
        if has_harm:
            return "B3: harm elsewhere over tolerance"
        if has_margin and has_ci:
            return "B2: holdout gain below margin and CI includes 0"
        if has_ci:
            return "B2b: gain ok but CI includes 0 (too little evidence)"
        if has_margin:
            return "B2c: gain below the 0.01 margin"
        return "other (see printed reasons)"
    return f"other status: {status}"


def summarize_clean_false_alarms_by_spec(
    df: pl.DataFrame,
    *,
    policy: str | None = None,
) -> dict[str, Any]:
    """Compute clean false alarms and false accepts by ``model_well_specified`` from *df*."""
    policies = sorted({str(p) for p in df["policy"].to_list()}) if "policy" in df.columns else []
    ref_pol = policy
    if ref_pol is None:
        if "fixed_playbook" in policies:
            ref_pol = "fixed_playbook"
        else:
            non_dn = [p for p in policies if p != "do_nothing"]
            ref_pol = non_dn[0] if non_dn else (policies[0] if policies else "")

    clean_df = (
        df.filter((pl.col("policy") == ref_pol) & (pl.col("failure_family") == "clean"))
        if ref_pol
        else df.filter(pl.col("failure_family") == "clean")
    )

    def _stratum_stats(sub: pl.DataFrame) -> dict[str, Any]:
        n = sub.height
        fa = sub.filter(pl.col("attempts_count") > 0).height if ref_pol != "do_nothing" else 0
        facc = sub.filter(pl.col("accepted")).height
        fa_lo, fa_hi = wilson_ci(fa, n)
        acc_lo, acc_hi = wilson_ci(facc, n)
        return {
            "n": n,
            "false_alarms": fa,
            "false_alarm_rate": (fa / n) if n else 0.0,
            "false_alarm_wilson_ci": (fa_lo, fa_hi),
            "false_accepts": facc,
            "false_accept_rate": (facc / n) if n else 0.0,
            "false_accept_wilson_ci": (acc_lo, acc_hi),
        }

    well = _stratum_stats(clean_df.filter(pl.col("model_well_specified")))
    miss = _stratum_stats(clean_df.filter(~pl.col("model_well_specified")))
    total = _stratum_stats(clean_df)
    return {
        "policy": ref_pol,
        "well_specified": well,
        "misspecified": miss,
        "total": total,
    }


def summarize_outcome_causes(
    df: pl.DataFrame,
    *,
    primary_policy: str = "fixed_playbook",
    compare_policy: str = "try_everything",
) -> dict[str, Any]:
    """Compute decomposed outcome counts and gain ranges from benchmark rows."""
    policies = sorted({str(p) for p in df["policy"].to_list()})
    prim = primary_policy if primary_policy in policies else next((p for p in policies if p != "do_nothing"), policies[0])
    comp = compare_policy if compare_policy in policies and compare_policy != prim else None

    c_stat = pick_column(df.columns, ["final_status", "status", "pipeline_status", "outcome"]) or "final_status"
    c_reason = pick_column(df.columns, ["stop_reason", "verifier_reason", "reason"]) or "stop_reason"

    classified = df.with_columns(
        pl.struct([c_stat, c_reason])
        .map_elements(
            lambda s: classify_benchmark_outcome(str(s[c_stat]), str(s[c_reason])),
            return_dtype=pl.Utf8,
        )
        .alias("cause")
    )

    prim_df = classified.filter(pl.col("policy") == prim)
    comp_df = classified.filter(pl.col("policy") == comp) if comp else None

    def _gain_range(sub: pl.DataFrame) -> tuple[float, float] | None:
        if sub.height == 0 or "verifier_gain" not in sub.columns:
            return None
        g_min = sub["verifier_gain"].min()
        g_max = sub["verifier_gain"].max()
        if not isinstance(g_min, (int, float)) or not isinstance(g_max, (int, float)):
            return None
        return (float(g_min), float(g_max))

    # Family breakdown of accepted primary runs
    acc_prim = prim_df.filter(pl.col("cause") == "ACCEPTED")
    fam_counts = {
        str(r["failure_family"]): int(r["len"])
        for r in acc_prim.group_by("failure_family").len().sort("len", descending=True).to_dicts()
    }
    fam_text = ", ".join(f"`{k}` {v}" for k, v in fam_counts.items()) or "none"

    n_clean_total = prim_df.filter(pl.col("failure_family") == "clean").height
    n_clean_skip = prim_df.filter(
        (pl.col("failure_family") == "clean") & (pl.col("cause") == "no failure detected (nothing to repair)")
    ).height
    n_inj_skip = prim_df.filter(
        (pl.col("failure_family") != "clean") & (pl.col("cause") == "no failure detected (nothing to repair)")
    ).height

    b2b_prim = prim_df.filter(pl.col("cause") == "B2b: gain ok but CI includes 0 (too little evidence)")
    b2b_small = (
        b2b_prim.filter(pl.col("dataset_name") == "synth_credit_tabular").height
        if "dataset_name" in b2b_prim.columns
        else 0
    )

    buckets: list[tuple[str, tuple[str, ...], str]] = [
        ("ACCEPTED", ("ACCEPTED",), f"Verified & awaiting approval ({fam_text})"),
        (
            "No failure detected",
            ("no failure detected (nothing to repair)",),
            f"**(c)/(d)** `{n_clean_skip}/{n_clean_total}` clean scenarios rightly skipped; `{n_inj_skip}` materialized failure(s) skipped on full VAL.",
        ),
        (
            "B2: gain < margin & CI includes 0",
            ("B2: holdout gain below margin and CI includes 0",),
            "**(b)** Playbook spent budget on sub-optimal repair or **(c)/(d)** model tolerant to mild noise.",
        ),
        (
            "B4: gain too small & harm > tol",
            ("B4: holdout gain too small AND harm over tolerance",),
            "**(c)** Out-of-support feature shift or misspecification unrepairable within harm limit; **(d)** harm guard.",
        ),
        (
            "B2b: gain >= margin but CI includes 0",
            ("B2b: gain ok but CI includes 0 (too little evidence)",),
            f"**(c)** `{b2b_small}/{b2b_prim.height}` on small-sample dataset (`synth_credit_tabular`) -> wide bootstrap CIs; **(d)** calibrated CI rule.",
        ),
        (
            "B3: harm elsewhere > tol",
            ("B3: harm elsewhere over tolerance",),
            "**(b)** Aggressive group weighting harmed non-target groups; **(c)** misspecified linear baseline.",
        ),
        (
            "A: no VAL improvement",
            ("A: no attempt improved on VALIDATION (holdout never read)",),
            "**(c)/(d)** Mild noise / unrecoverable shift; holdout not read.",
        ),
        (
            "Critic veto / B2c (< margin)",
            ("critic veto on validation (holdout not read)", "B2c: gain below the 0.01 margin"),
            "**(b)** Critic veto on validation before trying later repair or gain just below margin.",
        ),
        (
            "B1: target group too small in holdout",
            ("B1: target group too small in holdout",),
            "**(c)/(d)** Insufficient target-group holdout evidence.",
        ),
    ]

    covered: set[str] = set()
    rows: list[dict[str, Any]] = []
    for label, match_causes, note in buckets:
        covered.update(match_causes)
        p_sub = prim_df.filter(pl.col("cause").is_in(list(match_causes)))
        c_sub = comp_df.filter(pl.col("cause").is_in(list(match_causes))) if comp_df is not None else None
        p_cnt = p_sub.height
        c_cnt = c_sub.height if c_sub is not None else None
        if label == "B1: target group too small in holdout" and p_cnt == 0 and (c_cnt or 0) == 0:
            continue
        reaches_verifier = label == "ACCEPTED" or label.startswith("B") or "B2c" in label
        gr = _gain_range(p_sub) if reaches_verifier else None
        rows.append({
            "label": label,
            "primary_count": p_cnt,
            "compare_count": c_cnt,
            "gain_range": gr,
            "explanation": note,
        })

    other_prim = prim_df.filter(~pl.col("cause").is_in(list(covered)))
    other_comp = comp_df.filter(~pl.col("cause").is_in(list(covered))) if comp_df is not None else None
    if other_prim.height > 0 or (other_comp is not None and other_comp.height > 0):
        rows.append({
            "label": "Other",
            "primary_count": other_prim.height,
            "compare_count": other_comp.height if other_comp is not None else None,
            "gain_range": _gain_range(other_prim),
            "explanation": "Other pipeline statuses.",
        })

    return {
        "primary_policy": prim,
        "compare_policy": comp,
        "n_scenarios": prim_df.height,
        "primary_accepted": acc_prim.height,
        "rows": rows,
    }
