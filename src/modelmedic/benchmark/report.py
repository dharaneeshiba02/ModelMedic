"""Group G2 Markdown, CSV/Parquet, README sync, and optional PNG report exporter."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from modelmedic.benchmark.formatting import format_rate_percent
from modelmedic.benchmark.outcome_classification import (
    summarize_clean_false_alarms_by_spec,
    summarize_outcome_causes,
)
from modelmedic.benchmark.runner import summarize_benchmark_results
from modelmedic.benchmark.scaling import stage_row_caps
from modelmedic.data.settings_loader import AppSettings
from modelmedic.repairs.runner import redact_sensitive_text

DEFAULT_BENCHMARK_PARQUET = Path("data/benchmarks/benchmark_runs_medium.parquet")
DEFAULT_SCALING_PARQUET = Path("data/benchmarks/scaling_results.parquet")
DEFAULT_SCALING_JSON = Path("docs/reports/data/scaling_results.json")
DEFAULT_CALIBRATION_JSON = Path("docs/reports/data/calibration_studies.json")
README_RESULTS_BEGIN = "<!-- RESULTS:BEGIN -->"
README_RESULTS_END = "<!-- RESULTS:END -->"

BORDERLINE_VARIABILITY_CAVEAT = (
    "Borderline policies (random, smart@0.01) varied by +/-1 scenario between reruns "
    "of the same seed (random 15 vs 14, smart@0.01 19 vs 18), consistent with "
    "n_jobs-sensitive model fitting."
)


@dataclass(frozen=True)
class BenchmarkReportResult:
    """Paths to generated Markdown, CSV/Parquet, and optional PNG chart artifacts."""

    markdown_path: Path
    data_export_dir: Path
    charts_dir: Path
    charts_generated: tuple[Path, ...]
    scaling_included: bool
    outcomes_csv_path: Path | None = None
    readme_updated: bool = False


def _try_import_matplotlib() -> Any | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except Exception:
        return None


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "_No rows available._\n"
    sep = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines) + "\n"


def _flatten_csv_rows(rows: list[dict[str, Any]]) -> pl.DataFrame:
    flat = [
        {k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()}
        for r in rows
    ]
    return pl.DataFrame(flat)


def find_latest_benchmark_parquet(benchmarks_dir: Path = Path("data/benchmarks")) -> Path:
    """Return the newest benchmark_runs_*.parquet under benchmarks_dir, or raise loudly."""
    candidates = sorted(
        benchmarks_dir.glob("benchmark_runs_*.parquet"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"No benchmark_runs_*.parquet found in {benchmarks_dir}. "
            "Run `scripts/run_benchmark.py` first, or pass `--parquet <path>` explicitly."
        )
    return candidates[0]


def _git_short_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        out = res.stdout.strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _compute_provenance(
    *,
    benchmark_parquet_path: Path | None,
    df_g1: pl.DataFrame | None,
    eff_settings: dict[str, Any],
    default_seed: int,
) -> dict[str, Any]:
    policies = (
        sorted({str(p) for p in df_g1["policy"].to_list()})
        if df_g1 is not None and df_g1.height > 0 and "policy" in df_g1.columns
        else []
    )
    n_scenarios = (
        df_g1.select("scenario_id").n_unique()
        if df_g1 is not None and df_g1.height > 0 and "scenario_id" in df_g1.columns
        else 0
    )
    raw_seed = eff_settings.get("benchmark_seed", eff_settings.get("random_seed", default_seed))
    seed_val = int(raw_seed) if isinstance(raw_seed, (int, float)) else default_seed

    if benchmark_parquet_path is not None and benchmark_parquet_path.exists():
        pq_name = benchmark_parquet_path.name
        pq_sha = hashlib.sha256(benchmark_parquet_path.read_bytes()).hexdigest()
        mtime_utc = datetime.fromtimestamp(
            benchmark_parquet_path.stat().st_mtime, tz=UTC
        ).isoformat(timespec="seconds")
    else:
        pq_name = "in-memory DataFrame"
        pq_sha = "n/a"
        mtime_utc = datetime.now(tz=UTC).isoformat(timespec="seconds")

    return {
        "parquet_filename": pq_name,
        "sha256": pq_sha,
        "mtime_utc": mtime_utc,
        "seed": seed_val,
        "git_commit": _git_short_commit(),
        "scenario_count": n_scenarios,
        "policies": policies,
    }


def _is_artifact_source(src: object) -> bool:
    if not isinstance(src, str) or not src.strip():
        return False
    return "sha256:" in src and not src.strip().startswith("transcribed from ")


def _derive_d2_calibration_status(d2_study: dict[str, Any]) -> tuple[str, str]:
    """Return ``(column_header, detailed_status)`` from D2 entry ``source`` fields."""
    fallback_src = d2_study.get("source")
    entries: list[tuple[str, object]] = []
    if isinstance(d2_study.get("false_accept"), dict):
        entries.append(("false_accept", d2_study["false_accept"].get("source", fallback_src)))
    if isinstance(d2_study.get("winners_curse"), dict):
        entries.append(("winners_curse", d2_study["winners_curse"].get("source", fallback_src)))
    for p_row in d2_study.get("power_vs_holdout_size", []):
        if isinstance(p_row, dict):
            entries.append(
                (
                    f"power_vs_holdout_size[{p_row.get('holdout_pct', '?')}]",
                    p_row.get("source", fallback_src),
                )
            )

    if not entries:
        return "Recorded (transcribed, not re-verified)", "Recorded (transcribed, not re-verified)"

    measured = [name for name, src in entries if _is_artifact_source(src)]
    transcribed = [name for name, src in entries if not _is_artifact_source(src)]
    if measured and not transcribed:
        return "Measured (artifact-backed)", "Measured (artifact-backed)"
    if transcribed and not measured:
        return "Recorded (transcribed, not re-verified)", "Recorded (transcribed, not re-verified)"
    return (
        "Partly measured",
        f"Partly measured (artifact-backed: {', '.join(measured)}; "
        f"transcribed, not re-verified: {', '.join(transcribed)})",
    )


def _load_calibration_studies(calibration_json_path: Path | None) -> dict[str, Any]:
    if calibration_json_path is None or not calibration_json_path.exists():
        return {}
    data = json.loads(calibration_json_path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _load_scaling_inputs(
    *,
    scaling_df: pl.DataFrame | None,
    scaling_parquet_path: Path | None,
    scaling_json_path: Path | None,
) -> tuple[pl.DataFrame | None, dict[str, Any], bool]:
    if scaling_df is not None:
        return scaling_df, {}, scaling_df.height > 0

    if scaling_parquet_path is not None and scaling_parquet_path.exists():
        df = pl.read_parquet(scaling_parquet_path)
        s_json = scaling_parquet_path.with_suffix(".summary.json")
        summary = json.loads(s_json.read_text(encoding="utf-8")) if s_json.exists() else {}
        return df, summary if isinstance(summary, dict) else {}, df.height > 0

    # Only fall back to committed scaling JSON when caller used the default scaling_parquet_path
    # (or omitted it); an explicit non-default missing path means "scaling absent" for tests.
    allow_json_fallback = (
        scaling_parquet_path is None or scaling_parquet_path == DEFAULT_SCALING_PARQUET
    )
    if allow_json_fallback and scaling_json_path is not None and scaling_json_path.exists():
        payload = json.loads(scaling_json_path.read_text(encoding="utf-8"))
        rows = payload.get("rows", []) if isinstance(payload, dict) else []
        summary = payload.get("summary", {}) if isinstance(payload, dict) else {}
        if isinstance(rows, list) and rows:
            df = pl.DataFrame(rows)
            return df, summary if isinstance(summary, dict) else {}, df.height > 0

    return None, {}, False


def _format_ci_pair(ci: list[float] | tuple[float, float], *, is_pct: bool = False) -> str:
    lo, hi = float(ci[0]), float(ci[1])
    if is_pct:
        return f"`[{lo:.1%}, {hi:.1%}]`"
    return f"`[{lo:+.4f}, {hi:+.4f}]`"


def _format_overall_table_rows(overall_tbl: list[dict[str, Any]]) -> list[list[str]]:
    return [
        [
            f"`{r['policy']}`",
            str(r["n_scenarios"]),
            str(r["n_accepted"]),
            f"{format_rate_percent(int(r['n_accepted']), int(r['n_scenarios']))} {_format_ci_pair(r['accept_ci'], is_pct=True)}",
            f"{float(r['mean_final_gain']):+.4f} {_format_ci_pair(r['final_gain_ci'])}",
            f"{float(r['accepted_test_targeted_pos_share']):.1%} {_format_ci_pair(r['accepted_test_targeted_pos_wilson_ci'], is_pct=True)}",
            f"{float(r['accepted_mean_test_targeted_gain']):+.4f} {_format_ci_pair(r['accepted_test_targeted_gain_ci'])}",
            f"{float(r['accepted_mean_test_gain']):+.4f} {_format_ci_pair(r['accepted_test_gain_ci'])}",
            f"{float(r['clean_needless_repair_rate']):.1%}",
            f"{float(r['mean_attempts']):.2f}",
            f"{float(r['mean_time_sec']):.2f}",
        ]
        for r in overall_tbl
    ]


def _compute_stratum_counts_and_rows(
    df_g1: pl.DataFrame, overall_tbl: list[dict[str, Any]]
) -> tuple[int, int, int, dict[str, int], list[list[str]]]:
    n_all = df_g1.select("scenario_id").n_unique()
    unique_sc = df_g1.unique(subset=["scenario_id"])
    fam_counts = {
        str(r["failure_family"]): int(r["len"])
        for r in unique_sc.group_by("failure_family").len().sort("failure_family").to_dicts()
    }
    n_clean = fam_counts.get("clean", 0)
    n_inj = n_all - n_clean

    rows: list[list[str]] = []
    for overall_row in overall_tbl:
        policy = str(overall_row["policy"])
        policy_df = df_g1.filter(pl.col("policy") == policy)
        injected_df = policy_df.filter(pl.col("failure_family") != "clean")
        clean_df = policy_df.filter(pl.col("failure_family") == "clean")
        clean_fa = (
            0
            if policy == "do_nothing"
            else clean_df.filter(pl.col("attempts_count") > 0).height
        )
        clean_facc = clean_df.filter(pl.col("accepted")).height

        def _rate_cell(count: int, total: int) -> str:
            return f"{count}/{total} ({format_rate_percent(count, total)})"

        rows.append([
            f"`{policy}`",
            _rate_cell(int(overall_row["n_accepted"]), policy_df.height),
            _rate_cell(int(injected_df["accepted"].sum()), injected_df.height),
            _rate_cell(int(clean_df["accepted"].sum()), clean_df.height),
            _rate_cell(clean_fa, clean_df.height),
            _rate_cell(clean_facc, clean_df.height),
        ])
    return n_all, n_inj, n_clean, fam_counts, rows


def _format_why_table(why_summary: dict[str, Any]) -> tuple[str, str]:
    prim = str(why_summary["primary_policy"])
    comp = why_summary["compare_policy"]
    acc = int(why_summary["primary_accepted"])
    tot = int(why_summary["n_scenarios"])
    heading = f"Why {acc}/{tot}"

    headers = ["Cause / Outcome", f"`{prim}`"]
    if comp:
        headers.append(f"`{comp}`")
    headers.extend(["Holdout Gain Range", "Class & Root Explanation"])

    rows: list[list[str]] = []
    for item in why_summary["rows"]:
        gr = item["gain_range"]
        gr_text = f"`[{gr[0]:+.4f}, {gr[1]:+.4f}]`" if gr is not None else "—"
        row = [str(item["label"]), str(item["primary_count"])]
        if comp:
            row.append(str(item["compare_count"] if item["compare_count"] is not None else 0))
        row.extend([gr_text, str(item["explanation"])])
        rows.append(row)

    return heading, _md_table(headers, rows)


def _format_offline_chooser_bullets(offline_summary: dict[str, Any]) -> list[str]:
    splits = offline_summary.get("splits", offline_summary)
    if not isinstance(splits, dict) or not splits:
        return ["_Offline chooser summary not loaded._"]
    prov = offline_summary.get("provenance", {})
    n_sc = prov.get("n_scenarios", "?")
    n_rows = prov.get("target_rows", "?")
    ratios = prov.get("split_ratios", [])
    ratio_str = "/".join(str(round(float(r) * 100)) for r in ratios) if ratios else "n/a"
    src_text = offline_summary.get("source")
    src_note = f", `source={src_text}`" if src_text else ""
    lines = [
        f"- _Separate offline E-c study (`{n_sc}` scenarios, `{n_rows}` rows, `{ratio_str}` split, `eval_bootstrap_resamples={prov.get('eval_bootstrap_resamples', '?')}`, `verifier_bootstrap_resamples={prov.get('verifier_bootstrap_resamples', '?')}`{src_note})._"
    ]
    for mode_key in ("random", "leave_one_dataset_out", "leave_one_family_out"):
        mode_block = splits.get(mode_key)
        if not isinstance(mode_block, dict):
            continue
        arms = {str(a["arm"]): a for a in mode_block.get("summary", []) if isinstance(a, dict)}
        lin = arms.get("linucb")
        pb = arms.get("fixed_playbook")
        te = arms.get("try_everything")
        if not lin:
            continue
        pb_part = f" vs `fixed_playbook` (`{float(pb['mean_final_gain']):+.4f}`)" if pb else ""
        te_part = f", `try_everything` (`{float(te['mean_final_gain']):+.4f}`)" if te else ""
        lines.append(
            f"- **`{mode_key}` (`n={int(lin['n_scenarios'])}`):** `linucb` mean gain `{float(lin['mean_final_gain']):+.4f}`"
            f" (`[{float(lin['gain_ci_low']):+.4f}, {float(lin['gain_ci_high']):+.4f}]`){pb_part}{te_part}; needless-repair rate `{float(lin['needless_repair_rate']):.3f}`."
        )
    return lines


def _parse_cap_int(caps_text: str, key: str, default: int) -> int:
    m = re.search(rf"{re.escape(key)}=([\d,]+)", caps_text)
    if not m:
        return default
    return int(m.group(1).replace(",", ""))


def _format_scaling_stage_scope(
    stage: str,
    n_rows: int,
    raw_sampling_rate: Any,
    caps: list[dict[str, str]],
) -> str:
    """Render stage-accurate input scope/caps instead of applying detector_sample_rows/n_rows to all stages."""
    caps_by_stage = {c.get("stage", ""): c.get("caps", "") for c in caps}
    if stage == "split":
        return "1.000 (uncapped)"
    if stage in {"subgroup_detector", "noise_detector", "shift_detector", "diagnostics"}:
        caps_text = caps_by_stage.get(stage, "")
        det_cap = _parse_cap_int(caps_text, "detector_sample_rows", 20_000)
        extra = ""
        if stage == "shift_detector":
            dom_cap = _parse_cap_int(caps_text, "_MAX_DOMAIN_ROWS_PER_SPLIT", 3_000)
            extra = f"; AUC {dom_cap:,}/split"
        elif stage == "diagnostics":
            shap_cap = _parse_cap_int(caps_text, "detector_shap_max_rows", 1_000)
            perm_cap = _parse_cap_int(caps_text, "detector_perm_max_rows", 2_000)
            extra = f"; SHAP {shap_cap:,}, perm {perm_cap:,}"
        prefix = "1.000 " if n_rows <= det_cap else ""
        return f"{prefix}(<= {det_cap:,}/split{extra})" if prefix else f"<= {det_cap:,}/split{extra}"
    if stage in {"refit_repair", "noise_repair", "threshold_repair"}:
        rep_text = caps_by_stage.get("refit_repair / noise_repair / threshold_repair", "")
        rep_cap = _parse_cap_int(rep_text, "repair_sample_rows", 50_000)
        return f"1.000 (<= {rep_cap:,}/split)" if n_rows <= rep_cap else f"<= {rep_cap:,}/split"
    if stage == "verifier":
        ver_text = caps_by_stage.get("verifier", "")
        m = re.search(r"holdout split \(([^)]+)\)", ver_text)
        desc = m.group(1) if m else "uncapped"
        return f"1.000 of holdout ({desc})"
    if stage == "full_pipeline":
        return "mixed (per-stage caps)"
    return f"{float(raw_sampling_rate):.3f}"


def _format_scaling_summary(
    df_scale: pl.DataFrame, scale_summary: dict[str, Any]
) -> tuple[str, list[str]]:
    fp_rows = df_scale.filter(pl.col("stage") == "full_pipeline")
    wall_src = fp_rows if fp_rows.height > 0 else df_scale
    wall_col = "wall_median_sec" if "wall_median_sec" in wall_src.columns else "wall_sec"
    x_s = float(wall_src[wall_col].min())  # type: ignore[arg-type]
    y_s = float(wall_src[wall_col].max())  # type: ignore[arg-type]
    a_mb = float(df_scale["peak_rss_mb"].min())  # type: ignore[arg-type]
    b_mb = float(df_scale["peak_rss_mb"].max())  # type: ignore[arg-type]
    sizes_list = sorted({int(v) for v in df_scale["n_rows"].to_list()})
    size_labels = ", ".join(
        f"{s // 1000}k" if s >= 1000 and s % 1000 == 0 else str(s) for s in sizes_list
    )

    per_size_fp: list[str] = []
    for sz in sizes_list:
        sub = fp_rows.filter(pl.col("n_rows") == sz)
        if sub.height > 0:
            val = float(sub[wall_col][0])
            lbl = f"{sz // 1000}k" if sz >= 1000 and sz % 1000 == 0 else str(sz)
            per_size_fp.append(f"`{val:.2f} s` (`{lbl}`)")

    repeats = scale_summary.get("repeats", df_scale["repeats"][0] if "repeats" in df_scale.columns else "?")
    warmup_ex = scale_summary.get("warmup_excluded", True)
    includes_1m = bool(scale_summary.get("includes_1m", 1_000_000 in sizes_list))
    headline = (
        f"Measured at {size_labels} rows on one laptop ({', '.join(per_size_fp) if per_size_fp else f'{x_s:.2f}–{y_s:.2f} s'} full-pipeline medians; "
        f"`{repeats}` repeats, warm-up excluded=`{warmup_ex}`): "
        f"wall time stayed within {x_s:.2f}–{y_s:.2f} s and process resident memory rose from {a_mb:.1f} to {b_mb:.1f} MB "
        f"(measured in one process, includes earlier runs). Several stages are capped, so this does not show how the system scales beyond 100k."
    )
    notes: list[str] = []
    if not includes_1m:
        notes.append("- Optional `1,000,000`-row run (`--include-1m`) was not run.")
    mi = scale_summary.get("machine_info")
    if isinstance(mi, dict) and mi:
        notes.append(
            f"- **Machine:** {mi.get('cpu', 'unknown')} | RAM `{mi.get('ram_total_gb', '?')} GB` | "
            f"pre-run CPU `{mi.get('pre_run_cpu_percent', '?')}%` "
            f"(`{'idle' if mi.get('run_appeared_idle') else 'busy'}`) | "
            f"repeats=`{repeats}`, warm-up excluded=`{warmup_ex}`"
        )
    return headline, notes


def _build_limitations_list(
    *,
    df_g1: pl.DataFrame | None,
    n_scenarios: int,
    paired_tbl: list[dict[str, Any]],
    clean_spec: dict[str, Any] | None,
    gen_stats: Any,
    eff_settings: dict[str, Any],
    cal_data: dict[str, Any],
) -> list[str]:
    bullets: list[str] = []
    pair_map = {str(p["comparison"]): p for p in paired_tbl}
    sr = pair_map.get("smart_vs_random")
    sp = pair_map.get("smart_vs_fixed_playbook")
    if sr and sp:
        bullets.append(
            f"1. **Learned chooser vs fixed playbook:** On the `{n_scenarios}`-scenario G1 benchmark, "
            f"`smart` vs `random` was `{float(sr['diff_final_gain']):+.4f}` (`{_format_ci_pair(sr['diff_final_gain_ci']).strip('`')}` — **{sr['verdict']}**), "
            f"while `smart` vs `fixed_playbook` was `{float(sp['diff_final_gain']):+.4f}` (`{_format_ci_pair(sp['diff_final_gain_ci']).strip('`')}` — **{sp['verdict']}**)."
        )
    elif paired_tbl:
        first = paired_tbl[0]
        bullets.append(
            f"1. **Paired policy comparison:** `{first['comparison']}` difference was "
            f"`{float(first['diff_final_gain']):+.4f}` ({_format_ci_pair(first['diff_final_gain_ci'])} — **{first['verdict']}**)."
        )
    else:
        bullets.append("1. **Learned chooser vs fixed playbook:** Paired comparison unavailable for this policy subset.")

    if clean_spec is not None and clean_spec["total"]["n"] > 0:
        ms = clean_spec["misspecified"]
        ws = clean_spec["well_specified"]
        bullets.append(
            f"2. **Clean false alarms & model misspecification:** On `clean, misspecified` runs (`n={ms['n']}`), "
            f"clean false alarms occurred in `{ms['false_alarms']}/{ms['n']}` (`{ms['false_alarm_rate']:.1%}`, Wilson {_format_ci_pair(ms['false_alarm_wilson_ci'], is_pct=True)}), "
            f"vs `{ws['false_alarms']}/{ws['n']}` (`{ws['false_alarm_rate']:.1%}`, Wilson {_format_ci_pair(ws['false_alarm_wilson_ci'], is_pct=True)}) on `clean, well-specified` runs (`n={ws['n']}`)."
        )

    if isinstance(gen_stats, list) and gen_stats:
        sub_stats = [g for g in gen_stats if g.get("failure_family") == "subgroup"]
        if sub_stats:
            n_sub_mat = sum(int(g.get("materialized", 0)) for g in sub_stats)
            parts = ", ".join(
                f"`{g['model_family']}` (`{int(g['materialized'])}/{int(g['generated'])} = {float(g['materialization_rate']):.1%}`)"
                for g in sorted(sub_stats, key=lambda x: float(x.get("materialization_rate", 0.0)))
            )
            bullets.append(
                f"3. **Subgroup scenarios rarely materialize for boosted models:** Only `{n_sub_mat}` subgroup scenarios materialized across models: {parts}."
            )
        shortfalls = [
            g
            for g in gen_stats
            if g.get("failure_family") != "clean" and int(g.get("materialized", 0)) < int(g.get("quota", 0))
        ]
        if shortfalls:
            quota_val = shortfalls[0].get("quota", "?")
            by_fam: dict[str, list[str]] = {}
            for s in shortfalls:
                fam = str(s["failure_family"])
                by_fam.setdefault(fam, []).append(f"`{s['model_family']}` `{s['materialized']}/{s['quota']}`")
            sf_desc = "; ".join(f"`{f}` ({', '.join(items)})" for f, items in sorted(by_fam.items()))
            bullets.append(f"4. **Quota shortfalls (`{quota_val}` per `family x model`):** {sf_desc}.")
    elif df_g1 is not None and df_g1.height > 0:
        unique_sub = df_g1.filter(pl.col("failure_family") == "subgroup").unique(subset=["scenario_id"])
        bullets.append(
            f"3. **Subgroup materialization count:** `{unique_sub.height}` subgroup scenario(s) in this Parquet (`generation_stats` absent)."
        )

    bullets.append(
        "5. **Out-of-support feature shift:** `mean_scale` shifts outside training support cannot be repaired by importance reweighting or thresholds without labeled recent data."
    )
    harm_tol = float(eff_settings.get("verifier_max_harm_tolerance", 0.02))
    bullets.append(
        f"6. **S1-type model misspecification:** Linear `logreg` cannot fit opposite slopes across two subgroups simultaneously within `{harm_tol:.1%}` majority-group harm, and ModelMedic has no model-family-switch repair yet."
    )

    d2_pwr = cal_data.get("d2_verifier_calibration", {}).get("power_vs_holdout_size", [])
    if isinstance(d2_pwr, list) and len(d2_pwr) >= 2:
        p10 = next((p for p in d2_pwr if p.get("holdout_pct") == "10%"), d2_pwr[0])
        p20 = next((p for p in d2_pwr if p.get("holdout_pct") == "20%"), d2_pwr[1])
        bullets.append(
            f"7. **Small holdout size power (separate D2 study):** At `{p10['holdout_pct']}` holdout, Verifier TAR was `{float(p10['tar_subgroup_rate']):.1%}–{float(p10['tar_noise_rate']):.1%}` (improving to `{float(p20['tar_subgroup_rate']):.1%}–{float(p20['tar_noise_rate']):.1%}` at `{p20['holdout_pct']}` holdout)."
        )
    bullets.append(f"8. **Setting-sensitive borderline variability:** {BORDERLINE_VARIABILITY_CAVEAT}")
    bullets.append(
        "9. **Row-based splits:** Splits are by row, so duplicate or entity-linked records can cross split boundaries; group-aware splitting is planned for Milestone 3."
    )
    bullets.append(
        "10. **Wall-clock selection in M2 benchmark (`D-M3-05`):** The saved M2 benchmark selected the winning candidate using wall-clock-penalized reward; selection is now deterministic (`time_cost_sec=0.0`, tie-break by `action_id`), while online chooser learning rewards (`compute_reward`) still include runtime cost. A fresh run under the new rule will be the M3 baseline."
    )
    return bullets


def _sync_readme_results_block(readme_path: Path, results_block: str) -> bool:
    if not readme_path.exists():
        raise FileNotFoundError(f"README not found: {readme_path}")
    text = readme_path.read_text(encoding="utf-8")
    if README_RESULTS_BEGIN not in text or README_RESULTS_END not in text:
        raise ValueError(
            f"{readme_path} must contain `{README_RESULTS_BEGIN}` and `{README_RESULTS_END}` markers."
        )
    start_idx = text.index(README_RESULTS_BEGIN) + len(README_RESULTS_BEGIN)
    end_idx = text.index(README_RESULTS_END)
    if end_idx < start_idx:
        raise ValueError(f"Invalid marker order in {readme_path}.")
    updated = (
        text[:start_idx]
        + "\n"
        + results_block.rstrip()
        + "\n"
        + text[end_idx:]
    )
    readme_path.write_text(updated, encoding="utf-8")
    return True


def export_benchmark_report(
    *,
    benchmark_parquet_path: Path | None = None,
    benchmark_df: pl.DataFrame | None = None,
    scaling_parquet_path: Path | None = DEFAULT_SCALING_PARQUET,
    scaling_json_path: Path | None = DEFAULT_SCALING_JSON,
    scaling_df: pl.DataFrame | None = None,
    calibration_json_path: Path | None = DEFAULT_CALIBRATION_JSON,
    offline_eval_summary: dict[str, Any] | None = None,
    markdown_path: Path = Path("docs/reports/M2_benchmark_report.md"),
    data_export_dir: Path = Path("data/reports"),
    outcomes_csv_dir: Path | None = None,
    charts_dir: Path = Path("docs/reports"),
    readme_path: Path | None = None,
    expected_scenario_count: int | None = None,
    bootstrap_resamples: int = 500,
    seed: int = 42,
) -> BenchmarkReportResult:
    """Export Milestone 2 benchmark report (Markdown, CSV/Parquet, README sync, and optional PNG charts)."""
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    data_export_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    df_g1: pl.DataFrame | None = benchmark_df
    bench_summary: dict[str, Any] = {}
    if df_g1 is None and benchmark_parquet_path is not None:
        if not benchmark_parquet_path.exists():
            raise FileNotFoundError(f"Benchmark Parquet not found: {benchmark_parquet_path}")
        df_g1 = pl.read_parquet(benchmark_parquet_path)
        b_json = benchmark_parquet_path.with_suffix(".summary.json")
        if b_json.exists():
            parsed = json.loads(b_json.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                bench_summary = parsed

    if df_g1 is not None and df_g1.height > 0:
        required_g2b = ("test_targeted_gain", "model_well_specified")
        missing = [c for c in required_g2b if c not in df_g1.columns]
        if missing:
            raise ValueError(
                f"Benchmark data is missing required G2b column(s): {missing}. "
                "Re-run the benchmark with current code before building the report."
            )
        null_cols = [c for c in required_g2b if df_g1[c].null_count() > 0]
        if null_cols:
            raise ValueError(
                f"Benchmark data has null values in required G2b column(s): {null_cols}."
            )

    n_scenarios = df_g1.select("scenario_id").n_unique() if df_g1 is not None and df_g1.height > 0 else 0
    if expected_scenario_count is not None and n_scenarios != expected_scenario_count:
        raise ValueError(
            f"Expected {expected_scenario_count} benchmark scenarios, got {n_scenarios} "
            f"({benchmark_parquet_path or 'in-memory DataFrame'})."
        )

    cal_data = _load_calibration_studies(calibration_json_path)
    df_scale, scale_summary, scaling_included = _load_scaling_inputs(
        scaling_df=scaling_df,
        scaling_parquet_path=scaling_parquet_path,
        scaling_json_path=scaling_json_path,
    )

    eff_settings: dict[str, Any] = (
        dict(bench_summary["effective_settings"])
        if isinstance(bench_summary.get("effective_settings"), dict)
        else {}
    )
    provenance = _compute_provenance(
        benchmark_parquet_path=benchmark_parquet_path,
        df_g1=df_g1,
        eff_settings=eff_settings,
        default_seed=seed,
    )

    overall_tbl: list[dict[str, Any]] = []
    fam_tbl: list[dict[str, Any]] = []
    mod_tbl: list[dict[str, Any]] = []
    paired_tbl: list[dict[str, Any]] = []
    outcomes_csv_path: Path | None = None

    if df_g1 is not None and df_g1.height > 0:
        overall_tbl, fam_tbl, mod_tbl, paired_tbl = summarize_benchmark_results(
            df_g1, n_resamples=bootstrap_resamples, seed=seed
        )
        _flatten_csv_rows(overall_tbl).write_csv(data_export_dir / "g1_overall.csv")
        _flatten_csv_rows(fam_tbl).write_csv(data_export_dir / "g1_by_family.csv")
        _flatten_csv_rows(mod_tbl).write_csv(data_export_dir / "g1_by_model.csv")
        if paired_tbl:
            _flatten_csv_rows(paired_tbl).write_csv(data_export_dir / "g1_paired_diffs.csv")
        df_g1.write_parquet(data_export_dir / "g1_runs.parquet")

        csv_target_dir = outcomes_csv_dir if outcomes_csv_dir is not None else data_export_dir
        csv_target_dir.mkdir(parents=True, exist_ok=True)
        outcomes_csv_path = csv_target_dir / f"g1_outcomes_{provenance['seed']}.csv"
        df_g1.select([
            pl.col("scenario_id"),
            pl.col("policy"),
            pl.col("final_status").alias("status"),
            pl.col("accepted"),
        ]).sort(["scenario_id", "policy"]).write_csv(outcomes_csv_path, line_terminator="\n")

    # Resample provenance unified across all sections
    g1_ver_resamples = eff_settings.get("verifier_bootstrap_resamples")
    d2_prov = cal_data.get("d2_verifier_calibration", {}).get("provenance", {})
    d2_ver_resamples = d2_prov.get("verifier_bootstrap_resamples")

    # Charts
    charts: list[Path] = []
    plt = _try_import_matplotlib()
    if plt is not None:
        d1_dets = cal_data.get("d1_detector_studies", {}).get("detectors", [])
        if d1_dets:
            fig, ax = plt.subplots(figsize=(6.0, 3.4), dpi=120)
            det_names = [str(d["detector"]) for d in d1_dets]
            det_power = [float(d["targeted_power"]) for d in d1_dets]
            det_fp = [float(d["clean_fp_rate"]) for d in d1_dets]
            x = list(range(len(det_names)))
            ax.bar([i - 0.18 for i in x], det_power, width=0.35, label="Targeted Power (D1)")
            ax.bar([i + 0.18 for i in x], det_fp, width=0.35, label="Clean FP (D1)")
            ax.set_xticks(x)
            ax.set_xticklabels(det_names)
            ax.set_ylim(0, 1.1)
            ax.set_ylabel("Rate")
            ax.set_title("D1 Detector Power vs Clean False-Positive Rate (Calibration Study)")
            ax.legend()
            fig.tight_layout()
            p_det = charts_dir / "detector_power_fp.png"
            fig.savefig(p_det)
            plt.close(fig)
            charts.append(p_det)

        d2_pwr = cal_data.get("d2_verifier_calibration", {}).get("power_vs_holdout_size", [])
        if d2_pwr:
            fig, ax = plt.subplots(figsize=(6.0, 3.4), dpi=120)
            sizes_pct = [str(p["holdout_pct"]) for p in d2_pwr]
            tar_noise = [float(p["tar_noise_rate"]) for p in d2_pwr]
            tar_sub = [float(p["tar_subgroup_rate"]) for p in d2_pwr]
            far_pts = [float(p["far_rate"]) for p in d2_pwr]
            ax.plot(sizes_pct, tar_noise, marker="o", label="TAR Noise (30%)")
            ax.plot(sizes_pct, tar_sub, marker="s", label="TAR Subgroup")
            ax.plot(sizes_pct, far_pts, marker="^", linestyle="--", label="False Accept Rate")
            ax.set_ylim(-0.02, 0.42)
            ax.set_ylabel("Rate")
            ax.set_title("D2 Verifier Calibration vs Holdout Size (Calibration Study)")
            ax.legend()
            fig.tight_layout()
            p_ver = charts_dir / "verifier_calibration.png"
            fig.savefig(p_ver)
            plt.close(fig)
            charts.append(p_ver)

        if overall_tbl:
            fig, ax = plt.subplots(figsize=(6.6, 3.6), dpi=120)
            pols = [r["policy"] for r in overall_tbl if r["policy"] != "do_nothing"]
            gains = [float(r["mean_final_gain"]) for r in overall_tbl if r["policy"] != "do_nothing"]
            acc_rates = [float(r["accept_rate"]) for r in overall_tbl if r["policy"] != "do_nothing"]
            x_p = list(range(len(pols)))
            ax.bar(x_p, acc_rates, alpha=0.75, label="Accept Rate")
            ax.set_xticks(x_p)
            ax.set_xticklabels(pols, rotation=15, ha="right")
            ax.set_ylabel("Accept Rate")
            ax2 = ax.twinx()
            ax2.plot(x_p, gains, color="black", marker="o", label="Mean Final Gain")
            ax2.set_ylabel("Mean Final Gain")
            ax.set_title(f"G1 End-to-End Outcomes (n={n_scenarios} scenarios)")
            fig.tight_layout()
            p_g1 = charts_dir / "g1_e2e_outcomes.png"
            fig.savefig(p_g1)
            plt.close(fig)
            charts.append(p_g1)

        if scaling_included and df_scale is not None:
            fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=120)
            y_col = "wall_median_sec" if "wall_median_sec" in df_scale.columns else "wall_sec"
            for st in ("split", "subgroup_detector", "noise_detector", "shift_detector", "full_pipeline"):
                sub = df_scale.filter(pl.col("stage") == st).sort("n_rows")
                if sub.height > 0:
                    ax.plot(sub["n_rows"].to_list(), sub[y_col].to_list(), marker="o", label=st)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Rows")
            ax.set_ylabel("Median Wall Time (s)")
            ax.set_title("ModelMedic Pipeline Scaling")
            ax.legend(fontsize=8)
            fig.tight_layout()
            p_sc = charts_dir / "scaling_curves.png"
            fig.savefig(p_sc)
            plt.close(fig)
            charts.append(p_sc)

    # Assemble dynamic narrative & tables
    models = sorted({str(m) for m in df_g1["model_family"].to_list()}) if df_g1 is not None and df_g1.height > 0 else []
    datasets = sorted({str(d) for d in df_g1["dataset_name"].to_list()}) if df_g1 is not None and df_g1.height > 0 else []
    split_ratios = eff_settings.get("split_ratios")
    split_str = (
        "/".join(str(round(float(x) * 100)) for x in split_ratios)
        if isinstance(split_ratios, list) and split_ratios
        else "n/a"
    )
    target_rows_val = bench_summary.get("n_rows")

    overview_line = (
        f"- **Scenarios evaluated:** `{n_scenarios}` end-to-end scenarios across `{len(models)}` model families "
        f"({', '.join(f'`{m}`' for m in models)}), `{len(datasets)}` datasets "
        f"({', '.join(f'`{d}`' for d in datasets)}"
        + (f"; synthetic target `{int(target_rows_val):,}` rows" if isinstance(target_rows_val, (int, float)) else "")
        + f"), and `{split_str}` split."
    )
    interval_line = (
        f"- **Resampling & Evaluation:** `{bootstrap_resamples}`-resample paired/percentile bootstrap `95%` confidence intervals "
        f"for scenario summaries; G1 Verifier accept gates used `verifier_bootstrap_resamples={g1_ver_resamples if g1_ver_resamples is not None else 'unknown'}` "
        f"(vs `verifier_bootstrap_resamples={d2_ver_resamples if d2_ver_resamples is not None else 'n/a'}` in the separate D2 calibration study). "
        "`TEST` split is evaluated strictly for reporting."
    )

    sections: list[str] = [
        "# ModelMedic — Milestone 2 Benchmark Report",
        "",
        "## Provenance",
        f"- **Parquet file:** `{provenance['parquet_filename']}`",
        f"- **SHA-256:** `{provenance['sha256']}`",
        f"- **Last modified (UTC):** `{provenance['mtime_utc']}`",
        f"- **Seed:** `{provenance['seed']}`",
        f"- **Git commit:** `{provenance['git_commit']}`",
        f"- **Scenario count:** `{provenance['scenario_count']}`",
        f"- **Policies:** {', '.join(f'`{p}`' for p in provenance['policies']) if provenance['policies'] else '_none_'}",
        "",
        "## Overview & Methodology",
        overview_line,
        interval_line,
        "",
        "## (a) Detector Power & False-Positive Rates",
    ]

    d1_study = cal_data.get("d1_detector_studies")
    if isinstance(d1_study, dict) and d1_study.get("detectors"):
        d1_prov = d1_study.get("provenance", {})
        sections.extend([
            f"- _Separate calibration study (not part of the `{n_scenarios}`-scenario G1 benchmark): "
            f"`date={d1_prov.get('date', 'unknown')}`, `verifier_bootstrap_resamples={d1_prov.get('verifier_bootstrap_resamples', '?')}`, "
            f"source=`{d1_study.get('source', 'unknown')}`, "
            f"tests: {', '.join(f'`{s}`' for s in d1_prov.get('source_tests', []))}._",
            _md_table(
                ["Detector", "Targeted Power", "Clean FP Rate (Calibration Study)", "Notes"],
                [
                    [
                        f"`{d['detector']}`",
                        str(d["targeted_power_label"]),
                        str(d["clean_fp_label"]),
                        str(d["notes"]),
                    ]
                    for d in d1_study["detectors"]
                ],
            ),
        ])
    else:
        sections.append("_Separate D1 detector calibration study file not loaded._\n")

    sections.extend(["", "## (b) Verifier Calibration"])
    d2_study = cal_data.get("d2_verifier_calibration")
    d2_col_header = "Recorded (transcribed, not re-verified)"
    d2_status_detail = "Recorded (transcribed, not re-verified)"
    if isinstance(d2_study, dict) and d2_study.get("false_accept"):
        d2_prov_blk = d2_study.get("provenance", {})
        d2_col_header, d2_status_detail = _derive_d2_calibration_status(d2_study)
        fa = d2_study["false_accept"]
        wc = d2_study["winners_curse"]
        cal_rows = [
            [
                f"False Accept Rate (`{fa['total']}` negatives)",
                f"{fa['count']}/{fa['total']} (`{float(fa['rate']):.1%}`)",
                _format_ci_pair(fa["wilson_ci"], is_pct=True),
            ],
            [
                f"Winner's Curse (`{wc['total']}` best-of-10)",
                f"{wc['count']}/{wc['total']} (`{float(wc['rate']):.1%}`)",
                _format_ci_pair(wc["wilson_ci"], is_pct=True),
            ],
        ]
        for p_row in d2_study.get("power_vs_holdout_size", []):
            cal_rows.append([
                f"Power at `{p_row['holdout_pct']}` holdout (`{p_row['split']}`)",
                f"Noise `{float(p_row['tar_noise_rate']):.1%}` (`{p_row['tar_noise_count']}/{p_row['tar_noise_total']}`), "
                f"Subgroup `{float(p_row['tar_subgroup_rate']):.1%}` (`{p_row['tar_subgroup_count']}/{p_row['tar_subgroup_total']}`)",
                f"Noise {_format_ci_pair(p_row['tar_noise_wilson_ci'], is_pct=True)}, "
                f"Subgroup {_format_ci_pair(p_row['tar_subgroup_wilson_ci'], is_pct=True)}",
            ])
        sections.extend([
            f"- _Separate calibration study (not part of the `{n_scenarios}`-scenario G1 benchmark): "
            f"{d2_status_detail}; "
            f"`date={d2_prov_blk.get('date', 'unknown')}`, `verifier_bootstrap_resamples={d2_prov_blk.get('verifier_bootstrap_resamples', '?')}` "
            f"(vs `{g1_ver_resamples if g1_ver_resamples is not None else 'n/a'}` in G1), "
            f"source=`{d2_study.get('source', 'unknown')}`, "
            f"tests: {', '.join(f'`{s}`' for s in d2_prov_blk.get('source_tests', []))}._",
            _md_table(["Check", d2_col_header, "95% Wilson CI"], cal_rows),
        ])
    else:
        sections.append("_Separate D2 Verifier calibration study file not loaded._\n")

    sections.extend(["", "## (c) Group G1 End-to-End Pipeline Results"])

    main_headers = [
        "Policy",
        "N",
        "Accepted",
        "Accept Rate [95% CI]",
        "Mean Final Gain [95% CI]",
        "Targeted TEST+ Share [Wilson 95% CI]",
        "Accepted Targeted TEST Gain [95% CI]",
        "Accepted Overall TEST Gain [95% CI]",
        "Clean Needless",
        "Mean Attempts",
        "Mean Time (s)",
    ]
    main_rows = _format_overall_table_rows(overall_tbl) if overall_tbl else []
    clean_spec: dict[str, Any] | None = None
    stratum_headers: list[str] = []
    stratum_rows: list[list[str]] = []
    fam_breakdown = ""
    n_inj = 0
    n_clean = 0
    why_heading = "Why Outcomes"
    why_table_md = ""
    small_stratum_md = ""
    missing_notes: list[str] = []

    if overall_tbl:
        assert df_g1 is not None
        sections.append(_md_table(main_headers, main_rows))

        n_all, n_inj, n_clean, fam_counts, stratum_rows = _compute_stratum_counts_and_rows(df_g1, overall_tbl)
        fam_breakdown = ", ".join(
            f"`{k}` `{v}`" for k, v in fam_counts.items() if k != "clean"
        ) or "none"
        stratum_headers = [
            "Policy",
            f"All {n_all}",
            f"Injected {n_inj}",
            f"Clean {n_clean}",
            "Clean false alarms",
            "Clean false accepts",
        ]
        sections.extend([
            "### Accept Rates by Scenario Stratum",
            f"Injected failures contain `{n_inj}` scenarios: {fam_breakdown}.",
            _md_table(stratum_headers, stratum_rows),
            "",
        ])

        clean_spec = summarize_clean_false_alarms_by_spec(df_g1)
        if clean_spec["total"]["n"] > 0:
            ws = clean_spec["well_specified"]
            ms = clean_spec["misspecified"]
            tot_c = clean_spec["total"]
            spec_rows = [
                [
                    "`clean, well-specified`",
                    str(ws["n"]),
                    f"`{ws['false_alarms']}/{ws['n']}` ({format_rate_percent(ws['false_alarms'], ws['n'])}) {_format_ci_pair(ws['false_alarm_wilson_ci'], is_pct=True)}",
                    f"`{ws['false_accepts']}/{ws['n']}` ({format_rate_percent(ws['false_accepts'], ws['n'])}) {_format_ci_pair(ws['false_accept_wilson_ci'], is_pct=True)}",
                ],
                [
                    "`clean, misspecified`",
                    str(ms["n"]),
                    f"`{ms['false_alarms']}/{ms['n']}` ({format_rate_percent(ms['false_alarms'], ms['n'])}) {_format_ci_pair(ms['false_alarm_wilson_ci'], is_pct=True)}",
                    f"`{ms['false_accepts']}/{ms['n']}` ({format_rate_percent(ms['false_accepts'], ms['n'])}) {_format_ci_pair(ms['false_accept_wilson_ci'], is_pct=True)}",
                ],
                [
                    "**Total clean**",
                    str(tot_c["n"]),
                    f"`{tot_c['false_alarms']}/{tot_c['n']}` ({format_rate_percent(tot_c['false_alarms'], tot_c['n'])}) {_format_ci_pair(tot_c['false_alarm_wilson_ci'], is_pct=True)}",
                    f"`{tot_c['false_accepts']}/{tot_c['n']}` ({format_rate_percent(tot_c['false_accepts'], tot_c['n'])}) {_format_ci_pair(tot_c['false_accept_wilson_ci'], is_pct=True)}",
                ],
            ]
            sections.extend([
                f"### Clean False-Alarm Rate by Model Specification (`n={tot_c['n']}` clean scenarios, policy `{clean_spec['policy']}`)",
                _md_table(
                    ["Stratum", "N", "Clean False Alarms [Wilson 95% CI]", "Clean False Accepts [Wilson 95% CI]"],
                    spec_rows,
                ),
            ])

        if "dataset_name" in df_g1.columns:
            ds_strata = [
                ("Small-data (`synth_credit_tabular`)", df_g1.filter(pl.col("dataset_name") == "synth_credit_tabular")),
                ("Extra `>=10k` stratum (`synth_credit_tabular_10k`)", df_g1.filter(pl.col("dataset_name") == "synth_credit_tabular_10k")),
                ("Powered datasets", df_g1.filter(~pl.col("dataset_name").is_in(["synth_credit_tabular", "synth_credit_tabular_10k"]))),
            ]
            ds_rows: list[list[str]] = []
            for s_label, s_df in ds_strata:
                if s_df.height == 0:
                    continue
                for r in overall_tbl:
                    pol_name = str(r["policy"])
                    if pol_name == "do_nothing":
                        continue
                    p_df = s_df.filter(pl.col("policy") == pol_name)
                    if p_df.height == 0:
                        continue
                    n_p = p_df.height
                    n_acc = p_df.filter(pl.col("accepted")).height
                    mean_g = float(p_df["final_gain"].mean())  # type: ignore[arg-type]
                    ds_rows.append([
                        s_label,
                        f"`{pol_name}`",
                        str(n_p),
                        f"{n_acc} ({format_rate_percent(n_acc, n_p)})",
                        f"{mean_g:+.4f}",
                    ])
            if ds_rows:
                small_stratum_md = _md_table(
                    ["Dataset Stratum", "Policy", "N", "Accepted (Rate)", "Mean Final Gain"],
                    ds_rows,
                )
                sections.extend(["### Small-Data Stratum vs Powered Datasets", small_stratum_md])
            present_pols = set(df_g1["policy"].to_list())
            present_ds = set(df_g1["dataset_name"].to_list())
            if "fixed_playbook_v2" not in present_pols:
                missing_notes.append("- `fixed_playbook_v2`: **not yet run** (not present in this Parquet).")
            if "synth_credit_tabular_10k" not in present_ds:
                missing_notes.append(
                    "- `synth_credit_tabular_10k` (`>=10,000`-row extra stratum): **not yet run** "
                    "(opt-in via `scripts/run_benchmark.py --include-10k`)."
                )
            sections.extend(missing_notes)

        why_summary = summarize_outcome_causes(df_g1)
        why_heading, why_table_md = _format_why_table(why_summary)
        sections.extend([
            "",
            f"## {why_heading}",
            f"- Decomposition from `modelmedic.benchmark.outcome_classification` / `scripts/why_25_of_99.py` on `{provenance['parquet_filename']}` (`N={why_summary['n_scenarios']}` scenarios; classes: **(a)** bug, **(b)** repair/routing weakness, **(c)** benchmark-design issue, **(d)** Verifier calibrated as designed):",
            why_table_md,
        ])
    else:
        sections.append("_No G1 end-to-end Parquet found._\n")

    paired_rows_md: list[list[str]] = []
    if paired_tbl:
        paired_rows_md = [
            [
                f"`{p['comparison']}`",
                str(p["n_paired"]),
                f"{float(p['diff_final_gain']):+.4f} {_format_ci_pair(p['diff_final_gain_ci'])}",
                f"{float(p['diff_accept_rate']):+.4f} {_format_ci_pair(p['diff_accept_rate_ci'])}",
                f"{float(p['diff_test_gain']):+.4f} {_format_ci_pair(p['diff_test_gain_ci'])}",
                f"**{p['verdict']}**",
            ]
            for p in paired_tbl
        ]
        sections.extend([
            "### Paired Differences",
            _md_table(
                ["Comparison", "N", "Diff Final Gain [95% CI]", "Diff Accept Rate [95% CI]", "Diff TEST Gain [95% CI]", "Verdict"],
                paired_rows_md,
            ),
        ])

    sections.append(f"- **Variability caveat:** {BORDERLINE_VARIABILITY_CAVEAT}")

    sections.extend(["", "## (d) Offline Chooser LODO & LOFO Generalization"])
    if offline_eval_summary:
        sections.append(f"```json\n{json.dumps(offline_eval_summary, indent=2)}\n```\n")
    elif cal_data.get("ec_offline_chooser"):
        sections.extend(_format_offline_chooser_bullets(cal_data["ec_offline_chooser"]))
    else:
        sections.append("_Offline chooser evaluation summary not loaded._\n")

    sections.extend(["", "## (e) Scaling Curves"])
    scale_headline = ""
    scale_notes: list[str] = []
    if scaling_included and df_scale is not None:
        df_scale.write_csv(data_export_dir / "scaling_results.csv")
        scale_headline, scale_notes = _format_scaling_summary(df_scale, scale_summary)
        sections.append(scale_headline)
        sections.extend(scale_notes)

        caps = scale_summary.get("stage_caps")
        if not isinstance(caps, list) or not caps:
            caps = stage_row_caps(
                AppSettings(
                    _env_file=None,  # type: ignore[call-arg]
                    data_dir=Path("data"),
                    memory_limit_mb=512,
                    mlflow_uri="sqlite:///mlflow.db",
                    DATABASE_URL="mysql+pymysql://local:local@localhost:3306/modelmedic",
                )
            )

        has_minmax = "wall_min_sec" in df_scale.columns and "wall_max_sec" in df_scale.columns
        sections.append(
            _md_table(
                ["Rows", "Stage", "File (MB)", "Input Scope / Cap", "Median Wall (s)", "Min–Max Wall (s)", "Peak RSS (MB)"],
                [
                    [
                        str(r["n_rows"]),
                        f"`{r['stage']}`",
                        f"{float(r['parquet_size_mb']):.2f}",
                        _format_scaling_stage_scope(
                            str(r["stage"]),
                            int(r["n_rows"]),
                            r["sampling_rate"],
                            caps,
                        ),
                        f"{float(r.get('wall_median_sec', r['wall_sec'])):.3f}",
                        (
                            f"[{float(r['wall_min_sec']):.3f}, {float(r['wall_max_sec']):.3f}]"
                            if has_minmax
                            else f"{float(r['wall_sec']):.3f}"
                        ),
                        f"{float(r['peak_rss_mb']):.1f}",
                    ]
                    for r in df_scale.sort(["n_rows", "stage"]).to_dicts()
                ],
            )
        )

        sections.extend([
            "### Row & Sample Caps per Stage (Explaining Flat Runtimes)",
            _md_table(
                ["Stage", "Configured Caps"],
                [[f"`{c['stage']}`", str(c["caps"])] for c in caps],
            ),
        ])
    else:
        sections.append(
            "_Scaling curves skipped: no scaling results Parquet or JSON found yet (`data/benchmarks/scaling_results.parquet`). Run `scripts/run_scaling.py` to populate._\n"
        )

    limitations = _build_limitations_list(
        df_g1=df_g1,
        n_scenarios=n_scenarios,
        paired_tbl=paired_tbl,
        clean_spec=clean_spec,
        gen_stats=bench_summary.get("generation_stats"),
        eff_settings=eff_settings,
        cal_data=cal_data,
    )
    sections.extend([
        "",
        "## Where It Did Not Work (Honest Limitations)",
        *limitations,
        "",
        "## Charts",
        f"- Generated `{len(charts)}` chart(s): " + (", ".join(f"`{c.name}`" for c in charts) if charts else "_skipped (`matplotlib` optional dependency not installed)_."),
    ])

    sections.extend(["", "## Appendix: Effective Benchmark Settings"])
    if eff_settings:
        sections.append(
            f"- Benchmark configuration: `repair_isolation=\"{eff_settings.get('repair_isolation', 'unknown')}\"`, "
            f"`verifier_bootstrap_resamples={eff_settings.get('verifier_bootstrap_resamples', '?')}` "
            f"(vs calibration default `{d2_ver_resamples if d2_ver_resamples is not None else '?'}`), "
            f"`chooser_max_attempts={eff_settings.get('chooser_max_attempts', '?')}`, "
            f"`detector_min_group_size={eff_settings.get('detector_min_group_size', '?')}`, "
            f"`benchmark_seed={eff_settings.get('benchmark_seed', provenance['seed'])}`."
        )
        sections.append(f"```json\n{json.dumps(eff_settings, indent=2)}\n```")
    else:
        sections.append("_(No `.summary.json` `effective_settings` block was found next to the Parquet file.)_")

    md_text = redact_sensitive_text("\n".join(sections) + "\n")
    markdown_path.write_text(md_text, encoding="utf-8")

    readme_updated = False
    if readme_path is not None:
        readme_lines: list[str] = [
            f"Headline measurements from the `{n_scenarios}`-scenario G1 benchmark (`{provenance['parquet_filename']}`, seed `{provenance['seed']}`, `{split_str}` split, `{bootstrap_resamples}`-resample CI; G1 Verifier `verifier_bootstrap_resamples={g1_ver_resamples if g1_ver_resamples is not None else 'n/a'}` vs separate D2 calibration study `{d2_ver_resamples if d2_ver_resamples is not None else 'n/a'}`; full report in [docs/reports/M2_benchmark_report.md](docs/reports/M2_benchmark_report.md)):",
            "",
        ]
        if main_rows:
            readme_lines.append(_md_table(main_headers[:7], [r[:7] for r in main_rows]))
        if stratum_rows:
            readme_lines.extend([
                f"- **Accept rates by stratum:** Injected failures contain `{n_inj}` scenarios ({fam_breakdown}).",
                _md_table(stratum_headers, stratum_rows),
            ])
        readme_lines.append(f"- **Variability caveat:** {BORDERLINE_VARIABILITY_CAVEAT}")
        if isinstance(d1_study, dict) and clean_spec is not None and clean_spec["total"]["n"] > 0:
            ws = clean_spec["well_specified"]
            ms = clean_spec["misspecified"]
            readme_lines.append(
                f"- **Clean false alarms (G1 vs separate D1 study):** On G1 clean scenarios (`n={clean_spec['total']['n']}`), "
                f"`clean, well-specified` false alarms were `{ws['false_alarms']}/{ws['n']}` (`{ws['false_alarm_rate']:.1%}`, Wilson {_format_ci_pair(ws['false_alarm_wilson_ci'], is_pct=True)}) "
                f"and `clean, misspecified` were `{ms['false_alarms']}/{ms['n']}` (`{ms['false_alarm_rate']:.1%}`, Wilson {_format_ci_pair(ms['false_alarm_wilson_ci'], is_pct=True)}). "
                f"In the separate D1 calibration studies (`verifier_bootstrap_resamples={d1_study['provenance'].get('verifier_bootstrap_resamples', '?')}`), "
                + ", ".join(f"`{d['detector']}` clean FP was `{d['clean_fp_label']}`" for d in d1_study.get("detectors", []))
                + "."
            )
        if isinstance(d2_study, dict) and d2_study.get("false_accept"):
            fa = d2_study["false_accept"]
            wc = d2_study["winners_curse"]
            pwr_bits = ", ".join(
                f"`{p['holdout_pct']}` -> noise `{float(p['tar_noise_rate']):.1%}` / subgroup `{float(p['tar_subgroup_rate']):.1%}`"
                for p in d2_study.get("power_vs_holdout_size", [])
            )
            readme_lines.append(
                f"- **Verifier calibration (separate D2 study, not part of the `{n_scenarios}`-scenario benchmark; {d2_status_detail}; `verifier_bootstrap_resamples={d2_ver_resamples}`; `{d2_study.get('source', 'unknown')}`):** "
                f"False Accept Rate `{fa['count']}/{fa['total']}` (`{float(fa['rate']):.1%}`, Wilson {_format_ci_pair(fa['wilson_ci'], is_pct=True)}), "
                f"Winner's Curse `{wc['count']}/{wc['total']}` (`{float(wc['rate']):.1%}`, Wilson {_format_ci_pair(wc['wilson_ci'], is_pct=True)}), "
                f"power vs holdout size: {pwr_bits}."
            )
        if eff_settings:
            readme_lines.append(
                f"- **Effective benchmark settings:** `repair_isolation=\"{eff_settings.get('repair_isolation', 'unknown')}\"`, "
                f"`verifier_bootstrap_resamples={eff_settings.get('verifier_bootstrap_resamples', '?')}`, "
                f"`chooser_max_attempts={eff_settings.get('chooser_max_attempts', '?')}`, "
                f"`detector_min_group_size={eff_settings.get('detector_min_group_size', '?')}`, "
                f"`seed={provenance['seed']}`."
            )
        readme_lines.extend(missing_notes)
        if why_table_md:
            readme_lines.extend(["", f"### {why_heading}", "", why_table_md])
        if scale_headline:
            readme_lines.append(f"- **Scaling:** {scale_headline}")
        readme_lines.extend(["", "### Where It Did Not Work / Limitations", *limitations])

        readme_block = redact_sensitive_text("\n".join(readme_lines) + "\n")
        readme_updated = _sync_readme_results_block(readme_path, readme_block)

    return BenchmarkReportResult(
        markdown_path=markdown_path,
        data_export_dir=data_export_dir,
        charts_dir=charts_dir,
        charts_generated=tuple(charts),
        scaling_included=scaling_included,
        outcomes_csv_path=outcomes_csv_path,
        readme_updated=readme_updated,
    )
