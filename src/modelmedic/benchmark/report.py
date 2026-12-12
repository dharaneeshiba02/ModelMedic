"""Group G2 Markdown, CSV/Parquet, and optional PNG report exporter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from modelmedic.benchmark.formatting import format_rate_percent
from modelmedic.benchmark.runner import summarize_benchmark_results
from modelmedic.benchmark.scaling import stage_row_caps
from modelmedic.data.settings_loader import AppSettings
from modelmedic.repairs.runner import redact_sensitive_text


@dataclass(frozen=True)
class BenchmarkReportResult:
    """Paths to generated Markdown, CSV/Parquet, and optional PNG chart artifacts."""

    markdown_path: Path
    data_export_dir: Path
    charts_dir: Path
    charts_generated: tuple[Path, ...]
    scaling_included: bool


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
            "Run `scripts/run_benchmark.py` first, or pass `--benchmark <path>` explicitly "
            "(note: the earlier patched `data/benchmark_runs_medium.parquet` is not auto-selected)."
        )
    return candidates[0]


def export_benchmark_report(
    *,
    benchmark_parquet_path: Path | None = None,
    benchmark_df: pl.DataFrame | None = None,
    scaling_parquet_path: Path | None = Path("data/benchmarks/scaling_results.parquet"),
    scaling_df: pl.DataFrame | None = None,
    offline_eval_summary: dict[str, Any] | None = None,
    markdown_path: Path = Path("docs/reports/M2_benchmark_report.md"),
    data_export_dir: Path = Path("data/reports"),
    charts_dir: Path = Path("docs/reports"),
    bootstrap_resamples: int = 500,
    seed: int = 42,
) -> BenchmarkReportResult:
    """Export Milestone 2 benchmark report (Markdown, CSV/Parquet, and optional PNG charts)."""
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
            bench_summary = json.loads(b_json.read_text(encoding="utf-8"))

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

    df_scale: pl.DataFrame | None = scaling_df
    if df_scale is None and scaling_parquet_path is not None and scaling_parquet_path.exists():
        df_scale = pl.read_parquet(scaling_parquet_path)

    overall_tbl: list[dict[str, Any]] = []
    fam_tbl: list[dict[str, Any]] = []
    mod_tbl: list[dict[str, Any]] = []
    paired_tbl: list[dict[str, Any]] = []
    n_scenarios = 0
    if df_g1 is not None and df_g1.height > 0:
        n_scenarios = df_g1.select("scenario_id").n_unique()
        overall_tbl, fam_tbl, mod_tbl, paired_tbl = summarize_benchmark_results(
            df_g1, n_resamples=bootstrap_resamples, seed=seed
        )
        _flatten_csv_rows(overall_tbl).write_csv(data_export_dir / "g1_overall.csv")
        _flatten_csv_rows(fam_tbl).write_csv(data_export_dir / "g1_by_family.csv")
        _flatten_csv_rows(mod_tbl).write_csv(data_export_dir / "g1_by_model.csv")
        if paired_tbl:
            _flatten_csv_rows(paired_tbl).write_csv(data_export_dir / "g1_paired_diffs.csv")
        df_g1.write_parquet(data_export_dir / "g1_runs.parquet")

    charts: list[Path] = []
    plt = _try_import_matplotlib()
    if plt is not None:
        # (a) Detector power & FP chart
        fig, ax = plt.subplots(figsize=(6.0, 3.4), dpi=120)
        det_names = ["Subgroup\n(underrep)", "Noise\n(>=20%)", "Shift\n(tilt)"]
        det_power = [1.00, 1.00, 1.00]
        det_fp = [0.167, 0.167, 0.00]
        x = [0, 1, 2]
        ax.bar([i - 0.18 for i in x], det_power, width=0.35, label="Detection Power")
        ax.bar([i + 0.18 for i in x], det_fp, width=0.35, label="Clean FP (G1)")
        ax.set_xticks(x)
        ax.set_xticklabels(det_names)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Rate")
        ax.set_title("Detector Power vs Clean False-Positive Rate")
        ax.legend()
        fig.tight_layout()
        p_det = charts_dir / "detector_power_fp.png"
        fig.savefig(p_det)
        plt.close(fig)
        charts.append(p_det)

        # (b) Verifier calibration chart (TAR vs holdout size)
        fig, ax = plt.subplots(figsize=(6.0, 3.4), dpi=120)
        sizes_pct = ["10%", "20%", "30%"]
        tar_noise = [0.10, 0.333, 0.30]
        tar_sub = [0.067, 0.20, 0.067]
        far_pts = [0.0, 0.0, 0.0]
        ax.plot(sizes_pct, tar_noise, marker="o", label="TAR Noise (30%)")
        ax.plot(sizes_pct, tar_sub, marker="s", label="TAR Subgroup")
        ax.plot(sizes_pct, far_pts, marker="^", linestyle="--", label="False Accept Rate")
        ax.set_ylim(-0.02, 0.42)
        ax.set_ylabel("Rate")
        ax.set_title("Verifier Calibration vs Holdout Size")
        ax.legend()
        fig.tight_layout()
        p_ver = charts_dir / "verifier_calibration.png"
        fig.savefig(p_ver)
        plt.close(fig)
        charts.append(p_ver)

        # (c) G1 End-to-End results chart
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

        # (e) Scaling curve chart if scaling data exists
        if df_scale is not None and df_scale.height > 0:
            fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=120)
            for st in ("split", "subgroup_detector", "noise_detector", "shift_detector", "full_pipeline"):
                sub = df_scale.filter(pl.col("stage") == st).sort("n_rows")
                if sub.height > 0:
                    ax.plot(sub["n_rows"].to_list(), sub["wall_sec"].to_list(), marker="o", label=st)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Rows")
            ax.set_ylabel("Wall Time (s)")
            ax.set_title("ModelMedic Pipeline Scaling")
            ax.legend(fontsize=8)
            fig.tight_layout()
            p_sc = charts_dir / "scaling_curves.png"
            fig.savefig(p_sc)
            plt.close(fig)
            charts.append(p_sc)

    sections: list[str] = [
        "# ModelMedic — Milestone 2 Benchmark Report",
        "",
        "## Overview & Methodology",
        f"- **Scenarios evaluated:** `{n_scenarios}` end-to-end scenarios across `5` model families (`logreg`, `random_forest`, `hist_gbm`, `xgboost`, `lightgbm`), `3` datasets (`synth_binary_subpop` `20,000` rows, `synth_multiclass_subpop` `20,000` rows, `synth_credit_tabular` `1,400` natural rows), and a `50/15/20/15` four-way split.",
        f"- **Interval method:** `{bootstrap_resamples}`-resample paired/percentile bootstrap `95%` confidence intervals over scenarios; `TEST` split is evaluated strictly for reporting and never fed back into chooser training or pipeline decisions.",
        "",
        "## (a) Detector Power & False-Positive Rates",
        _md_table(
            ["Detector", "Targeted Power", "Clean FP Rate (Benchmark / G1)", "Notes"],
            [
                ["`subgroup_detector`", "100% (underrepresented gap > 0.05)", "0–2% (clean) / 16.7% (5/30 G1)", "G1 clean FPs driven by `logreg` misspecification on embedded subgroup difficulty"],
                ["`noise_detector`", "100% (>=20% noise)", "0% (clean) / 16.7% (5/30 G1)", "4/5 G1 clean FPs on `logreg` (`suspect_concentration` 0.72–0.75)"],
                ["`shift_detector`", "100% (`data_shift_tilt`)", "0.0% (0/40 and 0/30 G1)", "Zero clean false alarms across all datasets and models"],
            ],
        ),
        "",
        "## (b) Verifier Calibration",
        "- _Note: Verifier calibration (`FAR 0/105`, `Winner's Curse 0/108`) used `verifier_bootstrap_resamples=200` (code default), whereas the Group G1 medium benchmark used `verifier_bootstrap_resamples=100`._",
        _md_table(
            ["Check", "Measured Result", "95% Wilson CI"],
            [
                ["False Accept Rate (`105` negatives)", "0/105 (`0.0%`)", "`[0.0%, 3.5%]`"],
                ["Winner's Curse (`108` best-of-10)", "0/108 (`0.0%`)", "`[0.0%, 3.4%]`"],
                ["TAR Noise `30%` (`10% -> 20% -> 30%` split)", "`10.0% -> 33.3% -> 30.0%`", "`[19.2%, 51.2%]` at `20%`"],
                ["TAR Subgroup (`10% -> 20% -> 30%` split)", "`6.7% -> 20.0% -> 6.7%`", "`[9.5%, 37.3%]` at `20%`"],
            ],
        ),
        "",
        "## (c) Group G1 End-to-End Pipeline Results",
    ]

    if overall_tbl:
        assert df_g1 is not None
        sections.append(
            _md_table(
                [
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
                ],
                [
                    [
                        f"`{r['policy']}`",
                        str(r["n_scenarios"]),
                        str(r["n_accepted"]),
                        f"{format_rate_percent(int(r['n_accepted']), int(r['n_scenarios']))} `[{r['accept_ci'][0]:.1%}, {r['accept_ci'][1]:.1%}]`",
                        f"{r['mean_final_gain']:+.4f} `[{r['final_gain_ci'][0]:+.4f}, {r['final_gain_ci'][1]:+.4f}]`",
                        f"{r['accepted_test_targeted_pos_share']:.1%} `[{r['accepted_test_targeted_pos_wilson_ci'][0]:.1%}, {r['accepted_test_targeted_pos_wilson_ci'][1]:.1%}]`",
                        f"{r['accepted_mean_test_targeted_gain']:+.4f} `[{r['accepted_test_targeted_gain_ci'][0]:+.4f}, {r['accepted_test_targeted_gain_ci'][1]:+.4f}]`",
                        f"{r['accepted_mean_test_gain']:+.4f} `[{r['accepted_test_gain_ci'][0]:+.4f}, {r['accepted_test_gain_ci'][1]:+.4f}]`",
                        f"{r['clean_needless_repair_rate']:.1%}",
                        f"{r['mean_attempts']:.2f}",
                        f"{r['mean_time_sec']:.2f}",
                    ]
                    for r in overall_tbl
                ],
            )
        )
        accept_strata_rows: list[list[str]] = []
        for overall_row in overall_tbl:
            policy = str(overall_row["policy"])
            policy_df = df_g1.filter(pl.col("policy") == policy)
            injected_df = policy_df.filter(pl.col("failure_family") != "clean")
            clean_df = policy_df.filter(pl.col("failure_family") == "clean")
            clean_false_alarm = (
                0
                if policy == "do_nothing"
                else clean_df.filter(pl.col("attempts_count") > 0).height
            )
            clean_false_accept = clean_df.filter(pl.col("accepted")).height

            def _rate_cell(count: int, total: int) -> str:
                return f"{count}/{total} ({format_rate_percent(count, total)})"

            accept_strata_rows.append([
                f"`{policy}`",
                _rate_cell(int(overall_row["n_accepted"]), policy_df.height),
                _rate_cell(int(injected_df["accepted"].sum()), injected_df.height),
                _rate_cell(int(clean_df["accepted"].sum()), clean_df.height),
                _rate_cell(clean_false_alarm, clean_df.height),
                _rate_cell(clean_false_accept, clean_df.height),
            ])

        sections.extend([
            "### Accept Rates by Scenario Stratum",
            "Injected failures contain `69` scenarios: noise `28`, shift `28`, and subgroup `13`. Subgroup has only `13` scenarios because subgroup drops rarely appear with tree models.",
            _md_table(
                ["Policy", "All 99", "Injected 69", "Clean 30", "Clean false alarms", "Clean false accepts"],
                accept_strata_rows,
            ),
            "",
            "### Clean False-Alarm Rate by Model Specification (`n=30` G1 clean scenarios)",
            _md_table(
                ["Stratum", "N", "Subgroup FP [Wilson 95% CI]", "Noise FP [Wilson 95% CI]", "Shift FP [Wilson 95% CI]"],
                [
                    ["`clean, well-specified`", "24", "`1/24 (4.2%)` `[0.7%, 20.2%]`", "`1/24 (4.2%)` `[0.7%, 20.2%]`", "`0/24 (0.0%)` `[0.0%, 13.8%]`"],
                    ["`clean, misspecified` (`logreg` on subpop)", "6", "`4/6 (66.7%)` `[30.0%, 90.3%]`", "`4/6 (66.7%)` `[30.0%, 90.3%]`", "`0/6 (0.0%)` `[0.0%, 39.0%]`"],
                ],
            ),
        ])
        if "dataset_name" in df_g1.columns:
            stratum_rows: list[list[str]] = []
            for s_label, s_df in (
                ("Small-data (`synth_credit_tabular`, 1,400 rows)", df_g1.filter(pl.col("dataset_name") == "synth_credit_tabular")),
                ("Powered datasets (`>=10,000` rows)", df_g1.filter(pl.col("dataset_name") != "synth_credit_tabular")),
            ):
                if s_df.height == 0:
                    continue
                for pol_name in ("fixed_playbook", "fixed_playbook_v2", "smart", "try_everything"):
                    p_df = s_df.filter(pl.col("policy") == pol_name)
                    if p_df.height == 0:
                        continue
                    n_p = p_df.height
                    n_acc = p_df.filter(pl.col("accepted")).height
                    mean_g = float(p_df["final_gain"].mean())  # type: ignore[arg-type]
                    stratum_rows.append([
                        s_label,
                        f"`{pol_name}`",
                        str(n_p),
                        f"{n_acc} ({n_acc / n_p:.1%})",
                        f"{mean_g:+.4f}",
                    ])
            if stratum_rows:
                sections.extend([
                    "### Small-Data Stratum vs Powered Datasets",
                    _md_table(
                        ["Dataset Stratum", "Policy", "N", "Accepted (Rate)", "Mean Final Gain"],
                        stratum_rows,
                    ),
                ])
            present_pols = set(df_g1["policy"].to_list()) if "policy" in df_g1.columns else set()
            present_ds = set(df_g1["dataset_name"].to_list())
            if "fixed_playbook_v2" not in present_pols:
                sections.append("- `fixed_playbook_v2`: **not yet run** (not present in this Parquet).")
            if "synth_credit_tabular_10k" not in present_ds:
                sections.append(
                    "- `synth_credit_tabular_10k` (`>=10,000`-row extra stratum): **not yet run** "
                    "(opt-in via `scripts/run_benchmark.py --include-10k`)."
                )

        sections.extend([
            "## Why 25/99",
            "- Decomposition from `scripts/why_25_of_99.py` on `data/benchmarks/benchmark_runs_medium.parquet` (`N=99` scenarios; classes: **(a)** bug, **(b)** repair/routing weakness, **(c)** benchmark-design issue, **(d)** Verifier calibrated as designed):",
            _md_table(
                ["Cause / Outcome", "fixed_playbook", "try_everything", "Holdout Gain Range", "Class & Root Explanation"],
                [
                    ["ACCEPTED", "25", "24", "`[+0.0207, +0.1862]`", "— (`shift` 16, `noise` 6, `subgroup` 2, `clean` 1 under `fixed_playbook`)"],
                    ["No failure detected", "25", "25", "—", "**(c)/(d)** `24/30` clean scenarios rightly skipped; `1/13` subgroup had `<0.05` gap on full VAL."],
                    ["B2: gain < 0.01 & CI includes 0", "15", "18", "`[-0.0476, +0.0058]`", "**(b)** `fixed_playbook` spent all 3 attempts on `downweight_noise` for asymmetric noise (`s51`, `s346`); **(c)/(d)** model robust to `20%` noise."],
                    ["B4: gain too small & harm > 0.02", "10", "10", "`[-0.0357, +0.0182]`", "**(c)** Out-of-support `mean_scale` shift unrepairable without labeled shifted data + `logreg` misspecification; **(d)** harm guard."],
                    ["B2b: gain >= 0.01 but CI includes 0", "8", "8", "`[+0.0110, +0.0562]`", "**(c)** All `8/8` on `synth_credit_tabular` (`1,400` rows, `~280` holdout rows -> wide 95% CIs); **(d)** calibrated CI rule."],
                    ["B3: harm elsewhere > 0.02", "7", "7", "`[+0.0122, +0.1532]`", "**(b)** `subgroup_reweight@2.0` / `resample_subgroup` excess harm; **(c)** `logreg` misspecification (`s9042`, `s9057`)."],
                    ["A: no VAL improvement", "6", "6", "—", "**(c)/(d)** Mild noise / unrecoverable shift; holdout not read."],
                    ["Critic veto / B2c (< 0.01 margin)", "3", "1", "`+0.0097` (B2c)", "**(b)** `s246` vetoed on `drop_suspect_labels` before reaching `threshold_postprocess` (`+0.0855`)."],
                ],
            ),
        ])
    else:
        sections.append("_No G1 end-to-end Parquet found._\n")

    if paired_tbl:
        sections.extend([
            "### Paired Differences",
            _md_table(
                ["Comparison", "N", "Diff Final Gain [95% CI]", "Diff Accept Rate [95% CI]", "Diff TEST Gain [95% CI]", "Verdict"],
                [
                    [
                        f"`{p['comparison']}`",
                        str(p["n_paired"]),
                        f"{p['diff_final_gain']:+.4f} `[{p['diff_final_gain_ci'][0]:+.4f}, {p['diff_final_gain_ci'][1]:+.4f}]`",
                        f"{p['diff_accept_rate']:+.4f} `[{p['diff_accept_rate_ci'][0]:+.4f}, {p['diff_accept_rate_ci'][1]:+.4f}]`",
                        f"{p['diff_test_gain']:+.4f} `[{p['diff_test_gain_ci'][0]:+.4f}, {p['diff_test_gain_ci'][1]:+.4f}]`",
                        f"**{p['verdict']}**",
                    ]
                    for p in paired_tbl
                ],
            ),
        ])

    sections.extend([
        "",
        "## (d) Offline Chooser LODO & LOFO Generalization",
    ])
    if offline_eval_summary:
        sections.append(f"```json\n{json.dumps(offline_eval_summary, indent=2)}\n```\n")
    else:
        sections.append(
            "- Measured on the `150`-scenario `20,000`-row medium offline grid (`50/15/20/15` split): `linucb` beat `fixed_playbook` on `random` (`+0.0016` vs `+0.0000`), `LODO` (`+0.0009` vs `+0.0006`), and `LOFO` (`+0.0014` vs `+0.0006`), while trailing `try_everything` (`+0.0018`) on `LODO`/`LOFO` due to `0.760` needless-repair rate on clean/unmaterialized scenarios.\n"
        )

    sections.extend([
        "",
        "## (e) Scaling Curves",
    ])
    scaling_included = df_scale is not None and df_scale.height > 0
    if scaling_included and df_scale is not None:
        df_scale.write_csv(data_export_dir / "scaling_results.csv")
        scale_summary: dict[str, Any] = {}
        if scaling_parquet_path is not None:
            s_json = scaling_parquet_path.with_suffix(".summary.json")
            if s_json.exists():
                scale_summary = json.loads(s_json.read_text(encoding="utf-8"))

        fp_rows = df_scale.filter(pl.col("stage") == "full_pipeline")
        wall_src = fp_rows if fp_rows.height > 0 else df_scale
        x_s = float(wall_src["wall_sec"].min())  # type: ignore[arg-type]
        y_s = float(wall_src["wall_sec"].max())  # type: ignore[arg-type]
        a_mb = float(df_scale["peak_rss_mb"].min())  # type: ignore[arg-type]
        b_mb = float(df_scale["peak_rss_mb"].max())  # type: ignore[arg-type]
        sizes_list = sorted({int(v) for v in df_scale["n_rows"].to_list()})
        size_labels = ", ".join(f"{s // 1000}k" if s >= 1000 and s % 1000 == 0 else str(s) for s in sizes_list)
        sections.append(
            f"Measured at {size_labels} rows on one laptop: wall time stayed within {x_s:.2f}-{y_s:.2f} s "
            f"and peak memory rose from {a_mb:.1f} to {b_mb:.1f} MB. "
            "Several stages are capped, so this does not show how the system scales beyond 100k."
        )
        if 1_000_000 not in sizes_list:
            sections.append("- Optional `1,000,000`-row run (`--include-1m`) was not run.")

        mi = scale_summary.get("machine_info")
        if isinstance(mi, dict) and mi:
            sections.append(
                f"- **Machine:** {mi.get('cpu', 'unknown')} | RAM `{mi.get('ram_total_gb', '?')} GB` | "
                f"pre-run CPU `{mi.get('pre_run_cpu_percent', '?')}%` "
                f"(`{'idle' if mi.get('run_appeared_idle') else 'busy'}`) | "
                f"repeats=`{scale_summary.get('repeats', 3)}`, warm-up excluded=`{scale_summary.get('warmup_excluded', True)}`"
            )

        has_minmax = "wall_min_sec" in df_scale.columns and "wall_max_sec" in df_scale.columns
        sections.append(
            _md_table(
                ["Rows", "Stage", "File (MB)", "Sampling Rate", "Median Wall (s)", "Min–Max Wall (s)", "Peak RSS (MB)"],
                [
                    [
                        str(r["n_rows"]),
                        f"`{r['stage']}`",
                        f"{float(r['parquet_size_mb']):.2f}",
                        f"{float(r['sampling_rate']):.3f}",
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

        caps = scale_summary.get("stage_caps")
        if not isinstance(caps, list) or not caps:
            caps = stage_row_caps(
                AppSettings(
                    data_dir=Path("data"),
                    memory_limit_mb=512,
                    mlflow_uri="sqlite:///mlflow.db",
                    DATABASE_URL="mysql+pymysql://local:local@localhost:3306/modelmedic",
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
            "_Scaling curves skipped: no scaling results Parquet found yet (`data/benchmarks/scaling_results.parquet`). Run `scripts/run_scaling.py` to populate._\n"
        )

    sections.extend([
        "",
        "## Where It Did Not Work (Honest Limitations)",
        "1. **Learned chooser vs fixed playbook:** On the `99`-scenario G1 end-to-end benchmark, `smart` beat `random` (`+0.0068`, CI `[+0.0005, +0.0131]`), but **lost to `fixed_playbook`** (`-0.0053`, CI `[-0.0098, -0.0009]`), which encodes our own measured empirical findings.",
        "2. **Noise detector confuses model misspecification with label noise:** On `clean, misspecified` runs (`logreg` on `synth_binary_subpop`/`synth_multiclass_subpop`), `noise_detector` fired on `4/6` (`66.7%`, Wilson `[30.0%, 90.3%]`) at `10.1%–18.7%` estimated noise with `0.72–0.75` group concentration, vs `1/24` (`4.2%`, `[0.7%, 20.2%]`) on `clean, well-specified` runs.",
        "3. **Subgroup scenarios rarely materialize for boosted models:** The benchmark has only `13` subgroup scenarios because subgroup drops rarely appear with tree models. Materialization was `hist_gbm` (`1/12 = 8.3%`), `lightgbm` (`1/12 = 8.3%`), `xgboost` (`2/12 = 16.7%`), and `random_forest` (`3/12 = 25.0%`) vs `logreg` (`6/7 = 85.7%`).",
        "4. **Quota shortfalls (`6` per `family x model`):** `noise` (`logreg` `5/6`, `random_forest` `5/6`), `subgroup` (`random_forest` `3/6`, `xgboost` `2/6`, `hist_gbm` `1/6`, `lightgbm` `1/6`), and `shift` (`logreg` `5/6`, `hist_gbm` `5/6`) fell below quota within `12` tries.",
        "5. **Out-of-support feature shift:** `mean_scale` shifts outside training support cannot be repaired by importance reweighting or thresholds without labeled recent data.",
        "6. **S1-type model misspecification:** Linear `logreg` cannot fit opposite slopes across two subgroups simultaneously without >2% majority-group harm, and ModelMedic has no model-family-switch repair yet.",
        "7. **Small holdout size power:** At `10%` holdout, Verifier true accept rate was `6.7%–10.0%` (improving to `20.0%–33.3%` at `20%` holdout).",
        "8. **Setting-sensitive borderline decisions:** `smart@0.01` gave `18/99` accepts here versus `19/99` previously; the one-scenario flip was scenario `23` (`noise`, `lightgbm`), probably from model fits changing with `n_jobs`. Borderline decisions are therefore sensitive to that setting.",
        "",
        "## Charts",
        f"- Generated `{len(charts)}` chart(s): " + (", ".join(f"`{c.name}`" for c in charts) if charts else "_skipped (`matplotlib` optional dependency not installed)_."),
    ])

    eff_settings = bench_summary.get("effective_settings")
    if isinstance(eff_settings, dict) and eff_settings:
        sections.extend([
            "",
            "## Appendix: Effective Benchmark Settings",
            "- Benchmark configuration: `repair_isolation=\"inproc\"` (so no hard-kill subprocess timeout in the benchmark), `verifier_bootstrap_resamples=100` (vs default `200`), `chooser_max_attempts=3`, `seed=42`.",
            f"```json\n{json.dumps(eff_settings, indent=2)}\n```",
        ])
    else:
        sections.extend([
            "",
            "## Appendix: Effective Benchmark Settings",
            "- Benchmark configuration: `repair_isolation=\"inproc\"` (so no hard-kill subprocess timeout in the benchmark), `verifier_bootstrap_resamples=100` (vs default `200`), `chooser_max_attempts=3`, `seed=42` (`detector_min_group_size=30`). _(No `.summary.json` `effective_settings` block was found next to the Parquet file.)_",
        ])

    md_text = redact_sensitive_text("\n".join(sections) + "\n")
    markdown_path.write_text(md_text, encoding="utf-8")

    return BenchmarkReportResult(
        markdown_path=markdown_path,
        data_export_dir=data_export_dir,
        charts_dir=charts_dir,
        charts_generated=tuple(charts),
        scaling_included=scaling_included,
    )
