"""Group G2 scaling benchmark measuring wall-clock time and peak RSS across dataset sizes."""

from __future__ import annotations

import json
import platform
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import psutil
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modelmedic.adapters.sklearn_adapter import SklearnAdapter
from modelmedic.data.io import ROW_ID_COL, ingest_to_parquet
from modelmedic.data.settings_loader import AppSettings
from modelmedic.data.splits import create_four_way_split, load_split_lazy, to_public_manifest
from modelmedic.detectors.noise_detector import detect_noisy_labels
from modelmedic.detectors.shift_detector import detect_data_shift
from modelmedic.detectors.subgroup_detector import detect_subgroup_drop
from modelmedic.diagnostics import run_diagnostics
from modelmedic.pipeline.run_loop import run_repair_pipeline
from modelmedic.repairs.runner import execute_repair
from modelmedic.types import (
    AdapterLevel,
    DatasetSettings,
    FailureType,
    ModelMetadata,
    RepairAction,
    SplitName,
    TaskType,
)
from modelmedic.verifier.evaluator import verify_repair


@dataclass(frozen=True)
class ScalingSummary:
    """Outputs, machine metadata, and stage caps from `run_scaling_benchmark`."""

    results_df: pl.DataFrame
    slopes: dict[str, float]
    non_scaling_stages: list[str]
    results_parquet_path: Path
    summary_json_path: Path
    machine_info: dict[str, Any]
    stage_caps: list[dict[str, str]]
    repeats: int = 3
    warmup_excluded: bool = True


def collect_machine_info() -> dict[str, Any]:
    """Collect CPU, RAM, and pre-run CPU load to check whether the machine was idle."""
    vm = psutil.virtual_memory()
    cpu_busy = float(psutil.cpu_percent(interval=0.2))
    phys = psutil.cpu_count(logical=False)
    logical = psutil.cpu_count(logical=True)
    proc_name = platform.processor() or platform.machine() or "unknown"
    return {
        "cpu": f"{proc_name} ({phys or '?'} physical / {logical or '?'} logical cores)",
        "ram_total_gb": round(vm.total / (1024.0 ** 3), 2),
        "ram_available_gb": round(vm.available / (1024.0 ** 3), 2),
        "pre_run_cpu_percent": round(cpu_busy, 1),
        "run_appeared_idle": cpu_busy < 25.0,
    }


def stage_row_caps(settings: AppSettings) -> list[dict[str, str]]:
    """Return the exact row and sample caps governing each scaling stage."""
    return [
        {
            "stage": "split",
            "caps": "Uncapped (streams full dataset to 4-way Parquet splits)",
        },
        {
            "stage": "subgroup_detector",
            "caps": (
                f"detector_sample_rows={settings.detector_sample_rows:,}, "
                f"detector_max_groups={settings.detector_max_groups}, "
                f"verifier_bootstrap_resamples={settings.verifier_bootstrap_resamples}, "
                f"detector_subgroup_max_resamples={settings.detector_subgroup_max_resamples}"
            ),
        },
        {
            "stage": "noise_detector",
            "caps": (
                f"detector_sample_rows={settings.detector_sample_rows:,}, "
                f"detector_noise_kfold={settings.detector_noise_kfold}, "
                f"detector_noise_max_suspects={settings.detector_noise_max_suspects:,}, "
                f"verifier_bootstrap_resamples={settings.verifier_bootstrap_resamples}"
            ),
        },
        {
            "stage": "shift_detector",
            "caps": (
                f"detector_sample_rows={settings.detector_sample_rows:,}, "
                f"_MAX_DOMAIN_ROWS_PER_SPLIT=3,000, "
                f"verifier_bootstrap_resamples={settings.verifier_bootstrap_resamples}"
            ),
        },
        {
            "stage": "diagnostics",
            "caps": (
                f"detector_sample_rows={settings.detector_sample_rows:,}, "
                f"detector_shap_max_rows={settings.detector_shap_max_rows:,} (SHAP bg=100), "
                f"detector_perm_max_rows={settings.detector_perm_max_rows:,} "
                f"(repeats={settings.detector_perm_repeats}), "
                f"verifier_bootstrap_resamples={settings.verifier_bootstrap_resamples}"
            ),
        },
        {
            "stage": "refit_repair / noise_repair / threshold_repair",
            "caps": f"repair_sample_rows={settings.repair_sample_rows:,}",
        },
        {
            "stage": "verifier",
            "caps": (
                f"holdout split ({settings.split_ratios[2]:.0%} of rows), "
                f"verifier_bootstrap_resamples={settings.verifier_bootstrap_resamples}"
            ),
        },
        {
            "stage": "full_pipeline",
            "caps": f"All stage caps above + chooser_max_attempts={settings.chooser_max_attempts}",
        },
    ]


def _measure_stage(fn: Callable[[], Any]) -> tuple[Any, float, float, float]:
    """Run `fn()` while sampling resident memory (MB) in a background thread."""
    proc = psutil.Process()
    base_rss = proc.memory_info().rss / (1024.0 * 1024.0)
    peak_rss = base_rss
    done = threading.Event()

    def _sampler() -> None:
        nonlocal peak_rss
        while not done.is_set():
            rss = proc.memory_info().rss / (1024.0 * 1024.0)
            if rss > peak_rss:
                peak_rss = rss
            done.wait(0.02)

    th = threading.Thread(target=_sampler, daemon=True)
    th.start()
    t0 = time.perf_counter()
    try:
        out = fn()
    finally:
        elapsed = time.perf_counter() - t0
        done.set()
        th.join(timeout=1.0)
        end_rss = proc.memory_info().rss / (1024.0 * 1024.0)
        peak_rss = max(peak_rss, end_rss)

    return out, round(elapsed, 4), round(peak_rss, 2), round(max(0.0, peak_rss - base_rss), 2)


def _generate_scaling_parquet(out_csv: Path, ing_dir: Path, n_rows: int, seed: int) -> tuple[Path, DatasetSettings, float]:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    x2 = rng.normal(size=n_rows)
    group = rng.choice(["A", "B"], size=n_rows, p=[0.70, 0.30])
    logit = np.where(group == "A", x0 + 0.8 * x1 + 0.2 * x2, -0.8 * x0 + 0.8 * x1 + 0.2 * x2)
    y = (logit > 0.0).astype(int)
    pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "group": group, "target": y}).write_csv(out_csv)

    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["group"],
        task_type=TaskType.CLASSIFICATION,
        positive_label=1,
    )
    pq_path, _ = ingest_to_parquet(out_csv, ing_dir, settings)
    size_mb = pq_path.stat().st_size / (1024.0 * 1024.0)
    return pq_path, settings, round(size_mb, 4)


def compute_log_log_slopes(df: pl.DataFrame) -> tuple[dict[str, float], list[str]]:
    """Compute log10(wall_sec) / log10(n_rows) slope per stage and flag super-linear stages."""
    slopes: dict[str, float] = {}
    non_scaling: list[str] = []
    for stage in sorted(set(df["stage"].to_list())):
        sub = df.filter(pl.col("stage") == stage).sort("n_rows")
        if sub.height < 2:
            continue
        xs = np.log10(np.maximum(1.0, sub["n_rows"].to_numpy().astype(np.float64)))
        ys = np.log10(np.maximum(1e-4, sub["wall_sec"].to_numpy().astype(np.float64)))
        slope = float(np.polyfit(xs, ys, 1)[0])
        slopes[stage] = round(slope, 3)
        max_sec = float(sub["wall_sec"].max())  # type: ignore[arg-type]
        if slope > 1.15 or max_sec > 30.0:
            non_scaling.append(f"{stage} (slope={slope:.2f}, max={max_sec:.2f}s)")
    return slopes, non_scaling


def _run_single_scaling_size(
    n_rows: int,
    *,
    resolved_work: Path,
    resolved_app: AppSettings,
    seed: int,
    repeat_idx: int = 0,
    emit: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    tag = f"n_{n_rows}_r{repeat_idx}" if repeat_idx >= 0 else f"warmup_{n_rows}"
    sc_dir = resolved_work / tag
    pq_path, ds_settings, pq_mb = _generate_scaling_parquet(
        sc_dir / "raw.csv", sc_dir / "ingested", n_rows, seed=seed
    )
    samp_rate = round(min(1.0, float(resolved_app.detector_sample_rows) / float(n_rows)), 4)

    manifest, t_s, p_rss, d_rss = _measure_stage(
        lambda: create_four_way_split(
            pq_path, ds_settings, sc_dir / "splits", ratios=resolved_app.split_ratios, seed=seed
        )
    )
    train_df = (
        load_split_lazy(manifest, SplitName.TRAIN)
        .limit(min(20_000, n_rows))
        .sort(ROW_ID_COL)
        .collect()
        .to_pandas()
    )
    feat_cols = ["x0", "x1", "x2", "group"]
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), ["x0", "x1", "x2"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["group"]),
        ]
    )
    pipe = Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=300, random_state=seed))])
    pipe.fit(train_df[feat_cols], train_df["target"].to_numpy())
    adapter = SklearnAdapter(
        pipe,
        metadata=ModelMetadata(
            model_family="sklearn",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type=TaskType.CLASSIFICATION,
            feature_names=feat_cols,
        ),
    )
    pub = to_public_manifest(manifest)
    stage_records: list[dict[str, Any]] = []

    def _record(stage_name: str, wall: float, peak: float, delta: float) -> None:
        rec = {
            "n_rows": n_rows,
            "stage": stage_name,
            "parquet_size_mb": pq_mb,
            "sampling_rate": samp_rate,
            "wall_sec": wall,
            "peak_rss_mb": peak,
            "delta_rss_mb": delta,
        }
        stage_records.append(rec)
        if emit is not None:
            emit(
                f"[scaling n={n_rows} r={repeat_idx + 1}] {stage_name:<18} "
                f"wall={wall:.3f}s peak_rss={peak:.1f}MB file={pq_mb:.2f}MB"
            )

    _record("split", t_s, p_rss, d_rss)

    sg_f, t_sg, p_sg, d_sg = _measure_stage(
        lambda: detect_subgroup_drop(adapter, pub, ds_settings, app_settings=resolved_app, seed=seed)
    )
    _record("subgroup_detector", t_sg, p_sg, d_sg)

    nf_f, t_nf, p_nf, d_nf = _measure_stage(
        lambda: detect_noisy_labels(adapter, pub, ds_settings, app_settings=resolved_app, seed=seed)
    )
    _record("noise_detector", t_nf, p_nf, d_nf)

    sh_f, t_sh, p_sh, d_sh = _measure_stage(
        lambda: detect_data_shift(pub, ds_settings, app_settings=resolved_app, seed=seed)
    )
    _record("shift_detector", t_sh, p_sh, d_sh)

    findings = tuple(f for f in (sg_f, nf_f, sh_f) if f is not None)
    _, t_dg, p_dg, d_dg = _measure_stage(
        lambda: run_diagnostics(adapter, pub, ds_settings, findings=findings, app_settings=resolved_app, seed=seed)
    )
    _record("diagnostics", t_dg, p_dg, d_dg)

    rep_ref, t_rr, p_rr, d_rr = _measure_stage(
        lambda: execute_repair(
            RepairAction(
                repair_name="subgroup_reweight",
                target_failure=FailureType.SUBGROUP_DROP,
                required_model_level=AdapterLevel.REFITTABLE,
                parameters={"multiplier": 2.0},
            ),
            adapter,
            manifest,
            ds_settings,
            app_settings=resolved_app,
            run_id=n_rows * 10 + 1,
            seed=seed,
        )
    )
    _record("refit_repair", t_rr, p_rr, d_rr)

    _, t_nr, p_nr, d_nr = _measure_stage(
        lambda: execute_repair(
            RepairAction(
                repair_name="downweight_noise",
                target_failure=FailureType.NOISY_LABELS,
                required_model_level=AdapterLevel.REFITTABLE,
                parameters={"noise_weight": 0.2},
            ),
            adapter,
            manifest,
            ds_settings,
            app_settings=resolved_app,
            run_id=n_rows * 10 + 2,
            seed=seed,
        )
    )
    _record("noise_repair", t_nr, p_nr, d_nr)

    _, t_tr, p_tr, d_tr = _measure_stage(
        lambda: execute_repair(
            RepairAction(
                repair_name="threshold_postprocess",
                target_failure=FailureType.DATA_SHIFT,
                required_model_level=AdapterLevel.BLACK_BOX,
            ),
            adapter,
            manifest,
            ds_settings,
            app_settings=resolved_app,
            run_id=n_rows * 10 + 3,
            seed=seed,
        )
    )
    _record("threshold_repair", t_tr, p_tr, d_tr)

    run_tag = f"{n_rows}_r{repeat_idx}" if repeat_idx >= 0 else f"warmup_{n_rows}"
    cand = rep_ref.candidate_adapter or adapter
    _, t_vr, p_vr, d_vr = _measure_stage(
        lambda: verify_repair(
            adapter,
            cand,
            manifest,
            ds_settings,
            run_id=f"scale_ver_{run_tag}_{seed}",
            app_settings=resolved_app,
        )
    )
    _record("verifier", t_vr, p_vr, d_vr)

    _, t_fp, p_fp, d_fp = _measure_stage(
        lambda: run_repair_pipeline(
            adapter,
            manifest,
            ds_settings,
            run_id=f"scale_pipe_{run_tag}_{seed}",
            app_settings=resolved_app,
            seed=seed,
        )
    )
    _record("full_pipeline", t_fp, p_fp, d_fp)
    return stage_records


def run_scaling_benchmark(
    *,
    sizes: Sequence[int] = (1_000, 10_000, 100_000),
    repeats: int = 3,
    warmup: bool = True,
    out_parquet_path: Path | None = None,
    work_dir: Path | None = None,
    app_settings: AppSettings | None = None,
    resume: bool = True,
    stop_requested: Callable[[], bool] | None = None,
    progress_callback: Callable[[str], None] | None = None,
    seed: int = 42,
    verbose: bool = True,
) -> ScalingSummary:
    """Measure wall-clock time (median/min/max over repeats after warm-up) and peak RSS."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")

    resolved_app = (app_settings or AppSettings(
        data_dir=Path("data"),
        memory_limit_mb=512,
        mlflow_uri="sqlite:///mlflow.db",
        DATABASE_URL="mysql+pymysql://test:test@localhost:3306/modelmedic",
        repair_isolation="inproc",
    )).model_copy(update={"repair_isolation": "inproc", "n_jobs": 2})

    resolved_work = work_dir or (resolved_app.data_dir / "benchmarks" / ".scaling_work")
    resolved_work.mkdir(parents=True, exist_ok=True)
    resolved_out = out_parquet_path or (resolved_app.data_dir / "benchmarks" / "scaling_results.parquet")
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    journal_path = resolved_out.with_suffix(".jsonl")
    summary_path = resolved_out.with_suffix(".summary.json")

    if not resume and journal_path.exists():
        journal_path.unlink()

    rows_by_key: dict[tuple[int, str], dict[str, Any]] = {}
    if resume and resolved_out.exists():
        for r in pl.read_parquet(resolved_out).to_dicts():
            rows_by_key[(int(r["n_rows"]), str(r["stage"]))] = r
    if resume and journal_path.exists():
        for line in journal_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rows_by_key[(int(r["n_rows"]), str(r["stage"]))] = r

    def _emit(msg: str) -> None:
        if progress_callback is not None:
            progress_callback(msg)
        elif verbose:
            print(msg)

    expected_stages = (
        "split",
        "subgroup_detector",
        "noise_detector",
        "shift_detector",
        "diagnostics",
        "refit_repair",
        "noise_repair",
        "threshold_repair",
        "verifier",
        "full_pipeline",
    )

    machine_info = collect_machine_info()
    caps = stage_row_caps(resolved_app)
    _emit(
        f"[scaling] machine: {machine_info['cpu']} | RAM={machine_info['ram_total_gb']:.1f}GB "
        f"(avail={machine_info['ram_available_gb']:.1f}GB) | "
        f"pre_run_cpu={machine_info['pre_run_cpu_percent']:.1f}% "
        f"({'idle' if machine_info['run_appeared_idle'] else 'busy'})"
    )

    needs_work = any(
        not all((n_rows, st) in rows_by_key for st in expected_stages) for n_rows in sizes
    )
    if warmup and needs_work and sizes:
        warmup_rows = min(300, min(sizes))
        _emit(f"[scaling] running untimed warm-up pass (n={warmup_rows}) to exclude one-time imports...")
        _run_single_scaling_size(
            warmup_rows,
            resolved_work=resolved_work,
            resolved_app=resolved_app,
            seed=seed + 9999,
            repeat_idx=-1,
            emit=None,
        )

    for n_rows in sizes:
        if stop_requested is not None and stop_requested():
            _emit(f"[scaling] Stop requested cleanly before size={n_rows}.")
            break
        if all((n_rows, st) in rows_by_key for st in expected_stages):
            _emit(f"[scaling] size={n_rows} already cached, skipping.")
            continue

        per_stage: dict[str, list[dict[str, Any]]] = {st: [] for st in expected_stages}
        for r_idx in range(repeats):
            recs = _run_single_scaling_size(
                n_rows,
                resolved_work=resolved_work,
                resolved_app=resolved_app,
                seed=seed + r_idx,
                repeat_idx=r_idx,
                emit=_emit,
            )
            for rec in recs:
                per_stage[str(rec["stage"])].append(rec)

        for st in expected_stages:
            reps = per_stage[st]
            walls = [float(x["wall_sec"]) for x in reps]
            peaks = [float(x["peak_rss_mb"]) for x in reps]
            deltas = [float(x["delta_rss_mb"]) for x in reps]
            agg = {
                "n_rows": n_rows,
                "stage": st,
                "parquet_size_mb": round(float(np.median([float(x["parquet_size_mb"]) for x in reps])), 4),
                "sampling_rate": float(reps[0]["sampling_rate"]),
                "repeats": repeats,
                "wall_sec": round(float(np.median(walls)), 4),
                "wall_median_sec": round(float(np.median(walls)), 4),
                "wall_min_sec": round(float(min(walls)), 4),
                "wall_max_sec": round(float(max(walls)), 4),
                "wall_repeats_sec": json.dumps([round(w, 4) for w in walls]),
                "peak_rss_mb": round(float(np.median(peaks)), 2),
                "peak_rss_max_mb": round(float(max(peaks)), 2),
                "delta_rss_mb": round(float(np.median(deltas)), 2),
            }
            rows_by_key[(n_rows, st)] = agg
            with journal_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(agg, sort_keys=True) + "\n")
            _emit(
                f"[scaling n={n_rows} summary/{repeats}x] {st:<18} "
                f"median={agg['wall_median_sec']:.3f}s [{agg['wall_min_sec']:.3f}, {agg['wall_max_sec']:.3f}] "
                f"peak_rss={agg['peak_rss_mb']:.1f}MB"
            )

    all_rows = list(rows_by_key.values())
    if all_rows:
        tmp_pq = resolved_out.with_suffix(".tmp.parquet")
        pl.DataFrame(all_rows).sort(["n_rows", "stage"]).write_parquet(tmp_pq)
        tmp_pq.replace(resolved_out)
    results_df = pl.read_parquet(resolved_out) if resolved_out.exists() else pl.DataFrame()
    slopes, non_scaling = compute_log_log_slopes(results_df) if results_df.height > 0 else ({}, [])
    sizes_measured = sorted({int(x) for x in results_df["n_rows"].to_list()}) if results_df.height > 0 else []
    summary_payload = {
        "machine_info": machine_info,
        "stage_caps": caps,
        "repeats": repeats,
        "warmup_excluded": warmup,
        "sizes_measured": sizes_measured,
        "includes_1m": 1_000_000 in sizes_measured,
        "descriptive_slopes_only": slopes,
        "non_scaling_stages": non_scaling,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return ScalingSummary(
        results_df=results_df,
        slopes=slopes,
        non_scaling_stages=non_scaling,
        results_parquet_path=resolved_out,
        summary_json_path=summary_path,
        machine_info=machine_info,
        stage_caps=caps,
        repeats=repeats,
        warmup_excluded=warmup,
    )
