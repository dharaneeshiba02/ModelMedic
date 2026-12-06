"""Group G2 scaling benchmark measuring wall-clock time and peak RSS across dataset sizes."""

from __future__ import annotations

import json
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
    """Outputs and per-stage log-log scaling slopes from `run_scaling_benchmark`."""

    results_df: pl.DataFrame
    slopes: dict[str, float]
    non_scaling_stages: list[str]
    results_parquet_path: Path
    summary_json_path: Path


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
    rows_by_key: dict[tuple[int, str], dict[str, Any]],
    journal_path: Path,
    emit: Callable[[str], None],
    seed: int,
) -> None:
    sc_dir = resolved_work / f"n_{n_rows}"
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
        rows_by_key[(n_rows, stage_name)] = rec
        with journal_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        emit(f"[scaling n={n_rows}] {stage_name:<18} wall={wall:.3f}s peak_rss={peak:.1f}MB file={pq_mb:.2f}MB")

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

    cand = rep_ref.candidate_adapter or adapter
    _, t_vr, p_vr, d_vr = _measure_stage(
        lambda: verify_repair(
            adapter,
            cand,
            manifest,
            ds_settings,
            run_id=f"scale_ver_{n_rows}_{seed}",
            app_settings=resolved_app,
        )
    )
    _record("verifier", t_vr, p_vr, d_vr)

    _, t_fp, p_fp, d_fp = _measure_stage(
        lambda: run_repair_pipeline(
            adapter,
            manifest,
            ds_settings,
            run_id=f"scale_pipe_{n_rows}_{seed}",
            app_settings=resolved_app,
            seed=seed,
        )
    )
    _record("full_pipeline", t_fp, p_fp, d_fp)


def run_scaling_benchmark(
    *,
    sizes: Sequence[int] = (1_000, 10_000, 100_000),
    out_parquet_path: Path | None = None,
    work_dir: Path | None = None,
    app_settings: AppSettings | None = None,
    resume: bool = True,
    stop_requested: Callable[[], bool] | None = None,
    progress_callback: Callable[[str], None] | None = None,
    seed: int = 42,
    verbose: bool = True,
) -> ScalingSummary:
    """Measure wall-clock time and peak RSS across dataset sizes and pipeline stages."""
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

    for n_rows in sizes:
        if stop_requested is not None and stop_requested():
            _emit(f"[scaling] Stop requested cleanly before size={n_rows}.")
            break
        if all((n_rows, st) in rows_by_key for st in expected_stages):
            _emit(f"[scaling] size={n_rows} already cached, skipping.")
            continue

        _run_single_scaling_size(
            n_rows,
            resolved_work=resolved_work,
            resolved_app=resolved_app,
            rows_by_key=rows_by_key,
            journal_path=journal_path,
            emit=_emit,
            seed=seed,
        )

    all_rows = list(rows_by_key.values())
    if all_rows:
        tmp_pq = resolved_out.with_suffix(".tmp.parquet")
        pl.DataFrame(all_rows).sort(["n_rows", "stage"]).write_parquet(tmp_pq)
        tmp_pq.replace(resolved_out)
    results_df = pl.read_parquet(resolved_out) if resolved_out.exists() else pl.DataFrame()
    slopes, non_scaling = compute_log_log_slopes(results_df) if results_df.height > 0 else ({}, [])
    summary_path.write_text(
        json.dumps({"slopes": slopes, "non_scaling_stages": non_scaling}, indent=2),
        encoding="utf-8",
    )
    return ScalingSummary(
        results_df=results_df,
        slopes=slopes,
        non_scaling_stages=non_scaling,
        results_parquet_path=resolved_out,
        summary_json_path=summary_path,
    )
