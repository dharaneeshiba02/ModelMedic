"""Debug stage-by-stage determinism for lightgbm data_shift_mean_scale s2448 across 5 fresh processes.

Usage:
    .\\.venv\\Scripts\\python.exe scripts\\debug_lgbm_divergence.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from modelmedic.benchmark.runner import (
    _apply_scenario_injection,
    _fit_bench_adapter,
    build_pinned_benchmark_settings,
)
from modelmedic.chooser.baselines import FixedPlaybookBaseline
from modelmedic.chooser.grid import _make_grid_dataset
from modelmedic.data.splits import ROW_ID_COL, SplitName, VaultAccess, load_split_lazy
from modelmedic.pipeline.run_loop import run_repair_pipeline

SCENARIO_ID = "shift__synth_binary_subpop__lightgbm__data_shift_mean_scale__0.45__s2448"
DS_NAME = "synth_binary_subpop"
MODEL_FAMILY = "lightgbm"
MODE_NAME = "data_shift_mean_scale"
SEVERITY = 0.45
SC_SEED = 2448
OUT_DIR = Path("logs")


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def _sha256_json(obj: Any) -> str:
    return _sha256_bytes(json.dumps(obj, sort_keys=True, default=str).encode("utf-8"))


def _sha256_df(df: pl.DataFrame) -> str:
    ordered = df.sort(ROW_ID_COL) if ROW_ID_COL in df.columns else df
    return _sha256_bytes(ordered.write_ipc(None).getvalue())


def _run_once(work_dir: Path) -> dict[str, Any]:
    app_settings = build_pinned_benchmark_settings(
        data_dir=work_dir,
        mlflow_uri=f"sqlite:///{(work_dir / 'mlflow.db').as_posix()}",
        random_seed=42,
    )
    manifest, ds_settings = _make_grid_dataset(
        DS_NAME,
        SC_SEED,
        work_dir / "datasets",
        target_rows=app_settings.chooser_grid_rows,
        ratios=app_settings.split_ratios,
    )
    overrides = _apply_scenario_injection(
        manifest,
        ds_settings,
        MODE_NAME,
        SEVERITY,
        SC_SEED,
        work_dir / "injections" / SCENARIO_ID,
        ledger_dir=work_dir,
    )

    stages: dict[str, Any] = {}
    for sp in (SplitName.TRAIN, SplitName.VALIDATION, SplitName.TEST):
        if sp in overrides:
            df = pl.read_parquet(overrides[sp])
        else:
            df = (
                pl.scan_parquet(manifest.parquet_path)
                .join(pl.scan_parquet(manifest.index_path_for(sp)), on=ROW_ID_COL, how="inner")
                .sort(ROW_ID_COL)
                .collect(engine="streaming")
            )
        stages[f"split_{sp.value}"] = _sha256_df(df)

    # Hash vault copy via a separate ledger so the pipeline's ledger stays clean
    vault_df = (
        pl.read_parquet(overrides[SplitName.VAULT])
        if SplitName.VAULT in overrides
        else load_split_lazy(
            manifest,
            SplitName.VAULT,
            vault_access=VaultAccess(ledger_path=work_dir / "inspect_vault.db"),
            run_id=f"inspect:{SCENARIO_ID}",
        ).collect()
    )
    stages["split_vault"] = _sha256_df(vault_df)

    train_pd = (
        pl.read_parquet(overrides[SplitName.TRAIN]).sort(ROW_ID_COL).to_pandas()
        if SplitName.TRAIN in overrides
        else (
            pl.scan_parquet(manifest.parquet_path)
            .join(pl.scan_parquet(manifest.train_idx_path), on=ROW_ID_COL, how="inner")
            .sort(ROW_ID_COL)
            .collect(engine="streaming")
            .to_pandas()
        )
    )
    val_pd = (
        pl.read_parquet(overrides[SplitName.VALIDATION]).sort(ROW_ID_COL).to_pandas()
        if SplitName.VALIDATION in overrides
        else (
            pl.scan_parquet(manifest.parquet_path)
            .join(pl.scan_parquet(manifest.val_idx_path), on=ROW_ID_COL, how="inner")
            .sort(ROW_ID_COL)
            .collect(engine="streaming")
            .to_pandas()
        )
    )
    feat_cols = [c for c in train_pd.columns if c not in {ROW_ID_COL, ds_settings.target_column}]
    adapter = _fit_bench_adapter(
        MODEL_FAMILY,
        train_pd,
        ds_settings,
        seed=SC_SEED,
        n_jobs=app_settings.n_jobs,
        fast_mode=False,
    )
    stages["init_val_proba"] = _sha256_bytes(
        np.ascontiguousarray(adapter.predict_proba(val_pd[feat_cols])).tobytes()
    )
    stages["init_vault_proba"] = _sha256_bytes(
        np.ascontiguousarray(adapter.predict_proba(vault_df.sort(ROW_ID_COL).to_pandas()[feat_cols])).tobytes()
    )
    est = getattr(adapter, "_model", None)
    if est is not None and hasattr(est, "named_steps") and "model" in est.named_steps:
        booster = getattr(est.named_steps["model"], "booster_", None)
        if booster is not None:
            stages["init_tree_dump"] = _sha256_json(booster.dump_model())

    res = run_repair_pipeline(
        adapter,
        manifest,
        ds_settings,
        app_settings=app_settings,
        run_id=f"dbg:{SCENARIO_ID}",
        chooser=FixedPlaybookBaseline(),
        split_parquet_overrides=overrides,
        seed=SC_SEED,
    )
    stages["findings"] = _sha256_json([f.model_dump(mode="json") for f in res.findings])
    stages["findings_raw"] = [
        {"type": f.failure_type.value, "sev": f.severity, "group": f.affected_group}
        for f in res.findings
    ]
    stages["diagnosis"] = _sha256_json(res.diagnosis_summary)
    attempts_clean = [
        {k: v for k, v in a.model_dump(mode="json").items() if k != "time_cost_sec"}
        for a in res.attempts
    ]
    stages["attempts_hash"] = _sha256_json(attempts_clean)
    stages["attempts_clean"] = attempts_clean
    stages["submitted_candidate_id"] = res.submitted_candidate_id
    vr = res.verification_result
    stages["verifier"] = (
        {
            "accepted": vr.accepted,
            "gain": round(float(vr.targeted_gain), 6),
            "harm": round(float(vr.harm_elsewhere), 6),
            "ci": [round(float(vr.confidence_interval.lower), 6), round(float(vr.confidence_interval.upper), 6)],
            "before": vr.vault_before,
            "after": vr.vault_after,
            "reason": vr.reason,
        }
        if vr is not None
        else None
    )
    return stages


def _worker() -> int:
    with tempfile.TemporaryDirectory(prefix="mm_lgbm_dbg_", ignore_cleanup_errors=True) as td:
        out = _run_once(Path(td))
    print(json.dumps(out))
    return 0


def main() -> int:
    if len(sys.argv) == 2 and sys.argv[1] == "--worker":
        return _worker()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []
    for k in range(1, 6):
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        runs.append(data)
        out_path = OUT_DIR / f"lgbm_div_run_{k}.json"
        out_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        print(
            f"run {k}: cand={data['submitted_candidate_id']} "
            f"gain={data['verifier']['gain'] if data['verifier'] else None} "
            f"attempts_hash={data['attempts_hash']} "
            f"init_tree={data.get('init_tree_dump')}"
        )

    compare_keys = [
        "split_train",
        "split_validation",
        "split_test",
        "split_vault",
        "init_tree_dump",
        "init_val_proba",
        "init_vault_proba",
        "findings",
        "diagnosis",
        "attempts_hash",
        "submitted_candidate_id",
        "verifier",
    ]
    print("\n=== STAGE DIFF ACROSS 5 FRESH PROCESSES ===")
    first_div = None
    for key in compare_keys:
        vals = [json.dumps(r.get(key), sort_keys=True) for r in runs]
        uniq = len(set(vals))
        status = "IDENTICAL" if uniq == 1 else f"DIVERGED ({uniq} distinct values)"
        if uniq > 1 and first_div is None:
            first_div = key
        print(f"  {key:24s}: {status}")
    print(f"\nFIRST DIVERGENCE: {first_div}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
