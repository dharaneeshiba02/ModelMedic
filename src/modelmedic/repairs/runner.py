"""Single-entry repair runner with baseline caching, hard timeouts, budgets, and DB/MLflow logging.

Why isolation rules apply here:
    All execution and scoring use only TRAIN and VALIDATION via `PublicSplitManifest`.
    Held-out evaluation splits are never loaded, inspected, or referenced, and neither
    the input `ModelAdapter` nor original split files are mutated in place.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import pickle
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from modelmedic.adapters.base import ModelAdapter
from modelmedic.data.settings_loader import AppSettings
from modelmedic.db.engine import redact_db_error, redact_db_url
from modelmedic.db.repository import Repository
from modelmedic.repairs.base import (
    BaseRepair,
    _validate_public_overrides,
    compute_classification_metrics,
    load_repair_splits,
    resolve_feature_columns,
    resolve_runtime_budget,
)
from modelmedic.repairs.noise_repairs import _extract_optional_subgroup_key
from modelmedic.repairs.registry import DEFAULT_REGISTRY, RepairRegistry
from modelmedic.repairs.subgroup_repairs import (
    _group_mask_from_key,
    _prepare_binned_sensitive_maps,
    _resolve_target_subgroup,
)
from modelmedic.types import (
    AdapterLevel,
    DatasetSettings,
    Diagnosis,
    FailureType,
    Finding,
    PublicSplitManifest,
    RepairAction,
    RepairResult,
    RepairStatus,
    RunEventType,
    SplitManifest,
    SplitName,
    TaskType,
)

logger = logging.getLogger(__name__)

_SECRET_KV_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|access[_-]?token|bearer)\b\s*([=:])\s*([^\s,;'\"]+)"
)
_FULL_DB_URL_RE = re.compile(r"(mysql\+pymysql|mysql|postgresql|postgres|sqlite)://[^\s'\"`]+", re.IGNORECASE)
_BEARER_TOKEN_RE = re.compile(r"\b(sk-[A-Za-z0-9_-]{8,}|nvapi-[A-Za-z0-9_-]{8,}|gsk_[A-Za-z0-9_-]{8,})\b")


def redact_sensitive_text(text: str, *, app_settings: AppSettings | None = None) -> str:
    """Scrub passwords, full database URLs, and API secrets from any logged message or reason."""
    if not text:
        return ""
    cleaned = text
    if app_settings is not None:
        raw_db_url = app_settings.database_url.get_secret_value()
        cleaned = redact_db_error(cleaned_exc := RuntimeError(cleaned), raw_db_url)
        del cleaned_exc
        if raw_db_url in cleaned:
            cleaned = cleaned.replace(raw_db_url, "[REDACTED_DB_URL]")
        masked_db = redact_db_url(raw_db_url)
        if masked_db in cleaned:
            cleaned = cleaned.replace(masked_db, "[REDACTED_DB_URL]")

        for secret_field in (
            app_settings.llm_primary_api_key,
            app_settings.llm_fallback_api_key,
            app_settings.google_ai_studio_api_key,
            app_settings.groq_api_key,
            app_settings.nvidia_nim_api_key,
            app_settings.deepseek_api_key,
        ):
            if secret_field is not None:
                secret_val = secret_field.get_secret_value()
                if secret_val:
                    cleaned = cleaned.replace(secret_val, "***")

    cleaned = _FULL_DB_URL_RE.sub("[REDACTED_DB_URL]", cleaned)
    cleaned = _SECRET_KV_RE.sub(r"\1\2***", cleaned)
    cleaned = _BEARER_TOKEN_RE.sub("***", cleaned)
    return cleaned


def _json_safe(value: Any) -> Any:
    """Convert numpy, Path, and nested structures into plain JSON-serializable Python values."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        num = float(value)
        return num if np.isfinite(num) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


@dataclass(frozen=True)
class BaselineValidationState:
    """Cached VALIDATION predictions and binned sensitive metadata for one `(adapter, manifest)`."""

    dataset_id: str
    manifest_hash: str
    settings: DatasetSettings
    val_df: pd.DataFrame
    feature_cols: list[str]
    y_val: np.ndarray
    labels: list[object]
    base_pred: np.ndarray
    val_binned: dict[str, np.ndarray]
    overall_metrics: dict[str, float]
    per_group_metrics: dict[str, dict[str, float]]


@dataclass
class RepairRunState:
    """Per-run runner state holding baseline cache, attempt counter, and worker tracking."""

    baseline_cache: dict[tuple[Any, ...], BaselineValidationState] = field(default_factory=dict)
    attempts_used: int = 0
    steps_logged: int = 0
    last_worker_pid: int | None = None
    last_execution_mode: str | None = None
    last_startup_sec: float | None = None
    last_work_sec: float | None = None
    baseline_compute_count: int = 0


_INMEM_RUN_STATES: dict[tuple[Any, ...], RepairRunState] = {}


def clear_run_state(run_id: int | None = None) -> None:
    """Clear cached per-run state for `run_id` (or all cached runs when `run_id` is None)."""
    if run_id is None:
        _INMEM_RUN_STATES.clear()
        return
    stale = [key for key in _INMEM_RUN_STATES if len(key) >= 2 and key[1] == run_id]
    for key in stale:
        del _INMEM_RUN_STATES[key]


def _resolve_run_state(
    *,
    run_state: RepairRunState | None,
    run_id: int | None,
    repo: Repository | None,
) -> RepairRunState:
    if run_state is not None:
        return run_state
    if run_id is None:
        return RepairRunState()
    if repo is not None:
        bind = repo.session.get_bind()
        scope_key: tuple[Any, ...] = ("db", id(bind), run_id)
    else:
        scope_key = ("mem", run_id)
    if scope_key not in _INMEM_RUN_STATES:
        _INMEM_RUN_STATES[scope_key] = RepairRunState()
    return _INMEM_RUN_STATES[scope_key]


def _adapter_cache_key(adapter: ModelAdapter) -> tuple[str, str]:
    file_hash = adapter.metadata.file_hash
    identity = file_hash if file_hash else f"obj:{id(adapter)}"
    return adapter.family, identity


def _override_cache_key(overrides: dict[SplitName, Path]) -> tuple[tuple[str, str], ...]:
    items: list[tuple[str, str]] = []
    for split_name in sorted(overrides.keys(), key=lambda s: s.value):
        p = overrides[split_name]
        mtime = f"{p.stat().st_mtime_ns}" if p.exists() else "missing"
        items.append((split_name.value, f"{p}:{mtime}"))
    return tuple(items)


def _compute_baseline_validation_state(
    *,
    adapter: ModelAdapter,
    manifest: SplitManifest | PublicSplitManifest,
    settings: DatasetSettings,
    split_parquet_overrides: dict[SplitName, Path] | None,
    app_settings: AppSettings | None,
    seed: int,
    n_jobs: int | None,
    memory_limit_mb: int | None,
) -> BaselineValidationState:
    """Load public VALIDATION once and compute baseline predictions/metrics for caching."""
    if settings.task_type != TaskType.CLASSIFICATION:
        raise ValueError(f"Unsupported task_type '{settings.task_type}'; only classification is supported.")

    resolved_seed, _, _, max_rows = resolve_runtime_budget(
        app_settings=app_settings,
        seed=seed,
        n_jobs=n_jobs,
        memory_limit_mb=memory_limit_mb,
    )
    overrides = _validate_public_overrides(split_parquet_overrides)
    train_df, val_df, _ = load_repair_splits(
        manifest=manifest,
        settings=settings,
        split_parquet_overrides=overrides,
        max_rows=max_rows,
        seed=resolved_seed,
    )
    if val_df.empty:
        raise ValueError("VALIDATION split must be non-empty.")

    feature_cols = resolve_feature_columns(list(val_df.columns), adapter, settings)
    X_val = val_df[feature_cols]
    y_val = val_df[settings.target_column].to_numpy()
    labels = list(adapter.classes_)
    base_pred = adapter.classes_[np.argmax(adapter.predict_proba(X_val), axis=1)]

    n_bins = app_settings.detector_subgroup_n_bins if app_settings else 4
    max_groups = app_settings.detector_max_groups if app_settings else 20
    _, val_binned = _prepare_binned_sensitive_maps(
        train_df, val_df, settings.sensitive_columns, n_bins=n_bins
    )

    ov_acc, ov_f1, ov_rec = compute_classification_metrics(y_val, base_pred, labels)
    overall_metrics: dict[str, float] = {
        "accuracy": round(ov_acc, 6),
        "macro_f1": round(ov_f1, 6),
        "macro_recall": round(ov_rec, 6),
        "n_val_rows": float(len(y_val)),
    }

    grp_rows: list[tuple[float, str, np.ndarray]] = []
    for col in settings.sensitive_columns:
        arr = val_binned[col]
        valid = ~pd.isna(arr)
        for val in sorted(set(arr[valid].tolist()), key=str):
            g_mask = valid & (arr == val)
            if np.any(g_mask):
                g_acc = float(np.mean(y_val[g_mask] == base_pred[g_mask]))
                grp_rows.append((g_acc, f"{col}={val}", g_mask))
    grp_rows.sort(key=lambda item: (item[0], item[1]))

    per_group_metrics: dict[str, dict[str, float]] = {}
    for _, key, g_mask in grp_rows[:max_groups]:
        g_acc, g_f1, g_rec = compute_classification_metrics(y_val[g_mask], base_pred[g_mask], labels)
        per_group_metrics[key] = {
            "accuracy": round(g_acc, 6),
            "macro_f1": round(g_f1, 6),
            "macro_recall": round(g_rec, 6),
            "val_size": float(int(np.sum(g_mask))),
        }

    return BaselineValidationState(
        dataset_id=manifest.dataset_id,
        manifest_hash=manifest.content_hash,
        settings=settings,
        val_df=val_df,
        feature_cols=feature_cols,
        y_val=y_val,
        labels=labels,
        base_pred=base_pred,
        val_binned=val_binned,
        overall_metrics=overall_metrics,
        per_group_metrics=per_group_metrics,
    )


def _resolve_target_slice(
    *,
    baseline: BaselineValidationState,
    action: RepairAction,
    target_group: str | None,
    finding: Finding | None,
    diagnosis: Diagnosis | None,
    app_settings: AppSettings | None,
) -> tuple[str | None, np.ndarray | None]:
    """Determine optional subgroup target slice matching the failure context."""
    min_group_size = app_settings.detector_min_group_size if app_settings else 30

    if target_group and target_group.strip():
        resolved_key = target_group.strip()
        mask = _group_mask_from_key(resolved_key, baseline.val_df, baseline.val_binned)
        return (resolved_key, mask) if np.any(mask) else (None, None)

    if action.target_failure == FailureType.SUBGROUP_DROP and baseline.settings.sensitive_columns:
        try:
            resolved_key = _resolve_target_subgroup(
                target_group=target_group,
                finding=finding,
                diagnosis=diagnosis,
                settings=baseline.settings,
                val_df=baseline.val_df,
                val_binned=baseline.val_binned,
                val_correct=(baseline.y_val == baseline.base_pred),
                min_group_size=min_group_size,
            )
            mask = _group_mask_from_key(resolved_key, baseline.val_df, baseline.val_binned)
            if np.any(mask):
                return resolved_key, mask
        except Exception:
            return None, None

    noise_group = _extract_optional_subgroup_key(target_group, finding, diagnosis)
    if noise_group is None and finding is not None and finding.suspect_concentration_group:
        noise_group = finding.suspect_concentration_group
    if noise_group:
        try:
            mask = _group_mask_from_key(noise_group, baseline.val_df, baseline.val_binned)
            if np.any(mask):
                return noise_group, mask
        except Exception:
            return None, None

    if finding is not None and finding.affected_group:
        try:
            mask = _group_mask_from_key(finding.affected_group, baseline.val_df, baseline.val_binned)
            if np.any(mask):
                return finding.affected_group, mask
        except Exception:
            return None, None

    return None, None


def score_candidate_on_validation(
    candidate_adapter: ModelAdapter | None,
    baseline: BaselineValidationState,
    *,
    action: RepairAction,
    target_group: str | None = None,
    finding: Finding | None = None,
    diagnosis: Diagnosis | None = None,
    app_settings: AppSettings | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, float]], dict[str, Any]]:
    """Score baseline vs candidate uniformly on VALIDATION using one shared code path.

    Returns `(target_val_metrics, overall_val_metrics, per_group_val_metrics, baseline_summary)`.
    """
    y_val = baseline.y_val
    labels = baseline.labels
    base_pred = baseline.base_pred
    max_groups = app_settings.detector_max_groups if app_settings else 20

    target_key, target_mask = _resolve_target_slice(
        baseline=baseline,
        action=action,
        target_group=target_group,
        finding=finding,
        diagnosis=diagnosis,
        app_settings=app_settings,
    )

    base_ov_acc, base_ov_f1, base_ov_rec = (
        baseline.overall_metrics["accuracy"],
        baseline.overall_metrics["macro_f1"],
        baseline.overall_metrics["macro_recall"],
    )

    if target_mask is not None and target_key is not None:
        bt_acc, bt_f1, bt_rec = compute_classification_metrics(
            y_val[target_mask], base_pred[target_mask], labels
        )
        other_mask = ~target_mask
        base_other_acc = (
            float(np.mean(y_val[other_mask] == base_pred[other_mask]))
            if np.any(other_mask)
            else base_ov_acc
        )
        baseline_targeted: dict[str, float] = {
            "accuracy": round(bt_acc, 6),
            "macro_f1": round(bt_f1, 6),
            "macro_recall": round(bt_rec, 6),
            "val_size": float(int(np.sum(target_mask))),
        }
        baseline_overall: dict[str, float] = {
            **baseline.overall_metrics,
            "other_groups_accuracy": round(base_other_acc, 6),
        }
    else:
        bt_acc, bt_f1, bt_rec = base_ov_acc, base_ov_f1, base_ov_rec
        other_mask = np.ones(len(y_val), dtype=bool)
        base_other_acc = base_ov_acc
        baseline_targeted = {
            "accuracy": round(base_ov_acc, 6),
            "macro_f1": round(base_ov_f1, 6),
            "macro_recall": round(base_ov_rec, 6),
            "val_size": float(len(y_val)),
        }
        baseline_overall = {
            **baseline.overall_metrics,
            "other_groups_accuracy": round(base_ov_acc, 6),
        }

    # Build group mask inventory for per-group metrics cleanly
    grp_masks: list[tuple[float, str, np.ndarray]] = []
    for col in baseline.settings.sensitive_columns:
        arr = baseline.val_binned[col]
        valid = ~pd.isna(arr)
        for val in sorted(set(arr[valid].tolist()), key=str):
            g_mask = valid & (arr == val)
            if np.any(g_mask):
                g_b = float(np.mean(y_val[g_mask] == base_pred[g_mask]))
                grp_masks.append((g_b, f"{col}={val}", g_mask))
    grp_masks.sort(key=lambda item: (item[0], item[1]))
    kept_groups = grp_masks[:max_groups]
    if target_key is not None and target_mask is not None and target_key not in {k for _, k, _ in kept_groups}:
        kept_groups = [(bt_acc, target_key, target_mask), *kept_groups[: max(0, max_groups - 1)]]

    baseline_per_group: dict[str, dict[str, float]] = {}
    for _, key, g_mask in kept_groups:
        gb_acc, gb_f1, gb_rec = compute_classification_metrics(y_val[g_mask], base_pred[g_mask], labels)
        baseline_per_group[key] = {
            "accuracy": round(gb_acc, 6),
            "macro_f1": round(gb_f1, 6),
            "macro_recall": round(gb_rec, 6),
            "val_size": float(int(np.sum(g_mask))),
        }

    baseline_summary: dict[str, Any] = {
        "targeted": baseline_targeted,
        "overall": baseline_overall,
        "per_group": baseline_per_group,
    }

    if candidate_adapter is None:
        return {}, {}, {}, baseline_summary

    cand_cols = resolve_feature_columns(list(baseline.val_df.columns), candidate_adapter, baseline.settings)
    cand_pred = candidate_adapter.classes_[
        np.argmax(candidate_adapter.predict_proba(baseline.val_df[cand_cols]), axis=1)
    ]

    cand_ov_acc, cand_ov_f1, cand_ov_rec = compute_classification_metrics(y_val, cand_pred, labels)
    if target_mask is not None and target_key is not None:
        ct_acc, ct_f1, ct_rec = compute_classification_metrics(
            y_val[target_mask], cand_pred[target_mask], labels
        )
        cand_other_acc = (
            float(np.mean(y_val[other_mask] == cand_pred[other_mask]))
            if np.any(other_mask)
            else cand_ov_acc
        )
        t_size = float(int(np.sum(target_mask)))
    else:
        ct_acc, ct_f1, ct_rec = cand_ov_acc, cand_ov_f1, cand_ov_rec
        cand_other_acc = cand_ov_acc
        t_size = float(len(y_val))

    target_val_metrics: dict[str, float] = {
        "accuracy": round(ct_acc, 6),
        "macro_f1": round(ct_f1, 6),
        "macro_recall": round(ct_rec, 6),
        "baseline_accuracy": round(bt_acc, 6),
        "baseline_macro_f1": round(bt_f1, 6),
        "baseline_macro_recall": round(bt_rec, 6),
        "delta_accuracy": round(ct_acc - bt_acc, 6),
        "delta_macro_f1": round(ct_f1 - bt_f1, 6),
        "delta_macro_recall": round(ct_rec - bt_rec, 6),
        "val_size": t_size,
    }

    overall_val_metrics: dict[str, float] = {
        "accuracy": round(cand_ov_acc, 6),
        "macro_f1": round(cand_ov_f1, 6),
        "macro_recall": round(cand_ov_rec, 6),
        "baseline_accuracy": round(base_ov_acc, 6),
        "baseline_macro_f1": round(base_ov_f1, 6),
        "baseline_macro_recall": round(base_ov_rec, 6),
        "delta_accuracy": round(cand_ov_acc - base_ov_acc, 6),
        "delta_macro_f1": round(cand_ov_f1 - base_ov_f1, 6),
        "delta_macro_recall": round(cand_ov_rec - base_ov_rec, 6),
        "other_groups_accuracy": round(cand_other_acc, 6),
        "baseline_other_groups_accuracy": round(base_other_acc, 6),
        "delta_other_groups_accuracy": round(cand_other_acc - base_other_acc, 6),
        "n_val_rows": float(len(y_val)),
    }

    per_group_val_metrics: dict[str, dict[str, float]] = {}
    for _, key, g_mask in kept_groups:
        gb = baseline_per_group[key]
        gc_acc, gc_f1, gc_rec = compute_classification_metrics(y_val[g_mask], cand_pred[g_mask], labels)
        per_group_val_metrics[key] = {
            "accuracy": round(gc_acc, 6),
            "macro_f1": round(gc_f1, 6),
            "macro_recall": round(gc_rec, 6),
            "baseline_accuracy": gb["accuracy"],
            "baseline_macro_f1": gb["macro_f1"],
            "baseline_macro_recall": gb["macro_recall"],
            "delta_accuracy": round(gc_acc - gb["accuracy"], 6),
            "val_size": gb["val_size"],
        }

    return target_val_metrics, overall_val_metrics, per_group_val_metrics, baseline_summary


def _worker_execute_repair_entry(
    payload_path_str: str,
    output_path_str: str,
    ready_event: Any | None = None,
) -> None:
    """Spawned child-process entrypoint executing a single repair attempt cleanly."""
    payload_path = Path(payload_path_str)
    output_path = Path(output_path_str)
    try:
        payload: dict[str, Any] = pickle.loads(payload_path.read_bytes())
        if ready_event is not None:
            ready_event.set()
        repair: BaseRepair = payload["repair"]
        result = repair.apply(
            payload["adapter"],
            payload["manifest"],
            payload["settings"],
            diagnosis=payload["diagnosis"],
            finding=payload["finding"],
            target_group=payload["target_group"],
            parameters=payload["parameters"],
            split_parquet_overrides=payload["split_parquet_overrides"],
            app_settings=payload["app_settings"],
            work_dir=payload["work_dir"],
            seed=payload["seed"],
            n_jobs=payload["n_jobs"],
            memory_limit_mb=payload["memory_limit_mb"],
            timeout_sec=None,
        )
        out_obj: dict[str, Any] = {"kind": "result", "result": result}
    except MemoryError as exc:
        out_obj = {
            "kind": "memory_error",
            "exc_type": "MemoryError",
            "message": str(exc) or "MemoryError",
        }
    except Exception as exc:
        out_obj = {
            "kind": "exception",
            "exc_type": type(exc).__name__,
            "message": str(exc),
        }

    tmp_out = output_path.with_suffix(".tmp")
    tmp_out.write_bytes(pickle.dumps(out_obj, protocol=pickle.HIGHEST_PROTOCOL))
    tmp_out.replace(output_path)


def _run_subprocess_repair(
    *,
    repair: BaseRepair,
    action: RepairAction,
    adapter: ModelAdapter,
    manifest: SplitManifest | PublicSplitManifest,
    settings: DatasetSettings,
    diagnosis: Diagnosis | None,
    finding: Finding | None,
    target_group: str | None,
    split_parquet_overrides: dict[SplitName, Path] | None,
    app_settings: AppSettings | None,
    work_dir: Path | None,
    seed: int,
    n_jobs: int,
    memory_limit_mb: int,
    time_limit_sec: float,
    run_state: RepairRunState,
) -> RepairResult | None:
    """Run repair in an isolated spawned child process if payload is picklable.

    Returns `None` when arguments cannot be pickled so caller can fall back to cooperative
    in-process execution. Kills timed-out child processes cleanly with zero orphans.
    """
    payload = {
        "repair": repair,
        "adapter": adapter,
        "manifest": manifest,
        "settings": settings,
        "diagnosis": diagnosis,
        "finding": finding,
        "target_group": target_group,
        "parameters": dict(action.parameters),
        "split_parquet_overrides": split_parquet_overrides,
        "app_settings": app_settings,
        "work_dir": work_dir,
        "seed": seed,
        "n_jobs": n_jobs,
        "memory_limit_mb": memory_limit_mb,
    }
    try:
        payload_bytes = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        return None

    with tempfile.TemporaryDirectory(prefix="mm_repair_worker_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        payload_path = tmp_root / "payload.pkl"
        output_path = tmp_root / "output.pkl"
        payload_path.write_bytes(payload_bytes)

        ctx = multiprocessing.get_context("spawn")
        ready_event = ctx.Event()
        proc = ctx.Process(
            target=_worker_execute_repair_entry,
            args=(str(payload_path), str(output_path), ready_event),
            daemon=False,
        )
        t_work0 = time.perf_counter()
        try:
            t_spawn = time.perf_counter()
            proc.start()
            run_state.last_worker_pid = proc.pid

            # Startup handshake: wait until interpreter & modules are imported before starting timeout clock.
            startup_deadline = t_spawn + 60.0
            while not ready_event.wait(timeout=0.02):
                if not proc.is_alive() or time.perf_counter() >= startup_deadline:
                    break
            startup_sec = round(max(0.0, time.perf_counter() - t_spawn), 6)
            run_state.last_startup_sec = startup_sec

            if not ready_event.is_set():
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=1.0)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=2.0)
                    return RepairResult(
                        repair_name=action.repair_name,
                        candidate_adapter=None,
                        time_cost_sec=startup_sec,
                        what_changed="",
                        parameters={**dict(action.parameters), "worker_startup_sec": startup_sec},
                        status=RepairStatus.FAILED,
                        reason=(
                            f"timeout: worker startup handshake exceeded 60.0s "
                            f"(mode=subprocess, startup={startup_sec:.3f}s)."
                        ),
                    )
                return RepairResult(
                    repair_name=action.repair_name,
                    candidate_adapter=None,
                    time_cost_sec=startup_sec,
                    what_changed="",
                    parameters={**dict(action.parameters), "worker_startup_sec": startup_sec},
                    status=RepairStatus.FAILED,
                    reason=(
                        f"Worker process died during startup (exitcode={proc.exitcode}, mode=subprocess)."
                    ),
                )

            t_work0 = time.perf_counter()
            proc.join(timeout=time_limit_sec)

            work_sec = round(max(0.0, time.perf_counter() - t_work0), 6)
            run_state.last_work_sec = work_sec
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=2.0)
                work_sec = round(max(0.0, time.perf_counter() - t_work0), 6)
                run_state.last_work_sec = work_sec
                return RepairResult(
                    repair_name=action.repair_name,
                    candidate_adapter=None,
                    time_cost_sec=work_sec,
                    what_changed="",
                    parameters={
                        **dict(action.parameters),
                        "worker_startup_sec": startup_sec,
                        "repair_work_sec": work_sec,
                    },
                    status=RepairStatus.FAILED,
                    reason=(
                        f"timeout: repair '{action.repair_name}' exceeded {time_limit_sec:.3f}s "
                        f"hard wall-clock limit after startup (mode=subprocess)."
                    ),
                )

            if proc.exitcode != 0 or not output_path.exists():
                return RepairResult(
                    repair_name=action.repair_name,
                    candidate_adapter=None,
                    time_cost_sec=work_sec,
                    what_changed="",
                    parameters={
                        **dict(action.parameters),
                        "worker_startup_sec": startup_sec,
                        "repair_work_sec": work_sec,
                    },
                    status=RepairStatus.FAILED,
                    reason=(
                        f"Worker process died unexpectedly (exitcode={proc.exitcode}, mode=subprocess)."
                    ),
                )

            out_obj = pickle.loads(output_path.read_bytes())
        except Exception as exc:
            elapsed = round(max(0.0, time.perf_counter() - t_work0), 6)
            msg = redact_sensitive_text(str(exc), app_settings=app_settings)
            return RepairResult(
                repair_name=action.repair_name,
                candidate_adapter=None,
                time_cost_sec=elapsed,
                what_changed="",
                parameters=dict(action.parameters),
                status=RepairStatus.FAILED,
                reason=f"Worker execution error ({type(exc).__name__}): {msg}",
            )
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2.0)
            proc.close()

    kind = out_obj.get("kind")
    if kind == "result":
        res: RepairResult = out_obj["result"]
        return res.model_copy(
            update={
                "parameters": {
                    **res.parameters,
                    "worker_startup_sec": run_state.last_startup_sec,
                    "repair_work_sec": run_state.last_work_sec,
                }
            }
        )
    if kind == "memory_error":
        msg = redact_sensitive_text(str(out_obj.get("message", "MemoryError")), app_settings=app_settings)
        return RepairResult(
            repair_name=action.repair_name,
            candidate_adapter=None,
            time_cost_sec=round(max(0.0, time.perf_counter() - t_work0), 6),
            what_changed="",
            parameters={
                **dict(action.parameters),
                "worker_startup_sec": run_state.last_startup_sec,
                "repair_work_sec": run_state.last_work_sec,
            },
            status=RepairStatus.FAILED,
            reason=f"MemoryError in worker during '{action.repair_name}': {msg}",
        )
    exc_type = str(out_obj.get("exc_type", "Exception"))
    msg = redact_sensitive_text(str(out_obj.get("message", "")), app_settings=app_settings)
    return RepairResult(
        repair_name=action.repair_name,
        candidate_adapter=None,
        time_cost_sec=round(max(0.0, time.perf_counter() - t_work0), 6),
        what_changed="",
        parameters={
            **dict(action.parameters),
            "worker_startup_sec": run_state.last_startup_sec,
            "repair_work_sec": run_state.last_work_sec,
        },
        status=RepairStatus.FAILED,
        reason=f"Repair '{action.repair_name}' failed ({exc_type}): {msg}",
    )


def _run_cooperative_in_process(
    *,
    repair: BaseRepair,
    action: RepairAction,
    adapter: ModelAdapter,
    manifest: SplitManifest | PublicSplitManifest,
    settings: DatasetSettings,
    diagnosis: Diagnosis | None,
    finding: Finding | None,
    target_group: str | None,
    split_parquet_overrides: dict[SplitName, Path] | None,
    app_settings: AppSettings | None,
    work_dir: Path | None,
    seed: int,
    n_jobs: int,
    memory_limit_mb: int,
    time_limit_sec: float,
) -> RepairResult:
    """Execute repair in-process with cooperative deadline checking and exception safety."""
    t0 = time.perf_counter()
    try:
        result = repair.apply(
            adapter,
            manifest,
            settings,
            diagnosis=diagnosis,
            finding=finding,
            target_group=target_group,
            parameters=dict(action.parameters),
            split_parquet_overrides=split_parquet_overrides,
            app_settings=app_settings,
            work_dir=work_dir,
            seed=seed,
            n_jobs=n_jobs,
            memory_limit_mb=memory_limit_mb,
            timeout_sec=time_limit_sec,
        )
    except MemoryError as exc:
        elapsed = round(max(0.0, time.perf_counter() - t0), 6)
        msg = redact_sensitive_text(str(exc) or "MemoryError", app_settings=app_settings)
        return RepairResult(
            repair_name=action.repair_name,
            candidate_adapter=None,
            time_cost_sec=elapsed,
            what_changed="",
            parameters=dict(action.parameters),
            status=RepairStatus.FAILED,
            reason=f"MemoryError during '{action.repair_name}': {msg}",
        )
    except TimeoutError:
        elapsed = round(max(0.0, time.perf_counter() - t0), 6)
        return RepairResult(
            repair_name=action.repair_name,
            candidate_adapter=None,
            time_cost_sec=elapsed,
            what_changed="",
            parameters=dict(action.parameters),
            status=RepairStatus.FAILED,
            reason=(
                f"timeout: repair '{action.repair_name}' exceeded {time_limit_sec:.3f}s "
                f"(mode=cooperative_in_process)."
            ),
        )
    except Exception as exc:
        elapsed = round(max(0.0, time.perf_counter() - t0), 6)
        msg = redact_sensitive_text(str(exc), app_settings=app_settings)
        return RepairResult(
            repair_name=action.repair_name,
            candidate_adapter=None,
            time_cost_sec=elapsed,
            what_changed="",
            parameters=dict(action.parameters),
            status=RepairStatus.FAILED,
            reason=f"Repair '{action.repair_name}' failed ({type(exc).__name__}): {msg}",
        )

    elapsed = round(max(0.0, time.perf_counter() - t0), 6)
    if result.status == RepairStatus.FAILED and "timeout" in result.reason.lower():
        return result.model_copy(
            update={
                "time_cost_sec": elapsed,
                "reason": (
                    f"timeout: repair '{action.repair_name}' exceeded {time_limit_sec:.3f}s "
                    f"(mode=cooperative_in_process)."
                ),
            }
        )
    if elapsed > time_limit_sec and result.status == RepairStatus.OK:
        return RepairResult(
            repair_name=action.repair_name,
            candidate_adapter=None,
            time_cost_sec=elapsed,
            what_changed="",
            parameters=dict(action.parameters),
            status=RepairStatus.FAILED,
            reason=(
                f"timeout: repair '{action.repair_name}' exceeded {time_limit_sec:.3f}s "
                f"(mode=cooperative_in_process)."
            ),
        )
    return result


def _count_used_budget_attempts(
    *,
    run_id: int | None,
    repo: Repository | None,
    run_state: RepairRunState,
) -> int:
    if repo is not None and run_id is not None:
        steps = repo.list_steps(run_id)
        return sum(
            1
            for step in steps
            if step.event_type == RunEventType.REPAIR_ATTEMPT_RESULT.value
            and bool(step.payload_json.get("counted_toward_budget", True))
        )
    return run_state.attempts_used


def _next_step_index(
    *,
    explicit_step_index: int | None,
    run_id: int | None,
    repo: Repository | None,
    run_state: RepairRunState,
) -> int:
    if explicit_step_index is not None:
        return explicit_step_index
    if repo is not None and run_id is not None:
        existing = repo.list_steps(run_id)
        if existing:
            return max(s.seq_no for s in existing) + 1
        return 1
    run_state.steps_logged += 1
    return run_state.steps_logged


def _log_step_to_db(
    *,
    repo: Repository | None,
    run_id: int | None,
    step_index: int,
    attempt_number: int,
    action: RepairAction,
    result: RepairResult,
    baseline_summary: dict[str, Any],
    worker_mode: str,
    counted_toward_budget: bool,
    app_settings: AppSettings | None,
) -> None:
    if repo is None or run_id is None:
        return

    safe_what = redact_sensitive_text(result.what_changed, app_settings=app_settings)
    safe_reason = redact_sensitive_text(result.reason, app_settings=app_settings)
    status_line = f"{action.repair_name}: {result.status.value}"
    if safe_reason:
        status_line = f"{status_line} - {safe_reason}"
    status_line = status_line[:255]

    payload_json: dict[str, Any] = {
        "run_id": run_id,
        "step_index": step_index,
        "attempt_number": attempt_number,
        "repair_name": result.repair_name,
        "target_failure": action.target_failure.value,
        "required_model_level": action.required_model_level.value,
        "parameters": _json_safe(result.parameters),
        "status": result.status.value,
        "wall_time_sec": float(result.time_cost_sec),
        "baseline_metrics": _json_safe(baseline_summary),
        "candidate_metrics": _json_safe(
            {
                "targeted": result.target_val_metrics,
                "overall": result.overall_val_metrics,
                "per_group": result.per_group_val_metrics,
            }
        ),
        "target_val_metrics": _json_safe(result.target_val_metrics),
        "overall_val_metrics": _json_safe(result.overall_val_metrics),
        "per_group_val_metrics": _json_safe(result.per_group_val_metrics),
        "what_changed": safe_what,
        "failure_reason": safe_reason,
        "worker_mode": worker_mode,
        "counted_toward_budget": counted_toward_budget,
    }
    repo.append_step(
        run_id=run_id,
        seq_no=step_index,
        agent_name="Fixer",
        event_type=RunEventType.REPAIR_ATTEMPT_RESULT.value,
        status_text=status_line,
        payload_json=payload_json,
        duration_ms=round(result.time_cost_sec * 1000.0),
    )


def _log_step_to_mlflow(
    *,
    repo: Repository | None,
    run_id: int | None,
    mlflow_run_id: str | None,
    step_index: int,
    result: RepairResult,
    worker_mode: str,
    app_settings: AppSettings | None,
) -> None:
    """Best-effort MLflow logging only when an MLflow run is already active or attached."""
    try:
        import mlflow

        active_run = mlflow.active_run()
        target_mlflow_id = mlflow_run_id
        if target_mlflow_id is None and repo is not None and run_id is not None:
            run_rec = repo.get_run(run_id)
            if run_rec is not None:
                target_mlflow_id = run_rec.mlflow_run_id

        if active_run is None and not target_mlflow_id:
            return

        prefix = f"step_{step_index}_{result.repair_name}"
        metrics: dict[str, float] = {f"{prefix}_wall_sec": float(result.time_cost_sec)}
        if "accuracy" in result.overall_val_metrics:
            metrics[f"{prefix}_val_acc"] = float(result.overall_val_metrics["accuracy"])
        if "delta_accuracy" in result.overall_val_metrics:
            metrics[f"{prefix}_val_delta_acc"] = float(result.overall_val_metrics["delta_accuracy"])

        if active_run is not None:
            mlflow.log_metrics(metrics)
            mlflow.set_tag(f"{prefix}_status", result.status.value)
            mlflow.set_tag(f"{prefix}_mode", worker_mode)
            return

        if app_settings is not None:
            os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
            raw_uri = app_settings.mlflow_uri
            uri = raw_uri if "://" in raw_uri else Path(raw_uri).resolve().as_uri()
            mlflow.set_tracking_uri(uri)
            with mlflow.start_run(run_id=target_mlflow_id):
                mlflow.log_metrics(metrics)
                mlflow.set_tag(f"{prefix}_status", result.status.value)
                mlflow.set_tag(f"{prefix}_mode", worker_mode)
    except Exception as exc:
        logger.warning(
            "MLflow step logging failed cleanly: %s",
            redact_sensitive_text(str(exc), app_settings=app_settings),
        )


def execute_repair(
    action: RepairAction,
    adapter: ModelAdapter,
    manifest: SplitManifest | PublicSplitManifest,
    settings: DatasetSettings,
    run_id: int | None = None,
    repo: Repository | None = None,
    *,
    registry: RepairRegistry | None = None,
    diagnosis: Diagnosis | None = None,
    finding: Finding | None = None,
    target_group: str | None = None,
    split_parquet_overrides: dict[SplitName, Path] | None = None,
    app_settings: AppSettings | None = None,
    work_dir: Path | None = None,
    seed: int | None = None,
    n_jobs: int | None = None,
    memory_limit_mb: int | None = None,
    time_limit_sec: float | None = None,
    max_attempts: int | None = None,
    run_state: RepairRunState | None = None,
    step_index: int | None = None,
    prefer_subprocess: bool = True,
    repair_isolation: Literal["process", "inproc"] | None = None,
    mlflow_run_id: str | None = None,
) -> RepairResult:
    """Single pipeline entry point for running, timing, scoring, and logging a repair attempt.

    Never mutates `adapter` or original data files, never reads held-out evaluation splits,
    and never raises repair execution errors to callers.
    """
    t_total0 = time.perf_counter()
    resolved_registry = registry if registry is not None else DEFAULT_REGISTRY
    state = _resolve_run_state(run_state=run_state, run_id=run_id, repo=repo)
    resolved_seed, resolved_n_jobs, resolved_mem, _ = resolve_runtime_budget(
        app_settings=app_settings,
        seed=seed,
        n_jobs=n_jobs,
        memory_limit_mb=memory_limit_mb,
    )
    resolved_time_limit = (
        float(time_limit_sec)
        if time_limit_sec is not None
        else (app_settings.repair_time_limit_sec if app_settings is not None else 120.0)
    )
    resolved_isolation: Literal["process", "inproc"] = (
        repair_isolation
        if repair_isolation is not None
        else (
            "inproc"
            if not prefer_subprocess
            else (app_settings.repair_isolation if app_settings is not None else "process")
        )
    )
    resolved_max_attempts = (
        max_attempts
        if max_attempts is not None
        else (app_settings.repair_max_attempts if app_settings is not None else 10)
    )
    resolved_step_idx = _next_step_index(
        explicit_step_index=step_index,
        run_id=run_id,
        repo=repo,
        run_state=state,
    )
    used_attempts = _count_used_budget_attempts(run_id=run_id, repo=repo, run_state=state)
    attempt_num = used_attempts + 1

    # Helper to finalize, log DB + MLflow, and return RepairResult uniformly.
    def _finalize(
        result: RepairResult,
        baseline_summary: dict[str, Any],
        worker_mode: str,
        counted: bool,
    ) -> RepairResult:
        state.last_execution_mode = worker_mode
        if counted:
            state.attempts_used = attempt_num
        elapsed_total = round(max(0.0, time.perf_counter() - t_total0), 6)
        safe_reason = redact_sensitive_text(result.reason, app_settings=app_settings)
        safe_what = redact_sensitive_text(result.what_changed, app_settings=app_settings)
        params_out = {**result.parameters, "execution_mode": worker_mode}
        if safe_what and f"[mode={worker_mode}]" not in safe_what:
            safe_what = f"{safe_what} [mode={worker_mode}]"
        final_res = result.model_copy(
            update={
                "time_cost_sec": elapsed_total,
                "reason": safe_reason,
                "what_changed": safe_what,
                "parameters": params_out,
            }
        )
        _log_step_to_db(
            repo=repo,
            run_id=run_id,
            step_index=resolved_step_idx,
            attempt_number=attempt_num,
            action=action,
            result=final_res,
            baseline_summary=baseline_summary,
            worker_mode=worker_mode,
            counted_toward_budget=counted,
            app_settings=app_settings,
        )
        _log_step_to_mlflow(
            repo=repo,
            run_id=run_id,
            mlflow_run_id=mlflow_run_id,
            step_index=resolved_step_idx,
            result=final_res,
            worker_mode=worker_mode,
            app_settings=app_settings,
        )
        return final_res

    # 1. Enforce attempt budget before executing anything.
    if used_attempts >= resolved_max_attempts:
        skipped = RepairResult(
            repair_name=action.repair_name,
            candidate_adapter=None,
            time_cost_sec=0.0,
            what_changed="",
            parameters=dict(action.parameters),
            status=RepairStatus.SKIPPED,
            reason=f"attempt budget exhausted ({used_attempts}/{resolved_max_attempts} used).",
        )
        return _finalize(skipped, {}, "budget_guard", counted=False)

    # 2. Resolve repair from RepairRegistry and verify adapter compatibility.
    if action.repair_name not in resolved_registry:
        skipped = RepairResult(
            repair_name=action.repair_name,
            candidate_adapter=None,
            time_cost_sec=0.0,
            what_changed="",
            parameters=dict(action.parameters),
            status=RepairStatus.SKIPPED,
            reason=f"Unknown repair '{action.repair_name}': not registered in RepairRegistry.",
        )
        return _finalize(skipped, {}, "registry_guard", counted=True)

    repair = resolved_registry.get(action.repair_name)
    if (
        not repair.supports(adapter)
        or (
            action.required_model_level == AdapterLevel.REFITTABLE
            and adapter.capability_level == AdapterLevel.BLACK_BOX
        )
    ):
        skipped = RepairResult(
            repair_name=action.repair_name,
            candidate_adapter=None,
            time_cost_sec=0.0,
            what_changed="",
            parameters=dict(action.parameters),
            status=RepairStatus.SKIPPED,
            reason=(
                f"Unsupported repair '{action.repair_name}' for adapter '{adapter.family}' "
                f"(level={adapter.capability_level.value}, requires={repair.required_level.value})."
            ),
        )
        return _finalize(skipped, {}, "capability_guard", counted=True)

    # 3. Compute & cache baseline VALIDATION metrics once per (adapter, manifest) per run.
    try:
        overrides = _validate_public_overrides(split_parquet_overrides)
        cache_key = (
            _adapter_cache_key(adapter),
            manifest.content_hash,
            _override_cache_key(overrides),
        )
    except Exception as exc:
        failed = RepairResult(
            repair_name=action.repair_name,
            candidate_adapter=None,
            time_cost_sec=0.0,
            what_changed="",
            parameters=dict(action.parameters),
            status=RepairStatus.FAILED,
            reason=f"Invalid split overrides ({type(exc).__name__}): {exc}",
        )
        return _finalize(failed, {}, "precheck", counted=True)

    baseline_state = state.baseline_cache.get(cache_key)
    if baseline_state is None:
        try:
            baseline_state = _compute_baseline_validation_state(
                adapter=adapter,
                manifest=manifest,
                settings=settings,
                split_parquet_overrides=overrides,
                app_settings=app_settings,
                seed=resolved_seed,
                n_jobs=resolved_n_jobs,
                memory_limit_mb=resolved_mem,
            )
            state.baseline_cache[cache_key] = baseline_state
            state.baseline_compute_count += 1
        except MemoryError as exc:
            failed = RepairResult(
                repair_name=action.repair_name,
                candidate_adapter=None,
                time_cost_sec=0.0,
                what_changed="",
                parameters=dict(action.parameters),
                status=RepairStatus.FAILED,
                reason=f"MemoryError computing baseline VALIDATION metrics: {exc or 'MemoryError'}",
            )
            return _finalize(failed, {}, "baseline_eval", counted=True)
        except Exception as exc:
            failed = RepairResult(
                repair_name=action.repair_name,
                candidate_adapter=None,
                time_cost_sec=0.0,
                what_changed="",
                parameters=dict(action.parameters),
                status=RepairStatus.FAILED,
                reason=f"Baseline VALIDATION evaluation failed ({type(exc).__name__}): {exc}",
            )
            return _finalize(failed, {}, "baseline_eval", counted=True)

    # Baseline summary for DB logging even if attempt fails/skips during execution
    _, _, _, baseline_summary = score_candidate_on_validation(
        None,
        baseline_state,
        action=action,
        target_group=target_group,
        finding=finding,
        diagnosis=diagnosis,
        app_settings=app_settings,
    )

    # 4. Run the repair in spawned worker process (hard timeout) or cooperative in-process fallback.
    worker_mode = "cooperative_in_process"
    raw_result: RepairResult | None = None
    if resolved_isolation == "process":
        sub_res = _run_subprocess_repair(
            repair=repair,
            action=action,
            adapter=adapter,
            manifest=manifest,
            settings=settings,
            diagnosis=diagnosis,
            finding=finding,
            target_group=target_group,
            split_parquet_overrides=overrides,
            app_settings=app_settings,
            work_dir=work_dir,
            seed=resolved_seed,
            n_jobs=resolved_n_jobs,
            memory_limit_mb=resolved_mem,
            time_limit_sec=resolved_time_limit,
            run_state=state,
        )
        if sub_res is not None:
            raw_result = sub_res
            worker_mode = "subprocess"

    if raw_result is None:
        worker_mode = "cooperative_in_process"
        raw_result = _run_cooperative_in_process(
            repair=repair,
            action=action,
            adapter=adapter,
            manifest=manifest,
            settings=settings,
            diagnosis=diagnosis,
            finding=finding,
            target_group=target_group,
            split_parquet_overrides=overrides,
            app_settings=app_settings,
            work_dir=work_dir,
            seed=resolved_seed,
            n_jobs=resolved_n_jobs,
            memory_limit_mb=resolved_mem,
            time_limit_sec=resolved_time_limit,
        )

    # 5. Score candidate uniformly through shared VALIDATION scoring code.
    if raw_result.status == RepairStatus.OK and raw_result.candidate_adapter is not None:
        try:
            target_m, overall_m, per_group_m, baseline_summary = score_candidate_on_validation(
                raw_result.candidate_adapter,
                baseline_state,
                action=action,
                target_group=target_group,
                finding=finding,
                diagnosis=diagnosis,
                app_settings=app_settings,
            )
            scored_result = raw_result.model_copy(
                update={
                    "target_val_metrics": target_m,
                    "overall_val_metrics": overall_m,
                    "per_group_val_metrics": per_group_m,
                }
            )
        except MemoryError as exc:
            scored_result = RepairResult(
                repair_name=action.repair_name,
                candidate_adapter=None,
                time_cost_sec=raw_result.time_cost_sec,
                what_changed="",
                parameters=dict(raw_result.parameters),
                status=RepairStatus.FAILED,
                reason=f"MemoryError scoring candidate on VALIDATION: {exc or 'MemoryError'}",
            )
        except Exception as exc:
            scored_result = RepairResult(
                repair_name=action.repair_name,
                candidate_adapter=None,
                time_cost_sec=raw_result.time_cost_sec,
                what_changed="",
                parameters=dict(raw_result.parameters),
                status=RepairStatus.FAILED,
                reason=f"Candidate VALIDATION scoring failed ({type(exc).__name__}): {exc}",
            )
    else:
        scored_result = raw_result.model_copy(
            update={
                "target_val_metrics": {},
                "overall_val_metrics": {},
                "per_group_val_metrics": {},
            }
        )

    return _finalize(scored_result, baseline_summary, worker_mode, counted=True)
