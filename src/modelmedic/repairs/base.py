"""Abstract repair interface, safe execution wrapper, and TRAIN/VALIDATION data helpers.

Why isolation rules apply here:
    Repairs fit only on TRAIN data and score candidate clones strictly on VALIDATION
    via `PublicSplitManifest`. Held-out evaluation splits are never loaded, inspected,
    or referenced, and neither the original `ModelAdapter` nor original data files
    are ever modified in place.
"""

from __future__ import annotations

import inspect
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import Pipeline

from modelmedic.adapters.base import ModelAdapter
from modelmedic.data.io import ROW_ID_COL
from modelmedic.data.sampler import sample_split
from modelmedic.data.settings_loader import AppSettings
from modelmedic.data.splits import to_public_manifest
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
    SplitManifest,
    SplitName,
)


class BaseRepair(ABC):
    """Abstract base class for every ModelMedic repair strategy."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique registry identifier for this repair."""

    @property
    @abstractmethod
    def targets(self) -> tuple[FailureType, ...]:
        """Failure types this repair is designed to address."""

    @property
    @abstractmethod
    def required_level(self) -> AdapterLevel:
        """Minimum adapter capability level (`REFITTABLE` or `BLACK_BOX`)."""

    @property
    @abstractmethod
    def parameters(self) -> dict[str, dict[str, Any]]:
        """Parameter schema mapping names to default values, types, and valid ranges/choices."""

    def supports(self, adapter: ModelAdapter) -> bool:
        """Return True if `adapter` satisfies `required_level` (and any family capability)."""
        if self.required_level == AdapterLevel.BLACK_BOX:
            return True
        return adapter.capability_level == AdapterLevel.REFITTABLE

    def default_parameters(self) -> dict[str, Any]:
        """Return a fresh dict populated with parameter default values."""
        return {k: spec["default"] for k, spec in self.parameters.items()}

    def resolve_parameters(self, params: dict[str, Any] | None) -> dict[str, Any]:
        """Merge user `params` with defaults and validate types, bounds, and choices."""
        resolved = self.default_parameters()
        if not params:
            return resolved

        unknown = set(params.keys()) - set(self.parameters.keys())
        if unknown:
            raise ValueError(
                f"Unknown parameter(s) for '{self.name}': {sorted(unknown)}. "
                f"Allowed: {sorted(self.parameters.keys())}."
            )

        for key, raw_val in params.items():
            spec = self.parameters[key]
            expected_type = spec.get("type")
            val = raw_val
            if expected_type is float and isinstance(val, (int, float)) and not isinstance(val, bool):
                val = float(val)
            elif expected_type is int and isinstance(val, (int, np.integer)) and not isinstance(val, bool):
                val = int(val)
            elif expected_type is not None and not isinstance(val, expected_type):
                raise ValueError(
                    f"Parameter '{key}' for '{self.name}' expects {expected_type.__name__}, "
                    f"got {type(val).__name__}."
                )

            if "choices" in spec and val not in spec["choices"]:
                raise ValueError(
                    f"Parameter '{key}' for '{self.name}' must be one of {spec['choices']}, got {val!r}."
                )
            if "min" in spec and val < spec["min"]:
                raise ValueError(
                    f"Parameter '{key}' for '{self.name}' must be >= {spec['min']}, got {val!r}."
                )
            if "max" in spec and val > spec["max"]:
                raise ValueError(
                    f"Parameter '{key}' for '{self.name}' must be <= {spec['max']}, got {val!r}."
                )
            resolved[key] = val
        return resolved

    def to_action(
        self,
        target_failure: FailureType,
        parameters: dict[str, Any] | None = None,
    ) -> RepairAction:
        """Build a typed `RepairAction` contract for this repair."""
        resolved = self.resolve_parameters(parameters)
        return RepairAction(
            repair_name=self.name,
            parameters=resolved,
            target_failure=target_failure,
            required_model_level=self.required_level,
        )

    def apply(
        self,
        adapter: ModelAdapter,
        manifest: SplitManifest | PublicSplitManifest,
        settings: DatasetSettings,
        *,
        diagnosis: Diagnosis | None = None,
        finding: Finding | None = None,
        target_group: str | None = None,
        parameters: dict[str, Any] | None = None,
        split_parquet_overrides: dict[SplitName, Path] | None = None,
        app_settings: AppSettings | None = None,
        work_dir: Path | None = None,
        seed: int | None = None,
        n_jobs: int | None = None,
        memory_limit_mb: int | None = None,
        timeout_sec: float | None = None,
    ) -> RepairResult:
        """Safely execute this repair without modifying `adapter` or data files.

        Never raises an exception to the caller: capability mismatches, invalid
        parameters, timeouts, OOM errors, or fitting failures return a
        `RepairResult` with `status=RepairStatus.FAILED` and an explanatory `reason`.
        """
        t0 = time.perf_counter()
        resolved_params = self.default_parameters()
        try:
            resolved_params = self.resolve_parameters(parameters)
            if not self.supports(adapter):
                return RepairResult(
                    repair_name=self.name,
                    candidate_adapter=None,
                    time_cost_sec=round(max(0.0, time.perf_counter() - t0), 6),
                    what_changed="",
                    parameters=resolved_params,
                    status=RepairStatus.FAILED,
                    reason=(
                        f"Adapter '{adapter.family}' (level={adapter.capability_level.value}) "
                        f"does not support '{self.name}' (requires {self.required_level.value})."
                    ),
                )

            if timeout_sec is not None:
                if timeout_sec <= 0.0:
                    raise TimeoutError(f"Repair timeout budget ({timeout_sec}s) already exhausted.")
                pool = ThreadPoolExecutor(max_workers=1)
                fut = pool.submit(
                    self._apply_impl,
                    adapter,
                    manifest,
                    settings,
                    diagnosis=diagnosis,
                    finding=finding,
                    target_group=target_group,
                    parameters=resolved_params,
                    split_parquet_overrides=split_parquet_overrides,
                    app_settings=app_settings,
                    work_dir=work_dir,
                    seed=seed,
                    n_jobs=n_jobs,
                    memory_limit_mb=memory_limit_mb,
                )
                try:
                    result = fut.result(timeout=timeout_sec)
                except FuturesTimeoutError:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise TimeoutError(
                        f"Repair '{self.name}' exceeded timeout of {timeout_sec:.3f}s."
                    ) from None
                pool.shutdown(wait=True)
                elapsed = time.perf_counter() - t0
                if elapsed > timeout_sec:
                    raise TimeoutError(
                        f"Repair '{self.name}' exceeded timeout of {timeout_sec:.3f}s ({elapsed:.3f}s)."
                    )
                return result

            return self._apply_impl(
                adapter,
                manifest,
                settings,
                diagnosis=diagnosis,
                finding=finding,
                target_group=target_group,
                parameters=resolved_params,
                split_parquet_overrides=split_parquet_overrides,
                app_settings=app_settings,
                work_dir=work_dir,
                seed=seed,
                n_jobs=n_jobs,
                memory_limit_mb=memory_limit_mb,
            )
        except MemoryError as exc:
            return RepairResult(
                repair_name=self.name,
                candidate_adapter=None,
                time_cost_sec=round(max(0.0, time.perf_counter() - t0), 6),
                what_changed="",
                parameters=resolved_params,
                status=RepairStatus.FAILED,
                reason=f"Out of memory (MemoryError) during '{self.name}': {exc or 'MemoryError'}",
            )
        except Exception as exc:
            return RepairResult(
                repair_name=self.name,
                candidate_adapter=None,
                time_cost_sec=round(max(0.0, time.perf_counter() - t0), 6),
                what_changed="",
                parameters=resolved_params,
                status=RepairStatus.FAILED,
                reason=f"Repair '{self.name}' failed safely ({type(exc).__name__}): {exc}",
            )

    @abstractmethod
    def _apply_impl(
        self,
        adapter: ModelAdapter,
        manifest: SplitManifest | PublicSplitManifest,
        settings: DatasetSettings,
        *,
        diagnosis: Diagnosis | None,
        finding: Finding | None,
        target_group: str | None,
        parameters: dict[str, Any],
        split_parquet_overrides: dict[SplitName, Path] | None,
        app_settings: AppSettings | None,
        work_dir: Path | None,
        seed: int | None,
        n_jobs: int | None,
        memory_limit_mb: int | None,
    ) -> RepairResult:
        """Concrete repair execution logic called by `apply()`."""


def resolve_runtime_budget(
    app_settings: AppSettings | None,
    seed: int | None,
    n_jobs: int | None,
    memory_limit_mb: int | None,
) -> tuple[int, int, int, int]:
    """Resolve `(seed, n_jobs, memory_limit_mb, max_rows)` from overrides or `AppSettings`."""
    resolved_seed = seed if seed is not None else (app_settings.random_seed if app_settings else 42)
    resolved_n_jobs = (
        n_jobs
        if n_jobs is not None
        else (app_settings.n_jobs if app_settings else max(1, (os.cpu_count() or 2) - 1))
    )
    resolved_mem = (
        memory_limit_mb
        if memory_limit_mb is not None
        else (app_settings.memory_limit_mb if app_settings else 1500)
    )
    if resolved_n_jobs <= 0:
        raise ValueError(f"n_jobs must be positive, got {resolved_n_jobs}.")
    if resolved_mem <= 0:
        raise ValueError(f"memory_limit_mb must be positive, got {resolved_mem}.")

    setting_rows = app_settings.repair_sample_rows if app_settings else 50_000
    mem_capped_rows = max(5_000, resolved_mem * 100)
    max_rows = min(setting_rows, mem_capped_rows)
    return resolved_seed, resolved_n_jobs, resolved_mem, max_rows


def _validate_public_overrides(overrides: dict[SplitName, Path] | None) -> dict[SplitName, Path]:
    if not overrides:
        return {}
    forbidden = set(overrides.keys()) - {SplitName.TRAIN, SplitName.VALIDATION}
    if forbidden:
        raise ValueError(
            f"Repairs may only override TRAIN or VALIDATION splits, got {sorted(forbidden)}."
        )
    return overrides


def _load_single_public_split(
    manifest: SplitManifest | PublicSplitManifest,
    split_name: SplitName,
    overrides: dict[SplitName, Path],
    stratify_col: str | None,
    max_rows: int,
    seed: int,
) -> tuple[pd.DataFrame, bool]:
    """Load TRAIN or VALIDATION only using `PublicSplitManifest` and `data.sampler` on big splits."""
    if split_name not in {SplitName.TRAIN, SplitName.VALIDATION}:
        raise ValueError(f"Repairs may only read TRAIN or VALIDATION, got {split_name}.")

    if isinstance(manifest, SplitManifest) and split_name not in overrides:
        idx_rows = int(
            pl.scan_parquet(manifest.index_path_for(split_name)).select(pl.len()).collect().item()
        )
        if idx_rows > max_rows:
            pd_df = sample_split(
                manifest=manifest,
                split_name=split_name,
                max_rows=max_rows,
                stratify_col=stratify_col,
                seed=seed,
            )
            if ROW_ID_COL in pd_df.columns:
                pd_df = pd_df.sort_values(ROW_ID_COL).reset_index(drop=True)
            return pd_df, True

    pub = to_public_manifest(manifest) if isinstance(manifest, SplitManifest) else manifest
    if split_name in overrides:
        lf = pl.scan_parquet(overrides[split_name])
    else:
        idx_path = pub.train_idx_path if split_name == SplitName.TRAIN else pub.val_idx_path
        idx_lf = pl.scan_parquet(idx_path).select(ROW_ID_COL)
        lf = pl.scan_parquet(pub.parquet_path).join(idx_lf, on=ROW_ID_COL, how="inner")

    df_pl = lf.sort(ROW_ID_COL).collect(engine="streaming") if ROW_ID_COL in lf.collect_schema().names() else lf.collect(engine="streaming")
    used_sampling = False
    if df_pl.height > max_rows:
        used_sampling = True
        rng = np.random.default_rng(seed)
        idx_sel = rng.choice(df_pl.height, size=max_rows, replace=False)
        idx_sel.sort()
        df_pl = df_pl[idx_sel.tolist()]

    return df_pl.to_pandas(), used_sampling


def load_repair_splits(
    manifest: SplitManifest | PublicSplitManifest,
    settings: DatasetSettings,
    split_parquet_overrides: dict[SplitName, Path] | None,
    max_rows: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Load `(train_df, val_df, used_sampling)` strictly from TRAIN and VALIDATION."""
    overrides = _validate_public_overrides(split_parquet_overrides)
    strat_col = settings.sensitive_columns[0] if settings.sensitive_columns else None
    train_df, tr_sampled = _load_single_public_split(
        manifest=manifest,
        split_name=SplitName.TRAIN,
        overrides=overrides,
        stratify_col=strat_col,
        max_rows=max_rows,
        seed=seed,
    )
    val_df, va_sampled = _load_single_public_split(
        manifest=manifest,
        split_name=SplitName.VALIDATION,
        overrides=overrides,
        stratify_col=strat_col,
        max_rows=max_rows,
        seed=seed + 1,
    )
    return train_df, val_df, (tr_sampled or va_sampled)


def resolve_feature_columns(
    schema_cols: Sequence[str],
    adapter: ModelAdapter,
    settings: DatasetSettings,
) -> list[str]:
    """Resolve ordered feature column names matching `adapter` inputs."""
    if adapter.feature_names is not None:
        return list(adapter.feature_names)
    excluded = {ROW_ID_COL, settings.target_column}
    if settings.id_column:
        excluded.add(settings.id_column)
    cols = [c for c in schema_cols if c not in excluded]
    if len(cols) != adapter.n_features:
        no_sens = [c for c in cols if c not in set(settings.sensitive_columns)]
        if len(no_sens) == adapter.n_features:
            return no_sens
    return cols


def configure_cloned_adapter(unfitted: ModelAdapter, seed: int, n_jobs: int) -> None:
    """Apply `seed` and `n_jobs` to an already-cloned unfitted adapter without mutating the original."""
    raw_model = getattr(unfitted, "_model", None)
    if raw_model is None:
        return

    if isinstance(raw_model, Pipeline):
        for step_name, est in raw_model.steps:
            if est is None:
                continue
            _apply_estimator_runtime_params(raw_model, f"{step_name}__", est, seed=seed, n_jobs=n_jobs)
        return

    _apply_estimator_runtime_params(raw_model, "", raw_model, seed=seed, n_jobs=n_jobs)


def _apply_estimator_runtime_params(
    container: Any,
    prefix: str,
    estimator: Any,
    *,
    seed: int,
    n_jobs: int,
) -> None:
    if hasattr(estimator, "set_params") and type(estimator).__name__ == "CatBoostClassifier":
        estimator.set_params(random_seed=seed, thread_count=n_jobs)
        return

    if isinstance(estimator, BaseEstimator) or hasattr(estimator, "get_params"):
        try:
            params = estimator.get_params(deep=False)
        except Exception:
            return
        updates: dict[str, Any] = {}
        if "random_state" in params:
            updates[f"{prefix}random_state"] = seed
        if "random_seed" in params:
            updates[f"{prefix}random_seed"] = seed
        # LogisticRegression warns on non-None n_jobs in scikit-learn >= 1.8.
        if "n_jobs" in params and not isinstance(estimator, LogisticRegression):
            updates[f"{prefix}n_jobs"] = n_jobs
        if updates:
            container.set_params(**updates)


def supports_sample_weight(adapter: ModelAdapter) -> tuple[bool, str]:
    """Verify whether the underlying model accepts `sample_weight` in `.fit()`."""
    raw_model = getattr(adapter, "_model", None)
    if raw_model is None:
        return True, ""

    target_est = raw_model.steps[-1][1] if isinstance(raw_model, Pipeline) else raw_model
    try:
        sig_params = inspect.signature(target_est.fit).parameters
    except (TypeError, ValueError):
        return True, ""

    accepts = "sample_weight" in sig_params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
    )
    if not accepts:
        return (
            False,
            f"Final estimator '{type(target_est).__name__}' does not accept `sample_weight` in fit().",
        )
    return True, ""


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    all_labels: Sequence[object],
) -> tuple[float, float, float]:
    """Return `(accuracy, macro_f1, macro_recall)` for a slice."""
    if len(y_true) == 0:
        return 0.0, 0.0, 0.0
    acc = float(np.mean(y_true == y_pred))
    present = [lbl for lbl in all_labels if np.any(y_true == lbl) or np.any(y_pred == lbl)]
    if not present:
        return acc, 0.0, 0.0
    macro_f1 = float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, labels=present, average="macro", zero_division=0))
    return acc, macro_f1, macro_rec
