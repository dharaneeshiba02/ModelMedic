"""Baseline trainer: LogisticRegression and HistGradientBoostingClassifier on TRAIN -> VALIDATION.

Never touches VAULT or TEST splits; uses PublicSplitManifest and data/sampler.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import polars as pl
from pydantic import BaseModel, ConfigDict
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modelmedic.data.io import ROW_ID_COL
from modelmedic.data.sampler import sample_split
from modelmedic.data.splits import to_public_manifest
from modelmedic.types import DatasetSettings, SplitManifest, SplitName, TaskType


class BaselineModelResult(BaseModel):
    """Typed metrics and artifact locations for a single baseline model."""

    model_config = ConfigDict(frozen=True)

    model_name: str
    model_path: Path
    mlflow_run_id: str
    accuracy: float
    macro_f1: float
    per_class_recall: dict[str, float]
    n_train_rows: int
    n_val_rows: int


class BaselineSuiteResult(BaseModel):
    """Combined typed result for all baseline models trained in a run."""

    model_config = ConfigDict(frozen=True)

    models: dict[str, BaselineModelResult]
    seed: int
    n_jobs: int


def _load_split_df(
    manifest: SplitManifest,
    split_name: SplitName,
    settings: DatasetSettings,
    max_rows: int,
    seed: int,
    override_path: Path | None,
) -> pd.DataFrame:
    """Load TRAIN or VALIDATION via override Parquet or data.sampler (never VAULT/TEST)."""
    if split_name not in {SplitName.TRAIN, SplitName.VALIDATION}:
        raise ValueError(f"Baseline trainer may only read TRAIN or VALIDATION, got {split_name}.")

    strat_col = settings.sensitive_columns[0] if settings.sensitive_columns else None
    if override_path is not None:
        df = pl.read_parquet(override_path).sort(ROW_ID_COL).to_pandas()
        if len(df) > max_rows:
            df = df.sample(n=max_rows, random_state=seed).sort_values(ROW_ID_COL)
        return df

    # Ensure public manifest view is valid before sampling
    _ = to_public_manifest(manifest)
    return sample_split(
        manifest=manifest,
        split_name=split_name,
        max_rows=max_rows,
        stratify_col=strat_col,
        seed=seed,
    )


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _feature_columns(df: pd.DataFrame, settings: DatasetSettings) -> list[str]:
    excluded = {ROW_ID_COL, settings.target_column}
    if settings.id_column:
        excluded.add(settings.id_column)
    return [c for c in df.columns if c not in excluded]


def _mlflow_tracking_uri(mlflow_uri: str | Path) -> str:
    text = str(mlflow_uri)
    if "://" in text:
        return text
    return Path(text).resolve().as_uri()


def train_baseline(
    manifest: SplitManifest,
    settings: DatasetSettings,
    out_dir: Path,
    mlflow_uri: str | Path = "./mlruns",
    split_parquet_overrides: dict[SplitName, Path] | None = None,
    seed: int = 42,
    n_jobs: int | None = None,
    memory_limit_mb: int = 1500,
    experiment_name: str = "modelmedic-baseline",
) -> BaselineSuiteResult:
    """Train LogisticRegression and HistGradientBoostingClassifier on TRAIN and eval on VALIDATION.

    Logs parameters, accuracy, macro-F1, per-class recall, and saved joblib model to a local
    MLflow file store. Never reads VAULT or TEST.
    """
    if settings.task_type != TaskType.CLASSIFICATION:
        raise ValueError("Baseline trainer only supports classification in Milestone 1.")

    resolved_n_jobs = n_jobs if n_jobs is not None else max(1, (os.cpu_count() or 2) - 1)
    # Cap training/validation sample rows conservatively based on configured memory_limit_mb
    max_rows = min(200_000, max(5_000, memory_limit_mb * 100))
    overrides = split_parquet_overrides or {}

    train_df = _load_split_df(
        manifest, SplitName.TRAIN, settings, max_rows, seed, overrides.get(SplitName.TRAIN)
    )
    val_df = _load_split_df(
        manifest, SplitName.VALIDATION, settings, max_rows, seed, overrides.get(SplitName.VALIDATION)
    )

    feat_cols = _feature_columns(train_df, settings)
    X_train, y_train = train_df[feat_cols], train_df[settings.target_column].to_numpy()
    X_val, y_val = val_df[feat_cols], val_df[settings.target_column].to_numpy()

    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(_mlflow_tracking_uri(mlflow_uri))
    mlflow.set_experiment(experiment_name)

    estimators: dict[str, Any] = {
        "logistic_regression": LogisticRegression(
            max_iter=500, random_state=seed, n_jobs=resolved_n_jobs
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=100, random_state=seed
        ),
    }

    results: dict[str, BaselineModelResult] = {}
    labels = sorted(np.unique(y_train).tolist(), key=str)

    for name, est in estimators.items():
        pipe = Pipeline([("pre", _build_preprocessor(X_train)), ("clf", est)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_val)

        acc = float(accuracy_score(y_val, y_pred))
        macro_f1 = float(f1_score(y_val, y_pred, average="macro", zero_division=0))
        recalls_arr = recall_score(y_val, y_pred, labels=labels, average=None, zero_division=0)
        per_class_recall = {str(lbl): float(rec) for lbl, rec in zip(labels, recalls_arr, strict=True)}

        model_path = out_dir / f"{name}.joblib"
        joblib.dump(pipe, model_path)

        with mlflow.start_run(run_name=f"baseline_{name}") as run:
            mlflow.log_params(
                {
                    "model_name": name,
                    "seed": seed,
                    "n_jobs": resolved_n_jobs,
                    "n_train_rows": len(X_train),
                    "n_val_rows": len(X_val),
                }
            )
            mlflow.log_metrics(
                {
                    "val_accuracy": acc,
                    "val_macro_f1": macro_f1,
                    **{f"val_recall_{k}": v for k, v in per_class_recall.items()},
                }
            )
            mlflow.log_artifact(str(model_path))
            run_id = run.info.run_id

        results[name] = BaselineModelResult(
            model_name=name,
            model_path=model_path,
            mlflow_run_id=run_id,
            accuracy=acc,
            macro_f1=macro_f1,
            per_class_recall=per_class_recall,
            n_train_rows=len(X_train),
            n_val_rows=len(X_val),
        )

    return BaselineSuiteResult(models=results, seed=seed, n_jobs=resolved_n_jobs)
