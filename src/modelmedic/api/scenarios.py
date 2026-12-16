"""Built-in synthetic demo scenarios for M3 API runs (no upload required)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from modelmedic.adapters.base import ModelAdapter
from modelmedic.adapters.sklearn_adapter import SklearnAdapter
from modelmedic.data.splits import ROW_ID_COL, SplitManifest, SplitName, create_four_way_split
from modelmedic.injectors.data_shift import inject_data_shift_tilt
from modelmedic.injectors.noisy_labels import inject_noisy_labels
from modelmedic.injectors.subgroup_drop import inject_subgroup_drop
from modelmedic.types import AdapterLevel, DatasetSettings, ModelMetadata


@dataclass(frozen=True)
class DemoScenarioSpec:
    """Metadata describing a built-in synthetic demo scenario."""

    scenario_id: str
    title: str
    failure_family: str
    model_family: str
    severity: float
    n_rows: int
    description: str


DEMO_SCENARIOS: dict[str, DemoScenarioSpec] = {
    "demo_noisy_labels": DemoScenarioSpec(
        scenario_id="demo_noisy_labels",
        title="Noisy Labels (25% uniform)",
        failure_family="noisy_labels",
        model_family="logreg",
        severity=0.25,
        n_rows=360,
        description="Small (360-row) synthetic binary classification with 25% uniform label noise on TRAIN.",
    ),
    "demo_subgroup_drop": DemoScenarioSpec(
        scenario_id="demo_subgroup_drop",
        title="Subgroup Drop (grp=B flip 0.35)",
        failure_family="subgroup_drop",
        model_family="hist_gbm",
        severity=0.35,
        n_rows=360,
        description="Small (360-row) synthetic binary classification with localized subgroup=B label corruption.",
    ),
    "demo_data_shift": DemoScenarioSpec(
        scenario_id="demo_data_shift",
        title="Covariate Shift (tilt 0.50)",
        failure_family="data_shift",
        model_family="logreg",
        severity=0.50,
        n_rows=360,
        description="Small (360-row) synthetic binary classification with covariate tilt shift on VALIDATION.",
    ),
    "demo_clean_control": DemoScenarioSpec(
        scenario_id="demo_clean_control",
        title="Clean Control (no failure)",
        failure_family="clean",
        model_family="logreg",
        severity=0.0,
        n_rows=360,
        description="Small (360-row) clean synthetic control dataset with zero injected failures.",
    ),
    "demo_noisy_labels_large": DemoScenarioSpec(
        scenario_id="demo_noisy_labels_large",
        title="Noisy Labels — Large (30% uniform, 4,000 rows)",
        failure_family="noisy_labels",
        model_family="logreg",
        severity=0.30,
        n_rows=4000,
        description="Large (4,000-row, ~800-row holdout) binary classification with 30% uniform label noise on TRAIN for powered verification.",
    ),
    "demo_subgroup_drop_large": DemoScenarioSpec(
        scenario_id="demo_subgroup_drop_large",
        title="Subgroup Drop — Large (grp=B flip 0.35, 4,000 rows)",
        failure_family="subgroup_drop",
        model_family="hist_gbm",
        severity=0.35,
        n_rows=4000,
        description="Large (4,000-row, ~400-row holdout per group) binary classification with localized subgroup=B label corruption.",
    ),
    "demo_data_shift_large": DemoScenarioSpec(
        scenario_id="demo_data_shift_large",
        title="Covariate Shift — Large (tilt 0.60, 4,000 rows)",
        failure_family="data_shift",
        model_family="logreg",
        severity=0.60,
        n_rows=4000,
        description="Large (4,000-row, ~800-row holdout) binary classification with covariate tilt shift on VALIDATION.",
    ),
}


def list_demo_scenarios() -> list[DemoScenarioSpec]:
    """Return built-in demo scenarios in deterministic order."""
    return list(DEMO_SCENARIOS.values())


def prepare_demo_scenario(
    scenario_id: str,
    work_dir: Path,
    *,
    seed: int = 42,
    ledger_dir: Path | None = None,
) -> tuple[ModelAdapter, SplitManifest, DatasetSettings, dict[SplitName, Path], DemoScenarioSpec]:
    """Build synthetic dataset, 4-way split, optional failure injection, and baseline adapter."""
    if scenario_id not in DEMO_SCENARIOS:
        raise KeyError(f"Unknown demo scenario_id: {scenario_id!r}")
    spec = DEMO_SCENARIOS[scenario_id]
    sc_dir = work_dir / f"{scenario_id}_s{seed}"
    sc_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    n = spec.n_rows
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    grp = np.where(np.arange(n) % 2 == 0, "A", "B")
    if spec.failure_family == "subgroup_drop":
        signal = np.where(grp == "B", x1 - 0.8 * x2, x1 + 0.8 * x2)
    else:
        signal = x1 + 0.6 * x2
    y = (signal > 0.0).astype(int)

    df = pd.DataFrame({
        ROW_ID_COL: np.arange(n, dtype=np.int64),
        "x1": x1,
        "x2": x2,
        "grp": grp,
        "target": y,
    })
    pq_path = sc_dir / "dataset.parquet"
    pl.from_pandas(df).write_parquet(pq_path)

    ds_settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["grp"],
        task_type="classification",
    )
    manifest = create_four_way_split(
        pq_path,
        ds_settings,
        sc_dir / "splits",
        ratios=(0.50, 0.15, 0.20, 0.15),
        seed=seed,
    )

    overrides: dict[SplitName, Path] = {}
    if spec.failure_family == "noisy_labels":
        inj = inject_noisy_labels(
            manifest, ds_settings, severity=spec.severity, seed=seed, out_dir=sc_dir / "inj"
        )
        overrides = dict(inj.split_parquet_overrides)
    elif spec.failure_family == "subgroup_drop":
        inj = inject_subgroup_drop(
            manifest, ds_settings, severity=spec.severity, seed=seed, out_dir=sc_dir / "inj"
        )
        overrides = dict(inj.split_parquet_overrides)
    elif spec.failure_family == "data_shift":
        inj = inject_data_shift_tilt(
            manifest,
            ds_settings,
            severity=spec.severity,
            seed=seed,
            out_dir=sc_dir / "inj",
            scenario_id=f"api_demo:{scenario_id}:{seed}",
            ledger_dir=ledger_dir,
        )
        overrides = dict(inj.split_parquet_overrides)

    if SplitName.TRAIN in overrides:
        train_df = pl.read_parquet(overrides[SplitName.TRAIN]).sort(ROW_ID_COL).to_pandas()
    else:
        train_df = (
            pl.read_parquet(manifest.parquet_path)
            .join(pl.read_parquet(manifest.train_idx_path), on=ROW_ID_COL, how="inner")
            .sort(ROW_ID_COL)
            .to_pandas()
        )

    feat_cols = ["x1", "x2"]
    if spec.model_family == "hist_gbm":
        est: LogisticRegression | HistGradientBoostingClassifier = HistGradientBoostingClassifier(
            max_iter=30, random_state=seed
        )
    else:
        est = LogisticRegression(max_iter=200, random_state=seed)
    est.fit(train_df[feat_cols], train_df["target"])

    adapter = SklearnAdapter(
        est,
        metadata=ModelMetadata(
            model_family="sklearn",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type="classification",
            feature_names=feat_cols,
        ),
    )
    return adapter, manifest, ds_settings, overrides, spec
