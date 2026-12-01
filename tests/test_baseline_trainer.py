"""Tests for D11: baseline trainer on clean and corrupted splits with MLflow logging."""

from pathlib import Path

import mlflow
import numpy as np
import polars as pl

from modelmedic.baseline.trainer import train_baseline
from modelmedic.data.io import ingest_to_parquet
from modelmedic.data.splits import VaultAccess, create_four_way_split
from modelmedic.injectors.data_shift import inject_data_shift
from modelmedic.injectors.noisy_labels import inject_noisy_labels
from modelmedic.injectors.subgroup_drop import inject_subgroup_drop
from modelmedic.types import DatasetSettings, TaskType


def _make_dataset(tmp_path: Path, n_rows: int = 300):
    rng = np.random.default_rng(55)
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    group = rng.choice(["A", "B"], size=n_rows, p=[0.6, 0.4])
    y = ((x0 + 0.7 * x1) > 0).astype(int)
    df = pl.DataFrame({"x0": x0, "x1": x1, "group": group, "target": y})
    raw = tmp_path / "raw.parquet"
    df.write_parquet(raw)
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["group"],
        task_type=TaskType.CLASSIFICATION,
    )
    pq, _ = ingest_to_parquet(raw, tmp_path / "ingested", settings=settings)
    manifest = create_four_way_split(pq, settings, tmp_path / "splits", seed=42)
    return manifest, settings


def test_baseline_clean_split_deterministic_and_mlflow(tmp_path: Path) -> None:
    manifest, settings = _make_dataset(tmp_path)
    mlruns_dir = tmp_path / "mlruns"

    res1 = train_baseline(
        manifest, settings, out_dir=tmp_path / "out1", mlflow_uri=mlruns_dir, seed=42, n_jobs=1
    )
    res2 = train_baseline(
        manifest, settings, out_dir=tmp_path / "out2", mlflow_uri=mlruns_dir, seed=42, n_jobs=1
    )

    assert set(res1.models.keys()) == {"logistic_regression", "gradient_boosting"}
    client = mlflow.tracking.MlflowClient(tracking_uri=mlruns_dir.resolve().as_uri())

    for name in ("logistic_regression", "gradient_boosting"):
        m1 = res1.models[name]
        m2 = res2.models[name]
        assert m1.model_path.exists()
        assert m1.accuracy == m2.accuracy
        assert m1.macro_f1 == m2.macro_f1
        assert m1.per_class_recall == m2.per_class_recall
        assert set(m1.per_class_recall.keys()) == {"0", "1"}

        run = client.get_run(m1.mlflow_run_id)
        assert "val_accuracy" in run.data.metrics
        assert "val_macro_f1" in run.data.metrics

    # Baseline training never touches VAULT
    assert VaultAccess().audit_log == []


def test_baseline_runs_on_all_injector_scenarios(tmp_path: Path) -> None:
    manifest, settings = _make_dataset(tmp_path)
    mlruns_dir = tmp_path / "mlruns"

    sg = inject_subgroup_drop(manifest, settings, severity=0.4, seed=1, out_dir=tmp_path / "sg")
    nl = inject_noisy_labels(manifest, settings, severity=0.3, seed=2, out_dir=tmp_path / "nl")
    ds = inject_data_shift(
        manifest, settings, severity=0.5, seed=3, out_dir=tmp_path / "ds", scenario_id="ds_base"
    )

    for tag, inj in (("sg", sg), ("nl", nl), ("ds", ds)):
        res = train_baseline(
            manifest,
            settings,
            out_dir=tmp_path / f"models_{tag}",
            mlflow_uri=mlruns_dir,
            split_parquet_overrides=inj.split_parquet_overrides,
            seed=42,
            n_jobs=1,
        )
        assert res.models["logistic_regression"].model_path.exists()
        assert res.models["gradient_boosting"].model_path.exists()


def test_baseline_source_never_references_vault_or_test() -> None:
    trainer_src = (
        Path(__file__).resolve().parents[1] / "src" / "modelmedic" / "baseline" / "trainer.py"
    ).read_text(encoding="utf-8")
    assert "SplitName.VAULT" not in trainer_src
    assert "SplitName.TEST" not in trainer_src
    assert "VaultAccess" not in trainer_src
