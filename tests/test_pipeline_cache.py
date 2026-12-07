"""Regression coverage for pipeline idempotency input fingerprints."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from modelmedic.adapters.sklearn_adapter import SklearnAdapter
from modelmedic.data.io import ingest_to_parquet
from modelmedic.data.settings_loader import AppSettings
from modelmedic.data.splits import create_four_way_split
from modelmedic.pipeline import run_repair_pipeline
from modelmedic.types import AdapterLevel, DatasetSettings, ModelMetadata, TaskType
from modelmedic.verifier import compute_candidate_fingerprint


def test_pipeline_cache_hits_same_input_and_reruns_changed_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import modelmedic.pipeline.run_loop as run_loop

    monkeypatch.setattr(run_loop, "detect_subgroup_drop", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_loop, "inspect_noisy_labels", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_loop, "detect_data_shift", lambda *args, **kwargs: None)

    rng = np.random.default_rng(7)
    x = rng.normal(size=400)
    frame = pl.DataFrame({"feature": x, "target": (x > 0).astype(int)})
    raw_path = tmp_path / "data.parquet"
    frame.write_parquet(raw_path)
    dataset_settings = DatasetSettings(
        target_column="target", task_type=TaskType.CLASSIFICATION
    )
    parquet_path, _ = ingest_to_parquet(
        raw_path, tmp_path / "ingested", settings=dataset_settings
    )
    manifest = create_four_way_split(
        parquet_path, dataset_settings, tmp_path / "splits", seed=19
    )

    estimator = make_pipeline(LogisticRegression(random_state=19).fit(x.reshape(-1, 1), frame["target"].to_numpy()))
    adapter = SklearnAdapter(
        estimator,
        metadata=ModelMetadata(
            model_family="sklearn",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type=TaskType.CLASSIFICATION,
            feature_names=["feature"],
        ),
    )
    app_settings = AppSettings(
        data_dir=tmp_path / "data_dir",
        memory_limit_mb=256,
        mlflow_uri=f"file:///{(tmp_path / 'mlruns').as_posix()}",
        DATABASE_URL="mysql+pymysql://test:test@localhost/modelmedic",
        chooser_policy="fixed_playbook",
        repair_isolation="inproc",
    )
    run_loop.clear_pipeline_cache("fingerprint-regression")
    calls = 0

    def counted_no_findings(*args, **kwargs):
        nonlocal calls
        calls += 1
        return None

    monkeypatch.setattr(run_loop, "detect_subgroup_drop", counted_no_findings)
    first = run_repair_pipeline(
        adapter, manifest, dataset_settings, run_id="fingerprint-regression", app_settings=app_settings
    )
    same_inputs = run_repair_pipeline(
        adapter, manifest, dataset_settings, run_id="fingerprint-regression", app_settings=app_settings
    )
    assert same_inputs is first
    assert calls == 1

    before = compute_candidate_fingerprint(adapter)
    adapter._model.named_steps["logisticregression"].coef_[0, 0] += 0.25
    assert compute_candidate_fingerprint(adapter) != before
    changed_model = run_repair_pipeline(
        adapter, manifest, dataset_settings, run_id="fingerprint-regression", app_settings=app_settings
    )
    assert changed_model is not first
    assert calls == 2
    run_loop.clear_pipeline_cache("fingerprint-regression")
