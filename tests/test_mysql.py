"""Real MySQL 8 integration tests (CRUD, pipeline E2E, JSON/FK/TZ, concurrency, SSE, Alembic)."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from alembic.script import ScriptDirectory
from fastapi.testclient import TestClient
from mysql_support import drop_all_mysql_tables, validate_mysql_test_url
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import Engine, inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from alembic import command
from modelmedic.adapters.sklearn_adapter import SklearnAdapter
from modelmedic.api.event_bus import EventBus
from modelmedic.api.main import create_app
from modelmedic.data.io import ROW_ID_COL, ingest_to_parquet
from modelmedic.data.settings_loader import AppSettings
from modelmedic.data.splits import VaultAccess, create_four_way_split, load_split_lazy
from modelmedic.db.engine import build_alembic_config
from modelmedic.db.models import Base
from modelmedic.db.repository import Repository
from modelmedic.injectors.noisy_labels import inject_noisy_labels
from modelmedic.pipeline import (
    PipelineResult,
    PipelineStatus,
    clear_pipeline_cache,
    run_repair_pipeline,
)
from modelmedic.types import (
    AdapterLevel,
    DatasetSettings,
    ModelMetadata,
    RunEventType,
    SplitName,
    TaskType,
)


def _small_pipeline_fixture(
    root: Path, *, seed: int = 11, noisy: bool = False
) -> tuple[object, DatasetSettings, SklearnAdapter, dict[SplitName, Path]]:
    ds_dir = root / f"mysql_ds_{seed}_{int(noisy)}"
    ds_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_rows = 300
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    group = rng.choice(["A", "B"], size=n_rows, p=[0.65, 0.35])
    logit = x0 + 0.8 * x1 + np.where(group == "B", 0.1, 0.0)
    y = (logit > 0.0).astype(int)
    df = pl.DataFrame({"x0": x0, "x1": x1, "group": group, "target": y})
    csv_path = ds_dir / "data.csv"
    df.write_csv(csv_path)

    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["group"],
        task_type=TaskType.CLASSIFICATION,
        positive_label=1,
    )
    pq_path, _ = ingest_to_parquet(csv_path, ds_dir / "ingested", settings)
    manifest = create_four_way_split(pq_path, settings, ds_dir / "splits", seed=seed)

    overrides: dict[SplitName, Path] = {}
    if noisy:
        inj = inject_noisy_labels(manifest, settings, severity=0.30, seed=seed, out_dir=ds_dir / "inj")
        overrides = inj.split_parquet_overrides

    if SplitName.TRAIN in overrides:
        train_df = pl.read_parquet(overrides[SplitName.TRAIN]).sort(ROW_ID_COL).to_pandas()
    else:
        train_df = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()

    feat_cols = ["x0", "x1", "group"]
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["x0", "x1"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["group"]),
        ]
    )
    pipe = Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=300, random_state=seed))])
    pipe.fit(train_df[feat_cols], train_df["target"].to_numpy())
    meta = ModelMetadata(
        model_family="sklearn",
        adapter_level=AdapterLevel.REFITTABLE,
        task_type=TaskType.CLASSIFICATION,
        feature_names=feat_cols,
    )
    return manifest, settings, SklearnAdapter(pipe, metadata=meta), overrides


@pytest.mark.mysql
def test_mysql_safety_refuses_non_test_db_and_runtime_url() -> None:
    with pytest.raises(pytest.fail.Exception, match="_test"):
        validate_mysql_test_url("mysql+pymysql://u:p@127.0.0.1:3306/modelmedic", None)

    with pytest.raises(pytest.fail.Exception, match="runtime DATABASE_URL"):
        validate_mysql_test_url(
            "mysql+pymysql://u:p@127.0.0.1:3306/modelmedic_test",
            "mysql+pymysql://u:p@127.0.0.1:3306/modelmedic_test",
        )


@pytest.mark.mysql
def test_mysql_repository_crud_all_entities(mysql_clean_engine: Engine, tmp_path: Path) -> None:
    with Session(mysql_clean_engine) as session:
        repo = Repository(session)
        ds = repo.create_dataset(
            name="mysql_ds",
            source="upload",
            parquet_path=str(tmp_path / "d.parquet"),
            row_count=500,
            col_count=4,
            settings_json={"target_column": "target"},
        )
        mod = repo.create_model(
            name="logreg_v1",
            model_family="sklearn",
            adapter_level="refittable",
            task_type="classification",
            artifact_path=str(tmp_path / "m.pkl"),
            library_versions_json={"scikit-learn": "1.9.1"},
            dataset_id=ds.id,
        )
        scen = repo.create_scenario(
            dataset_id=ds.id,
            model_id=mod.id,
            failure_type="noisy_labels",
            severity=0.25,
            seed=42,
            dataset_rows=500,
            ground_truth_json={"noise_rate": 0.25},
        )
        run = repo.create_run(
            dataset_id=ds.id,
            model_id=mod.id,
            scenario_id=scen.id,
            status="awaiting_approval",
            original_metrics_json={"accuracy": 0.78},
        )
        step = repo.append_step(
            run_id=run.id,
            seq_no=1,
            agent_name="verifier",
            event_type="verifier_result",
            status_text="Accepted",
            payload_json={"findings": [{"failure_type": "noisy_labels"}], "accepted": True},
            duration_ms=42,
        )
        approval = repo.record_approval(run.id, "approved", "shiba", notes="Verified on MySQL")
        cv = repo.save_chooser_version(
            algorithm="linucb",
            train_filter_json={"split_mode": "random"},
            weights_path=str(tmp_path / "w.json"),
            eval_metrics_json={"mean_final_gain": 0.01},
            trained_on_rows=105,
        )
        session.commit()

        assert step.id > 0
        assert approval.decision == "approved"
        assert repo.get_chooser_version(cv.id) is not None
        assert len(repo.list_chooser_versions(algorithm="linucb")) == 1
        assert len(repo.list_steps(run.id)) == 1
        assert len(repo.list_audit_logs(entity_type="run", entity_id=run.id)) >= 1


@pytest.mark.mysql
def test_mysql_full_pipeline_clean_and_repair_persistence(
    mysql_clean_engine: Engine, tmp_path: Path
) -> None:
    clear_pipeline_cache()
    app_settings = AppSettings(
        data_dir=tmp_path / "app_data",
        memory_limit_mb=512,
        mlflow_uri=f"file:///{(tmp_path / 'mlruns').as_posix()}",
        DATABASE_URL="mysql+pymysql://placeholder:placeholder@127.0.0.1:3306/modelmedic",
        repair_isolation="inproc",
        repair_max_attempts=1,
        chooser_policy="fixed_playbook",
        verifier_bootstrap_resamples=20,
        detector_min_group_size=10,
        detector_subgroup_bootstrap_resamples=30,
        detector_subgroup_max_resamples=200,
        detector_noise_k_folds=2,
    )

    m_clean, s_clean, a_clean, ov_clean = _small_pipeline_fixture(tmp_path, seed=11, noisy=False)
    m_noise, s_noise, a_noise, ov_noise = _small_pipeline_fixture(tmp_path, seed=12, noisy=True)
    event_bus = EventBus(engine=None)

    with Session(mysql_clean_engine) as session:
        repo = Repository(session)
        res_clean = run_repair_pipeline(
            a_clean,
            m_clean,  # type: ignore[arg-type]
            s_clean,
            run_id=501,
            app_settings=app_settings,
            repo=repo,
            event_bus=event_bus,
            verifier_token=VaultAccess(ledger_path=tmp_path / "l_clean.db"),
            split_parquet_overrides=ov_clean,
        )
        res_noise = run_repair_pipeline(
            a_noise,
            m_noise,  # type: ignore[arg-type]
            s_noise,
            run_id=502,
            app_settings=app_settings,
            repo=repo,
            event_bus=event_bus,
            verifier_token=VaultAccess(ledger_path=tmp_path / "l_noise.db"),
            split_parquet_overrides=ov_noise,
        )
        session.commit()

    assert res_clean.status in {
        PipelineStatus.NO_FAILURE_DETECTED,
        PipelineStatus.NO_SAFE_REPAIR_ORIGINAL_KEPT,
    }
    assert res_noise.status in {
        PipelineStatus.ACCEPTED_AWAITING_APPROVAL,
        PipelineStatus.NO_SAFE_REPAIR_ORIGINAL_KEPT,
    }

    with Session(mysql_clean_engine) as read_session:
        read_repo = Repository(read_session)
        r_clean = read_repo.get_run(501)
        r_noise = read_repo.get_run(502)
        assert r_clean is not None and isinstance(r_clean.final_metrics_json, dict)
        assert r_noise is not None and isinstance(r_noise.final_metrics_json, dict)
        assert PipelineResult.model_validate(r_clean.final_metrics_json["_pipeline_result"]) == res_clean
        assert PipelineResult.model_validate(r_noise.final_metrics_json["_pipeline_result"]) == res_noise
        assert len(read_repo.list_steps(502)) >= 4


@pytest.mark.mysql
def test_mysql_json_constraints_fks_and_timestamps(
    mysql_clean_engine: Engine, tmp_path: Path
) -> None:
    large_blob = {"text": "café 🚀 αβγ", "nested": {"items": list(range(500))}, "big": "x" * 20_000}
    with Session(mysql_clean_engine) as session:
        repo = Repository(session)
        ds = repo.create_dataset(
            name="json_ds",
            source="upload",
            parquet_path=str(tmp_path / "j.parquet"),
            row_count=100,
            col_count=2,
            settings_json=large_blob,
        )
        mod = repo.create_model(
            name="m",
            model_family="sklearn",
            adapter_level="refittable",
            task_type="classification",
            artifact_path="m.pkl",
            library_versions_json={},
            dataset_id=ds.id,
        )
        run = repo.create_run(dataset_id=ds.id, model_id=mod.id, status="running")
        run.started_at = datetime.now(UTC)
        repo.append_step(run.id, 1, "agent", "run_started", "ok", large_blob)
        session.commit()
        run_id = run.id
        mod_id = mod.id

        fetched_ds = repo.get_dataset(ds.id)
        assert fetched_ds is not None and fetched_ds.settings_json == large_blob
        fetched_run = repo.get_run(run_id)
        assert fetched_run is not None and fetched_run.started_at is not None
        assert fetched_run.created_at is not None

    # Unique constraint (uq_run_seq)
    with Session(mysql_clean_engine) as session, pytest.raises(IntegrityError):
        Repository(session).append_step(run_id, 1, "agent", "run_started", "dup", {})
        session.commit()

    # Foreign key constraint (invalid dataset_id)
    with Session(mysql_clean_engine) as session, pytest.raises(IntegrityError):
        Repository(session).create_run(dataset_id=999_999, model_id=mod_id, status="queued")
        session.commit()


@pytest.mark.mysql
def test_mysql_concurrent_step_writers_no_loss_or_deadlock(mysql_clean_engine: Engine) -> None:
    with Session(mysql_clean_engine) as session:
        repo = Repository(session)
        ds = repo.create_dataset("conc_ds", "upload", "c.parquet", 10, 2, {})
        mod = repo.create_model("conc_m", "sklearn", "refittable", "classification", "m.pkl", {}, ds.id)
        run = repo.create_run(dataset_id=ds.id, model_id=mod.id, status="running")
        session.commit()
        run_id = run.id

    errors: list[BaseException] = []

    def _writer(seq_start: int) -> None:
        try:
            for offset in range(10):
                with Session(mysql_clean_engine) as s:
                    Repository(s).append_step(
                        run_id=run_id,
                        seq_no=seq_start + offset,
                        agent_name=f"worker_{seq_start}",
                        event_type="repair_attempt_result",
                        status_text=f"step {seq_start + offset}",
                        payload_json={"seq": seq_start + offset},
                    )
                    s.commit()
        except BaseException as exc:  # pragma: no cover - asserted empty below
            errors.append(exc)

    t1 = threading.Thread(target=_writer, args=(1,))
    t2 = threading.Thread(target=_writer, args=(101,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert errors == []
    with Session(mysql_clean_engine) as session:
        steps = Repository(session).list_steps(run_id)
        assert len(steps) == 20


@pytest.mark.mysql
def test_mysql_fastapi_sse_finished_run(mysql_clean_engine: Engine) -> None:
    with Session(mysql_clean_engine) as session:
        repo = Repository(session)
        ds = repo.create_dataset("sse_ds", "upload", "s.parquet", 10, 2, {})
        mod = repo.create_model("sse_m", "sklearn", "refittable", "classification", "m.pkl", {}, ds.id)
        run = repo.create_run(dataset_id=ds.id, model_id=mod.id, status="completed")
        repo.append_step(run.id, 1, "pipeline", RunEventType.RUN_STARTED.value, "Started", {})
        repo.append_step(run.id, 2, "detectors", RunEventType.DETECTOR_RESULT.value, "Clean", {})
        repo.append_step(run.id, 3, "pipeline", RunEventType.RUN_FINISHED.value, "Done", {})
        session.commit()
        run_id = run.id

    app = create_app(engine=mysql_clean_engine)
    res = TestClient(app).get(f"/api/runs/{run_id}/events")
    assert res.status_code == 200
    assert "text/event-stream" in res.headers["content-type"]
    assert "run_started" in res.text
    assert "detector_result" in res.text
    assert "run_finished" in res.text


@pytest.mark.mysql
def test_mysql_alembic_single_head_and_downgrade_upgrade_roundtrip(
    mysql_clean_engine: Engine, mysql_test_url: str
) -> None:
    cfg = build_alembic_config(mysql_test_url)
    heads = ScriptDirectory.from_config(cfg).get_heads()
    assert len(heads) == 1

    # Downgrade to base -> verify tables removed -> upgrade back to head -> verify schema restored
    drop_all_mysql_tables(mysql_clean_engine)
    command.upgrade(cfg, "head")
    expected = set(Base.metadata.tables.keys())
    assert expected.issubset(set(inspect(mysql_clean_engine).get_table_names()))

    command.downgrade(cfg, "base")
    remaining = set(inspect(mysql_clean_engine).get_table_names()) - {"alembic_version"}
    assert remaining == set()

    command.upgrade(cfg, "head")
    assert expected.issubset(set(inspect(mysql_clean_engine).get_table_names()))


@pytest.mark.mysql
def test_mysql_benchmark_run_results_roundtrip(mysql_clean_engine: Engine) -> None:
    """Persist and read back G1 benchmark_run_results on live MySQL 8."""
    pq_path = Path("data/benchmark_runs_medium.parquet")
    if pq_path.exists():
        rows = pl.read_parquet(pq_path).to_dicts()
    else:
        rows = [
            {
                "scenario_id": "sc_mysql_fallback",
                "failure_family": "shift",
                "model_family": "logreg",
                "dataset_name": "synth_binary_subpop",
                "policy": "smart",
                "final_status": "accepted_awaiting_approval",
                "accepted": True,
                "verifier_gain": 0.05,
                "verifier_harm": 0.0,
                "final_gain": 0.05,
                "test_overall_gain": 0.04,
                "test_weak_group_gain": 0.04,
                "attempts_count": 1,
                "time_sec": 1.5,
            }
        ]

    with Session(mysql_clean_engine) as session:
        repo = Repository(session)
        inserted = repo.save_benchmark_run_results(benchmark_id="g1_medium", rows=rows)
        dup_inserted = repo.save_benchmark_run_results(benchmark_id="g1_medium", rows=rows)
        session.commit()
        assert inserted == len(rows)
        assert dup_inserted == 0
        loaded = repo.list_benchmark_run_results(benchmark_id="g1_medium")
        assert len(loaded) == len(rows)
