"""Tests for Group C5 (repairs/runner.py): hard timeout, fallback, budget, caching, DB/MLflow logging."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from alembic import command
from modelmedic.adapters.base import ModelAdapter
from modelmedic.adapters.sklearn_adapter import SklearnAdapter
from modelmedic.adapters.xgboost_adapter import build_xgboost_adapter
from modelmedic.data.io import ROW_ID_COL, ingest_to_parquet
from modelmedic.data.settings_loader import AppSettings, load_app_settings
from modelmedic.data.splits import (
    VaultAccess,
    create_four_way_split,
    load_split_manifest,
    to_public_manifest,
)
from modelmedic.db.engine import build_alembic_config, get_engine, get_session
from modelmedic.db.repository import Repository
from modelmedic.detectors.noise_detector import detect_noisy_labels
from modelmedic.detectors.shift_detector import detect_data_shift
from modelmedic.detectors.subgroup_detector import detect_subgroup_drop
from modelmedic.injectors.subgroup_drop import inject_subgroup_underrepresented
from modelmedic.repairs import (
    DEFAULT_REGISTRY,
    BaseRepair,
    RepairRegistry,
    RepairRunState,
    clear_run_state,
    execute_repair,
)
from modelmedic.repairs import runner as runner_mod
from modelmedic.types import (
    AdapterLevel,
    DatasetSettings,
    FailureType,
    Finding,
    ModelMetadata,
    PublicSplitManifest,
    RepairAction,
    RepairResult,
    RepairStatus,
    RunEventType,
    SplitManifest,
    SplitName,
    TaskType,
)

# ---------------------------------------------------------------------------
# Module-level picklable test repairs (so spawn worker process can import them)
# ---------------------------------------------------------------------------


class _PicklableSleepRepair(BaseRepair):
    @property
    def name(self) -> str:
        return "test_sleep_repair"

    @property
    def targets(self) -> tuple[FailureType, ...]:
        return (FailureType.SUBGROUP_DROP,)

    @property
    def required_level(self) -> AdapterLevel:
        return AdapterLevel.BLACK_BOX

    @property
    def parameters(self) -> dict[str, dict[str, Any]]:
        return {"sleep_sec": {"default": 10.0, "type": float, "min": 0.0, "max": 120.0}}

    def _apply_impl(
        self,
        adapter: ModelAdapter,
        manifest: SplitManifest | PublicSplitManifest,
        settings: DatasetSettings,
        **kwargs: Any,
    ) -> RepairResult:
        sec = float(kwargs["parameters"]["sleep_sec"])
        time.sleep(sec)
        return RepairResult(
            repair_name=self.name,
            candidate_adapter=adapter,
            time_cost_sec=sec,
            what_changed=f"Slept {sec}s",
            parameters=dict(kwargs["parameters"]),
            status=RepairStatus.OK,
        )


class _PicklableRaiseSecretRepair(BaseRepair):
    @property
    def name(self) -> str:
        return "test_raise_secret_repair"

    @property
    def targets(self) -> tuple[FailureType, ...]:
        return (FailureType.SUBGROUP_DROP,)

    @property
    def required_level(self) -> AdapterLevel:
        return AdapterLevel.BLACK_BOX

    @property
    def parameters(self) -> dict[str, dict[str, Any]]:
        return {}

    def _apply_impl(
        self,
        adapter: ModelAdapter,
        manifest: SplitManifest | PublicSplitManifest,
        settings: DatasetSettings,
        **kwargs: Any,
    ) -> RepairResult:
        raise ValueError(
            "Connection failed for mysql+pymysql://alice:SuperSecretPw99@localhost:3306/modelmedic "
            "password=InlinePassword123 api_key=sk-abcdefghijklmnop"
        )


class _PicklableOomRepair(BaseRepair):
    @property
    def name(self) -> str:
        return "test_oom_repair"

    @property
    def targets(self) -> tuple[FailureType, ...]:
        return (FailureType.SUBGROUP_DROP,)

    @property
    def required_level(self) -> AdapterLevel:
        return AdapterLevel.BLACK_BOX

    @property
    def parameters(self) -> dict[str, dict[str, Any]]:
        return {}

    def _apply_impl(
        self,
        adapter: ModelAdapter,
        manifest: SplitManifest | PublicSplitManifest,
        settings: DatasetSettings,
        **kwargs: Any,
    ) -> RepairResult:
        raise MemoryError("simulated worker OOM")


class _PicklableCrashRepair(BaseRepair):
    @property
    def name(self) -> str:
        return "test_crash_repair"

    @property
    def targets(self) -> tuple[FailureType, ...]:
        return (FailureType.SUBGROUP_DROP,)

    @property
    def required_level(self) -> AdapterLevel:
        return AdapterLevel.BLACK_BOX

    @property
    def parameters(self) -> dict[str, dict[str, Any]]:
        return {}

    def _apply_impl(
        self,
        adapter: ModelAdapter,
        manifest: SplitManifest | PublicSplitManifest,
        settings: DatasetSettings,
        **kwargs: Any,
    ) -> RepairResult:
        os._exit(137)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _make_tiny_dataset(tmp_path: Path, *, n_rows: int = 360, seed: int = 19) -> tuple[SplitManifest, DatasetSettings]:
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    x2 = rng.normal(size=n_rows)
    group = rng.choice(["A", "B"], size=n_rows, p=[0.78, 0.22])
    logit = np.where(group == "A", x0 + 0.7 * x1 + 0.2 * x2, -1.1 * x0 + 0.7 * x1 + 0.2 * x2)
    y = (logit > 0.0).astype(int)

    raw_df = pd.DataFrame({"x0": x0, "x1": x1, "x2": x2, "group": group, "target": y})
    ds_dir = tmp_path / f"ds_{seed}"
    ds_dir.mkdir(parents=True, exist_ok=True)
    csv_path = ds_dir / "data.csv"
    raw_df.to_csv(csv_path, index=False)

    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["group"],
        task_type=TaskType.CLASSIFICATION,
    )
    pq_path, _ = ingest_to_parquet(csv_path, ds_dir / "ingested", settings=settings)
    manifest = create_four_way_split(pq_path, settings, ds_dir / "splits", seed=seed)
    return manifest, settings


def _fit_tiny_logreg(manifest: SplitManifest, settings: DatasetSettings, seed: int = 19) -> SklearnAdapter:
    import polars as pl

    pub = to_public_manifest(manifest)
    tr = (
        pl.scan_parquet(pub.parquet_path)
        .join(pl.scan_parquet(pub.train_idx_path), on=ROW_ID_COL, how="inner")
        .sort(ROW_ID_COL)
        .collect()
        .to_pandas()
    )
    feat_cols = ["x0", "x1", "x2"]
    pipe = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=300, random_state=seed))])
    pipe.fit(tr[feat_cols], tr[settings.target_column].to_numpy())
    meta = ModelMetadata(
        model_family="sklearn",
        adapter_level=AdapterLevel.REFITTABLE,
        task_type=TaskType.CLASSIFICATION,
        feature_names=feat_cols,
    )
    return SklearnAdapter(pipe, meta)


def _make_test_app_settings(tmp_path: Path, **overrides: Any) -> AppSettings:
    env_file = tmp_path / "test_app.env"
    env_file.write_text(
        "\n".join(
            [
                "MEMORY_LIMIT_MB=1024",
                f"DATA_DIR={(tmp_path / 'data').as_posix()}",
                f"MLFLOW_URI={(tmp_path / 'mlruns').as_posix()}",
                "DATABASE_URL=mysql+pymysql://alice:SuperSecretPw99@localhost:3306/modelmedic",
                "N_JOBS=1",
                f"REPAIR_TIME_LIMIT_SEC={overrides.get('repair_time_limit_sec', 120.0)}",
                f"REPAIR_MAX_ATTEMPTS={overrides.get('repair_max_attempts', 10)}",
                f"REPAIR_ISOLATION={overrides.get('repair_isolation', 'process')}",
                f"REPAIR_THRESHOLD_MIN_VAL_ROWS={overrides.get('repair_threshold_min_val_rows', 0)}",
                f"DETECTOR_SUBGROUP_GAP_THRESHOLD={overrides.get('detector_subgroup_gap_threshold', 0.05)}",
                f"DETECTOR_MIN_GROUP_SIZE={overrides.get('detector_min_group_size', 15)}",
                f"DETECTOR_NOISE_CONF_THRESHOLD={overrides.get('detector_noise_conf_threshold', 0.60)}",
                f"DETECTOR_NOISE_RATE_THRESHOLD={overrides.get('detector_noise_rate_threshold', 0.01)}",
            ]
        ),
        encoding="utf-8",
    )
    return load_app_settings(env_file=env_file)


# ---------------------------------------------------------------------------
# Unit & Integration Tests
# ---------------------------------------------------------------------------


def test_c5_registry_unknown_and_unsupported_return_skipped(tmp_path: Path) -> None:
    clear_run_state()
    manifest, settings = _make_tiny_dataset(tmp_path)
    tr_adapter = _fit_tiny_logreg(manifest, settings)

    # Create black-box XGBoost booster adapter
    import polars as pl

    pub = to_public_manifest(manifest)
    tr = (
        pl.scan_parquet(pub.parquet_path)
        .join(pl.scan_parquet(pub.train_idx_path), on=ROW_ID_COL, how="inner")
        .collect()
        .to_pandas()
    )
    clf = xgb.XGBClassifier(n_estimators=6, max_depth=2, random_state=19, eval_metric="logloss")
    clf.fit(tr[["x0", "x1", "x2"]], tr["target"])
    booster_path = tmp_path / "bb.json"
    clf.get_booster().save_model(str(booster_path))
    bb_adapter = build_xgboost_adapter(clf.get_booster(), booster_path, "bb-hash")
    assert bb_adapter.capability_level == AdapterLevel.BLACK_BOX

    unknown_action = RepairAction(
        repair_name="no_such_repair",
        parameters={},
        target_failure=FailureType.SUBGROUP_DROP,
        required_model_level=AdapterLevel.BLACK_BOX,
    )
    res_unk = execute_repair(unknown_action, tr_adapter, manifest, settings, prefer_subprocess=False)
    assert res_unk.status == RepairStatus.SKIPPED
    assert "unknown" in res_unk.reason.lower()

    # Refittable repair on BLACK_BOX adapter returns SKIPPED (and only black-box repairs are exposed)
    visible_bb = [r.name for r in DEFAULT_REGISTRY.for_failure_and_model(FailureType.SUBGROUP_DROP, bb_adapter)]
    assert "threshold_postprocess" in visible_bb
    assert "subgroup_reweight" not in visible_bb

    refit_action = DEFAULT_REGISTRY.get("subgroup_reweight").to_action(FailureType.SUBGROUP_DROP)
    res_unsup = execute_repair(refit_action, bb_adapter, manifest, settings, prefer_subprocess=False)
    assert res_unsup.status == RepairStatus.SKIPPED
    assert "unsupported" in res_unsup.reason.lower()


def test_c5_subprocess_hard_timeout_kill_oom_crash_and_redaction(tmp_path: Path) -> None:
    clear_run_state()
    manifest, settings = _make_tiny_dataset(tmp_path)
    adapter = _fit_tiny_logreg(manifest, settings)
    app_cfg = _make_test_app_settings(tmp_path, repair_time_limit_sec=2.0)
    assert app_cfg.repair_isolation == "process"

    reg = RepairRegistry()
    sleep_rep = reg.register(_PicklableSleepRepair())
    raise_rep = reg.register(_PicklableRaiseSecretRepair())
    oom_rep = reg.register(_PicklableOomRepair())
    crash_rep = reg.register(_PicklableCrashRepair())

    state = RepairRunState()

    # 1. Hard timeout kill in separate spawned worker process, zero orphans left
    sleep_action = sleep_rep.to_action(FailureType.SUBGROUP_DROP, {"sleep_sec": 30.0})
    t0 = time.perf_counter()
    res_to = execute_repair(
        sleep_action,
        adapter,
        manifest,
        settings,
        registry=reg,
        app_settings=app_cfg,
        run_state=state,
        prefer_subprocess=True,
    )
    wall = time.perf_counter() - t0
    assert res_to.status == RepairStatus.FAILED
    assert "timeout" in res_to.reason.lower()
    assert res_to.parameters["execution_mode"] == "subprocess"
    assert res_to.parameters["repair_work_sec"] >= 1.9
    assert wall < 20.0  # Proves 30s sleep was actually killed
    time.sleep(0.05)
    assert not _is_pid_alive(state.last_worker_pid)

    # 2. Exception raising in worker includes exception type AND redacts credentials/URLs
    # Startup handshake ensures 0.6s limit only starts after worker imports finish
    raise_action = raise_rep.to_action(FailureType.SUBGROUP_DROP)
    res_err = execute_repair(
        raise_action,
        adapter,
        manifest,
        settings,
        registry=reg,
        app_settings=app_cfg,
        run_state=state,
    )
    assert res_err.status == RepairStatus.FAILED
    assert "ValueError" in res_err.reason
    assert "SuperSecretPw99" not in res_err.reason
    assert "InlinePassword123" not in res_err.reason
    assert "sk-abcdefghijklmnop" not in res_err.reason
    assert "mysql+pymysql://" not in res_err.reason
    assert "[REDACTED_DB_URL]" in res_err.reason

    # 3. MemoryError path
    oom_action = oom_rep.to_action(FailureType.SUBGROUP_DROP)
    res_oom = execute_repair(
        oom_action,
        adapter,
        manifest,
        settings,
        registry=reg,
        app_settings=app_cfg,
        run_state=state,
    )
    assert res_oom.status == RepairStatus.FAILED
    assert "memoryerror" in res_oom.reason.lower()

    # 4. Sudden process death (os._exit)
    crash_action = crash_rep.to_action(FailureType.SUBGROUP_DROP)
    res_crash = execute_repair(
        crash_action,
        adapter,
        manifest,
        settings,
        registry=reg,
        app_settings=app_cfg,
        run_state=state,
    )
    assert res_crash.status == RepairStatus.FAILED
    assert "died" in res_crash.reason.lower() or "exitcode" in res_crash.reason.lower()
    assert state.baseline_compute_count == 1  # All 4 attempts reused the same baseline snapshot!


def test_c5_cooperative_fallback_when_unpicklable(tmp_path: Path) -> None:
    clear_run_state()
    manifest, settings = _make_tiny_dataset(tmp_path)
    adapter = _fit_tiny_logreg(manifest, settings)

    # Local class cannot be pickled -> automatically falls back to cooperative_in_process
    class _LocalSleepRepair(BaseRepair):
        @property
        def name(self) -> str:
            return "local_sleep"

        @property
        def targets(self) -> tuple[FailureType, ...]:
            return (FailureType.SUBGROUP_DROP,)

        @property
        def required_level(self) -> AdapterLevel:
            return AdapterLevel.BLACK_BOX

        @property
        def parameters(self) -> dict[str, dict[str, Any]]:
            return {}

        def _apply_impl(self, adapter: ModelAdapter, manifest: SplitManifest | PublicSplitManifest, settings: DatasetSettings, **kwargs: Any) -> RepairResult:
            time.sleep(0.35)
            return RepairResult(
                repair_name=self.name,
                candidate_adapter=adapter,
                time_cost_sec=0.35,
                what_changed="Local",
                status=RepairStatus.OK,
            )

    reg = RepairRegistry()
    rep = reg.register(_LocalSleepRepair())
    state = RepairRunState()
    res = execute_repair(
        rep.to_action(FailureType.SUBGROUP_DROP),
        adapter,
        manifest,
        settings,
        registry=reg,
        time_limit_sec=0.05,
        run_state=state,
        prefer_subprocess=True,
    )
    assert res.status == RepairStatus.FAILED
    assert "timeout" in res.reason.lower()
    assert res.parameters["execution_mode"] == "cooperative_in_process"
    assert state.last_execution_mode == "cooperative_in_process"


def test_c5_budget_baseline_cache_sqlite_steps_and_mlflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_run_state()
    manifest, settings = _make_tiny_dataset(tmp_path)
    adapter = _fit_tiny_logreg(manifest, settings)
    app_cfg = _make_test_app_settings(
        tmp_path, repair_max_attempts=3, repair_threshold_min_val_rows=10
    )
    assert app_cfg.repair_max_attempts == 3
    assert app_cfg.repair_time_limit_sec == 120.0

    # Spy on baseline computation calls
    orig_compute = runner_mod._compute_baseline_validation_state
    compute_calls = 0

    def _spy_compute(**kwargs: Any) -> Any:
        nonlocal compute_calls
        compute_calls += 1
        return orig_compute(**kwargs)

    monkeypatch.setattr(runner_mod, "_compute_baseline_validation_state", _spy_compute)

    # Set up SQLite DB with Alembic schema
    db_url = f"sqlite:///{(tmp_path / 'runner_steps.db').as_posix()}"
    command.upgrade(build_alembic_config(db_url), "head")
    eng = get_engine(db_url=db_url)

    mlflow_dir = tmp_path / "mlruns"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    mlflow.set_tracking_uri(mlflow_dir.as_uri())
    mlflow.set_experiment("c5-runner-test")

    reg = RepairRegistry()
    reg.register(DEFAULT_REGISTRY.get("subgroup_reweight"))
    reg.register(_PicklableRaiseSecretRepair())
    reg.register(DEFAULT_REGISTRY.get("threshold_postprocess"))

    try:
        with mlflow.start_run(run_name="c5-parent") as ml_run, get_session(engine=eng) as session:
            repo = Repository(session)
            ds = repo.create_dataset(
                name="tiny_c5",
                source="upload",
                parquet_path=str(manifest.parquet_path),
                row_count=360,
                col_count=5,
                settings_json=json.loads(settings.model_dump_json()),
            )
            mdl = repo.create_model(
                dataset_id=ds.id,
                name="logreg_c5",
                model_family="sklearn",
                adapter_level="refittable",
                task_type="classification",
                artifact_path=str(tmp_path / "model.pkl"),
                library_versions_json={"scikit-learn": "1.9"},
            )
            run_rec = repo.create_run(
                dataset_id=ds.id,
                model_id=mdl.id,
                status="running",
                mlflow_run_id=ml_run.info.run_id,
            )

            # Attempt 1: OK repair
            res1 = execute_repair(
                reg.get("subgroup_reweight").to_action(FailureType.SUBGROUP_DROP, {"multiplier": 2.0}),
                adapter,
                manifest,
                settings,
                run_id=run_rec.id,
                repo=repo,
                registry=reg,
                app_settings=app_cfg,
                prefer_subprocess=False,
                seed=19,
            )
            assert res1.status == RepairStatus.OK
            assert res1.time_cost_sec >= 0.0
            assert "accuracy" in res1.overall_val_metrics
            assert "delta_accuracy" in res1.target_val_metrics

            # Attempt 2: FAILING repair (still logged & consumes attempt!)
            res2 = execute_repair(
                reg.get("test_raise_secret_repair").to_action(FailureType.SUBGROUP_DROP),
                adapter,
                manifest,
                settings,
                run_id=run_rec.id,
                repo=repo,
                registry=reg,
                app_settings=app_cfg,
                prefer_subprocess=False,
                seed=19,
            )
            assert res2.status == RepairStatus.FAILED
            assert "SuperSecretPw99" not in res2.reason

            # Attempt 3: OK repair (baseline still computed ONLY once!)
            res3 = execute_repair(
                reg.get("threshold_postprocess").to_action(FailureType.SUBGROUP_DROP),
                adapter,
                manifest,
                settings,
                run_id=run_rec.id,
                repo=repo,
                registry=reg,
                app_settings=app_cfg,
                prefer_subprocess=False,
                seed=19,
            )
            assert res3.status == RepairStatus.OK
            assert compute_calls == 1

            # Attempt 4: Past repair_max_attempts=3 -> SKIPPED "attempt budget exhausted"
            res4 = execute_repair(
                reg.get("subgroup_reweight").to_action(FailureType.SUBGROUP_DROP, {"multiplier": 4.0}),
                adapter,
                manifest,
                settings,
                run_id=run_rec.id,
                repo=repo,
                registry=reg,
                app_settings=app_cfg,
                prefer_subprocess=False,
                seed=19,
            )
            assert res4.status == RepairStatus.SKIPPED
            assert "attempt budget exhausted" in res4.reason.lower()
            assert compute_calls == 1

        # Inspect persisted SQLite steps
        with get_session(engine=eng) as session:
            repo = Repository(session)
            steps = repo.list_steps(run_id=1)
            assert len(steps) == 4
            for idx, st in enumerate(steps, start=1):
                assert st.seq_no == idx
                assert st.agent_name == "Fixer"
                assert st.event_type == RunEventType.REPAIR_ATTEMPT_RESULT.value
                p = st.payload_json
                for required_key in (
                    "run_id",
                    "step_index",
                    "repair_name",
                    "parameters",
                    "status",
                    "wall_time_sec",
                    "baseline_metrics",
                    "candidate_metrics",
                    "failure_reason",
                    "worker_mode",
                ):
                    assert required_key in p
                assert "SuperSecretPw99" not in json.dumps(p)
                if idx in (1, 3):
                    assert set(p["baseline_metrics"].keys()) == {"targeted", "overall", "per_group"}
                    assert set(p["candidate_metrics"].keys()) == {"targeted", "overall", "per_group"}
                    assert p["status"] == "ok"
                elif idx == 2:
                    assert p["status"] == "failed"
                    assert "ValueError" in p["failure_reason"]
                else:
                    assert p["status"] == "skipped"
                    assert "attempt budget exhausted" in p["failure_reason"].lower()

        # Confirm MLflow logged metrics for active run
        finished_ml = mlflow.get_run(ml_run.info.run_id)
        assert any(k.startswith("step_1_subgroup_reweight_") for k in finished_ml.data.metrics)
    finally:
        eng.dispose()


def test_c5_all_registered_repairs_run_immutability_and_no_vault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_run_state()
    manifest, settings = _make_tiny_dataset(tmp_path, n_rows=360, seed=29)
    inj = inject_subgroup_underrepresented(manifest, settings, severity=0.60, seed=29, out_dir=tmp_path / "inj")
    adapter = _fit_tiny_logreg(manifest, settings, seed=29)
    app_cfg = _make_test_app_settings(tmp_path, detector_min_group_size=15, detector_noise_conf_threshold=0.55)

    data_dir = tmp_path / "vault_isolation"
    monkeypatch.setenv("DATA_DIR", str(data_dir))

    # Hash check original data and baseline predictions before running repairs
    pq_hash_before = _sha256_bytes(manifest.parquet_path)
    manifest_hash_before = load_split_manifest(tmp_path / "ds_29" / "splits" / "manifest.json").content_hash
    X_check = pd.DataFrame({"x0": [0.1, -0.4], "x1": [0.2, 0.5], "x2": [0.0, -0.2]})
    base_probs_before = adapter.predict_proba(X_check).copy()

    pub_ov = {SplitName.TRAIN: inj.split_parquet_overrides[SplitName.TRAIN]}
    sub_finding = detect_subgroup_drop(adapter, manifest, settings, app_settings=app_cfg, split_parquet_overrides=pub_ov)
    noise_finding = detect_noisy_labels(adapter, manifest, settings, app_settings=app_cfg, split_parquet_overrides=pub_ov, seed=29, n_jobs=1)
    shift_finding = detect_data_shift(manifest, settings, app_settings=app_cfg, split_parquet_overrides=pub_ov, seed=29, n_jobs=1)
    finding_map: dict[FailureType, Finding | None] = {
        FailureType.SUBGROUP_DROP: sub_finding,
        FailureType.NOISY_LABELS: noise_finding,
        FailureType.DATA_SHIFT: shift_finding,
    }

    repairs = DEFAULT_REGISTRY.list_all()
    assert len(repairs) == 8
    run_state = RepairRunState()

    for idx, rep in enumerate(repairs):
        tgt = rep.targets[0]
        action = rep.to_action(tgt)
        res = execute_repair(
            action,
            adapter,
            manifest,
            settings,
            finding=finding_map.get(tgt),
            target_group="group=B"
            if (tgt == FailureType.SUBGROUP_DROP or rep.name == "resample_subgroup")
            else None,
            split_parquet_overrides=pub_ov,
            app_settings=app_cfg,
            work_dir=tmp_path / f"work_{idx}",
            seed=29,
            n_jobs=1,
            run_state=run_state,
            prefer_subprocess=False,
        )
        assert isinstance(res, RepairResult)
        assert res.repair_name == rep.name
        assert res.time_cost_sec >= 0.0
        assert res.status in {RepairStatus.OK, RepairStatus.SKIPPED}
        if res.status == RepairStatus.OK:
            assert "accuracy" in res.overall_val_metrics
            assert "baseline_accuracy" in res.overall_val_metrics
            assert "delta_accuracy" in res.overall_val_metrics
            assert "n_val_rows" in res.overall_val_metrics

    assert _sha256_bytes(manifest.parquet_path) == pq_hash_before
    assert load_split_manifest(tmp_path / "ds_29" / "splits" / "manifest.json").content_hash == manifest_hash_before
    assert np.allclose(adapter.predict_proba(X_check), base_probs_before)
    assert VaultAccess(ledger_path=data_dir / "vault_ledger.db").audit_log == []


def test_c5_subprocess_vs_in_process_timing_and_determinism(tmp_path: Path) -> None:
    clear_run_state()
    manifest, settings = _make_tiny_dataset(tmp_path, n_rows=360, seed=41)
    adapter = _fit_tiny_logreg(manifest, settings, seed=41)
    app_cfg_inproc = _make_test_app_settings(tmp_path, repair_time_limit_sec=60.0, repair_isolation="inproc")
    assert app_cfg_inproc.repair_isolation == "inproc"
    action = DEFAULT_REGISTRY.get("subgroup_reweight").to_action(FailureType.SUBGROUP_DROP, {"multiplier": 2.0})

    # In-process via repair_isolation="inproc" setting & determinism (2 identical runs)
    r_in_1 = execute_repair(
        action,
        adapter,
        manifest,
        settings,
        target_group="group=B",
        app_settings=app_cfg_inproc,
        seed=41,
        n_jobs=1,
        run_state=RepairRunState(),
    )
    r_in_2 = execute_repair(
        action,
        adapter,
        manifest,
        settings,
        target_group="group=B",
        app_settings=app_cfg_inproc,
        seed=41,
        n_jobs=1,
        run_state=RepairRunState(),
    )
    assert r_in_1.status == RepairStatus.OK
    assert r_in_1.parameters["execution_mode"] == "cooperative_in_process"
    assert r_in_1.target_val_metrics == r_in_2.target_val_metrics
    assert r_in_1.overall_val_metrics == r_in_2.overall_val_metrics
    assert r_in_1.per_group_val_metrics == r_in_2.per_group_val_metrics
    assert r_in_1.what_changed == r_in_2.what_changed

    # Worker subprocess timing & determinism (same numerical metrics as in-process!)
    app_cfg_proc = _make_test_app_settings(tmp_path, repair_time_limit_sec=60.0, repair_isolation="process")
    r_sub = execute_repair(
        action,
        adapter,
        manifest,
        settings,
        target_group="group=B",
        app_settings=app_cfg_proc,
        seed=41,
        n_jobs=1,
        run_state=RepairRunState(),
    )
    assert r_sub.status == RepairStatus.OK
    assert r_sub.parameters["execution_mode"] == "subprocess"
    assert r_sub.parameters["worker_startup_sec"] >= 0.0
    assert r_sub.parameters["repair_work_sec"] >= 0.0
    assert r_sub.target_val_metrics == r_in_1.target_val_metrics
    assert r_sub.overall_val_metrics == r_in_1.overall_val_metrics
    assert r_sub.per_group_val_metrics == r_in_1.per_group_val_metrics

    overhead = r_sub.time_cost_sec - r_in_1.time_cost_sec
    print(
        f"\n[C5 timing] inproc={r_in_1.time_cost_sec:.3f}s | "
        f"process_total={r_sub.time_cost_sec:.3f}s | "
        f"worker_startup={r_sub.parameters['worker_startup_sec']:.3f}s | "
        f"worker_repair={r_sub.parameters['repair_work_sec']:.3f}s | "
        f"overhead={overhead:+.3f}s"
    )


@pytest.mark.slow
def test_c5_longer_end_to_end_runner_smoke(tmp_path: Path) -> None:
    clear_run_state()
    manifest, settings = _make_tiny_dataset(tmp_path, n_rows=800, seed=77)
    inj = inject_subgroup_underrepresented(manifest, settings, severity=0.70, seed=77, out_dir=tmp_path / "inj")
    adapter = _fit_tiny_logreg(manifest, settings, seed=77)
    app_cfg = _make_test_app_settings(tmp_path, repair_time_limit_sec=60.0, repair_max_attempts=12)

    db_url = f"sqlite:///{(tmp_path / 'smoke.db').as_posix()}"
    command.upgrade(build_alembic_config(db_url), "head")
    eng = get_engine(db_url=db_url)
    pub_ov = {SplitName.TRAIN: inj.split_parquet_overrides[SplitName.TRAIN]}

    try:
        with get_session(engine=eng) as session:
            repo = Repository(session)
            ds = repo.create_dataset(
                name="smoke_c5",
                source="upload",
                parquet_path=str(manifest.parquet_path),
                row_count=800,
                col_count=5,
                settings_json=json.loads(settings.model_dump_json()),
            )
            mdl = repo.create_model(
                dataset_id=ds.id,
                name="logreg_smoke",
                model_family="sklearn",
                adapter_level="refittable",
                task_type="classification",
                artifact_path=str(tmp_path / "smoke.pkl"),
                library_versions_json={"scikit-learn": "1.9"},
            )
            run_rec = repo.create_run(dataset_id=ds.id, model_id=mdl.id, status="running")

            for rep in DEFAULT_REGISTRY.list_all():
                res = execute_repair(
                    rep.to_action(rep.targets[0]),
                    adapter,
                    manifest,
                    settings,
                    run_id=run_rec.id,
                    repo=repo,
                    target_group="group=B"
                    if (rep.targets[0] == FailureType.SUBGROUP_DROP or rep.name == "resample_subgroup")
                    else None,
                    split_parquet_overrides=pub_ov,
                    app_settings=app_cfg,
                    seed=77,
                    n_jobs=1,
                    prefer_subprocess=True,
                )
                assert res.parameters["execution_mode"] == "subprocess"
                assert res.status in {RepairStatus.OK, RepairStatus.SKIPPED}

            steps = repo.list_steps(run_rec.id)
            assert len(steps) == len(DEFAULT_REGISTRY)
    finally:
        eng.dispose()
