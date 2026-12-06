"""End-to-end Group F tests for `run_repair_pipeline` (S1-S6 + M2 contracts)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy.orm import Session

from alembic import command
from modelmedic.adapters.base import ModelAdapter
from modelmedic.adapters.sklearn_adapter import SklearnAdapter
from modelmedic.api.event_bus import EventBus
from modelmedic.api.main import create_app
from modelmedic.chooser import STOP_ACTION_ID, ActionSpec, SmartChooser
from modelmedic.data.io import ROW_ID_COL, ingest_to_parquet
from modelmedic.data.settings_loader import AppSettings
from modelmedic.data.splits import (
    VaultAccess,
    create_four_way_split,
    load_split_lazy,
    verify_split_integrity,
)
from modelmedic.db.engine import build_alembic_config, get_engine
from modelmedic.db.repository import Repository
from modelmedic.injectors.data_shift import inject_data_shift_tilt
from modelmedic.injectors.noisy_labels import inject_noisy_labels
from modelmedic.injectors.subgroup_drop import (
    inject_subgroup_drop,
    inject_subgroup_underrepresented,
)
from modelmedic.pipeline import (
    PipelineStatus,
    clear_pipeline_cache,
    run_repair_pipeline,
)
from modelmedic.repairs.base import BaseRepair
from modelmedic.repairs.registry import DEFAULT_REGISTRY, RepairRegistry
from modelmedic.types import (
    AdapterLevel,
    ChooserContext,
    ChooserDecision,
    DatasetSettings,
    FailureType,
    ModelMetadata,
    RepairResult,
    RepairStatus,
    SplitManifest,
    SplitName,
    TaskType,
)
from modelmedic.verifier import record_approval


class _BlackBoxWrapperAdapter(ModelAdapter):
    """Test BLACK_BOX wrapper around a fitted SklearnAdapter."""

    def __init__(self, inner: SklearnAdapter) -> None:
        super().__init__(inner.metadata.model_copy(update={"adapter_level": AdapterLevel.BLACK_BOX}))
        self._inner = inner

    @property
    def classes_(self) -> np.ndarray:
        return self._inner.classes_

    @property
    def n_features(self) -> int:
        return self._inner.n_features

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._inner.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._inner.predict_proba(X)

    def fit(
        self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> ModelAdapter:
        raise NotImplementedError("Black-box adapter cannot refit.")

    def clone_unfitted(self) -> ModelAdapter:
        raise NotImplementedError("Black-box adapter cannot clone.")


def _make_dataset_and_model(
    root: Path,
    *,
    seed: int = 42,
    n_rows: int = 900,
    inject_fn: str = "clean",
) -> tuple[SplitManifest, DatasetSettings, SklearnAdapter, dict[SplitName, Path]]:
    ds_dir = root / f"ds_{inject_fn}_{seed}"
    ds_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    x2 = rng.normal(size=n_rows)
    group = rng.choice(["A", "B"], size=n_rows, p=[0.65, 0.35])
    if inject_fn == "clean":
        logit = x0 + 0.9 * x1 + 0.2 * x2 + np.where(group == "B", 0.15, 0.0)
    else:
        logit = np.where(group == "A", x0 + 0.9 * x1 + 0.2 * x2, -1.2 * x0 + 0.9 * x1 + 0.2 * x2)
    y = (logit > 0.0).astype(int)
    df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "group": group, "target": y})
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
    inj_dir = ds_dir / "inj"
    if inject_fn == "underrep":
        inj = inject_subgroup_underrepresented(
            manifest, settings, severity=0.85, seed=seed, out_dir=inj_dir, target_group="B"
        )
        overrides = inj.split_parquet_overrides
    elif inject_fn == "noise30":
        inj = inject_noisy_labels(manifest, settings, severity=0.30, seed=seed, out_dir=inj_dir)
        overrides = inj.split_parquet_overrides
    elif inject_fn == "tilt":
        inj = inject_data_shift_tilt(manifest, settings, severity=0.70, seed=seed, out_dir=inj_dir)
        overrides = inj.split_parquet_overrides
    elif inject_fn == "flip60":
        inj = inject_subgroup_drop(
            manifest, settings, severity=0.60, seed=seed, out_dir=inj_dir, mode="label_flip", target_group="B"
        )
        overrides = inj.split_parquet_overrides

    if SplitName.TRAIN in overrides:
        train_df = pl.read_parquet(overrides[SplitName.TRAIN]).sort(ROW_ID_COL).to_pandas()
    else:
        train_df = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()

    feat_cols = ["x0", "x1", "x2", "group"]
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["x0", "x1", "x2"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["group"]),
        ]
    )
    pipe = Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=500, random_state=seed))])
    pipe.fit(train_df[feat_cols], train_df["target"].to_numpy())
    meta = ModelMetadata(
        model_family="sklearn",
        adapter_level=AdapterLevel.REFITTABLE,
        task_type=TaskType.CLASSIFICATION,
        feature_names=feat_cols,
    )
    adapter = SklearnAdapter(pipe, metadata=meta)
    return manifest, settings, adapter, overrides


def _app_settings(tmp_path: Path, **kwargs: Any) -> AppSettings:
    defaults: dict[str, Any] = {
        "data_dir": tmp_path / "app_data",
        "memory_limit_mb": 512,
        "mlflow_uri": f"file:///{(tmp_path / 'mlruns').as_posix()}",
        "DATABASE_URL": "mysql+pymysql://secretuser:supersecret@localhost:3306/modelmedic",
        "repair_isolation": "inproc",
        "repair_max_attempts": 2,
        "chooser_policy": "fixed_playbook",
        "verifier_bootstrap_resamples": 30,
        "detector_subgroup_bootstrap_resamples": 30,
        "detector_subgroup_max_resamples": 200,
        "detector_noise_k_folds": 2,
        "detector_shap_max_rows": 50,
        "detector_perm_max_rows": 50,
        "detector_perm_repeats": 2,
    }
    defaults.update(kwargs)
    return AppSettings(**defaults)


def test_e2e_s1_to_s5_and_contracts(tmp_path: Path) -> None:
    clear_pipeline_cache()
    db_path = tmp_path / "e2e.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    cfg = build_alembic_config(db_url)
    command.upgrade(cfg, "head")
    eng = get_engine(db_url=db_url)
    event_bus = EventBus(engine=None)

    reports: dict[str, dict[str, Any]] = {}

    # S1: subgroup underrepresented (refittable)
    m1, s1, a1, ov1 = _make_dataset_and_model(tmp_path, seed=42, inject_fn="underrep")
    ledger1 = VaultAccess(ledger_path=tmp_path / "ledger1.db")
    app1 = _app_settings(tmp_path)
    base_val_preds = a1.predict(
        load_split_lazy(m1, SplitName.VALIDATION).sort(ROW_ID_COL).collect().to_pandas()[["x0", "x1", "x2", "group"]]
    )
    orig_hash1 = m1.content_hash

    with Session(eng) as session:
        repo1 = Repository(session)
        res1 = run_repair_pipeline(
            a1,
            m1,
            s1,
            run_id=101,
            app_settings=app1,
            repo=repo1,
            event_bus=event_bus,
            verifier_token=ledger1,
            split_parquet_overrides=ov1,
        )
        session.commit()

        # Verify DB persistence & idempotent second call (zero additional VAULT reads)
        run_row = repo1.get_run(101)
        assert run_row is not None
        assert len(repo1.list_steps(101)) >= 4
        audit_before = len(ledger1.audit_log)
        assert audit_before <= 1

        res1_repeat = run_repair_pipeline(
            a1,
            m1,
            s1,
            run_id=101,
            app_settings=app1,
            repo=repo1,
            verifier_token=ledger1,
            split_parquet_overrides=ov1,
        )
        assert res1_repeat.model_dump() == res1.model_dump()
        assert len(ledger1.audit_log) == audit_before

        # If accepted, verify awaiting approval (not deployed) and human record_approval works
        if res1.status == PipelineStatus.ACCEPTED_AWAITING_APPROVAL:
            assert run_row.status == "awaiting_approval"
            record_approval(repo1, 101, "approved", "reviewer_1", notes="LGTM")
            session.commit()
            assert repo1.get_run(101).status == "completed"  # type: ignore[union-attr]

    # Original adapter & manifest hash untouched
    after_val_preds = a1.predict(
        load_split_lazy(m1, SplitName.VALIDATION).sort(ROW_ID_COL).collect().to_pandas()[["x0", "x1", "x2", "group"]]
    )
    assert np.array_equal(base_val_preds, after_val_preds)
    assert m1.content_hash == orig_hash1
    assert verify_split_integrity(m1) is True

    # SSE endpoint validity check for emitted RunEvents
    api_app = create_app(engine=eng, event_bus=event_bus)
    sse_res = TestClient(api_app).get("/api/runs/101/events")
    assert sse_res.status_code == 200
    assert "run_started" in sse_res.text and "run_finished" in sse_res.text
    assert "supersecret" not in sse_res.text

    reports["S1"] = {
        "status": res1.status.value,
        "attempts": [(a.action_id, a.status.value, a.reward) for a in res1.attempts],
        "stop_reason": res1.stop_reason,
        "ver": res1.verification_result.model_dump() if res1.verification_result else None,
    }
    assert res1.attempts
    assert res1.status in {
        PipelineStatus.ACCEPTED_AWAITING_APPROVAL,
        PipelineStatus.NO_SAFE_REPAIR_ORIGINAL_KEPT,
    }

    # S2: 30% noisy labels
    m2, s2, a2, ov2 = _make_dataset_and_model(tmp_path, seed=43, inject_fn="noise30")
    ledger2 = VaultAccess(ledger_path=tmp_path / "ledger2.db")
    res2 = run_repair_pipeline(
        a2, m2, s2, run_id=102, app_settings=app1, verifier_token=ledger2, split_parquet_overrides=ov2
    )
    assert res2.attempts
    assert len(ledger2.audit_log) <= 1
    reports["S2"] = {
        "status": res2.status.value,
        "attempts": [(a.action_id, a.status.value, a.reward) for a in res2.attempts],
        "stop_reason": res2.stop_reason,
        "ver": res2.verification_result.model_dump() if res2.verification_result else None,
    }

    # S3: data shift (tilt) with BLACK-BOX adapter -> only black-box repairs tried
    m3, s3, a3_raw, ov3 = _make_dataset_and_model(tmp_path, seed=44, inject_fn="tilt")
    a3_bb = _BlackBoxWrapperAdapter(a3_raw)
    ledger3 = VaultAccess(ledger_path=tmp_path / "ledger3.db")
    res3 = run_repair_pipeline(
        a3_bb, m3, s3, run_id=103, app_settings=app1, verifier_token=ledger3, split_parquet_overrides=ov3
    )
    for att in res3.attempts:
        assert att.repair_name == "threshold_postprocess"
    assert len(ledger3.audit_log) <= 1
    reports["S3"] = {
        "status": res3.status.value,
        "attempts": [(a.action_id, a.status.value, a.reward) for a in res3.attempts],
        "stop_reason": res3.stop_reason,
        "ver": res3.verification_result.model_dump() if res3.verification_result else None,
    }

    # S4: clean data -> NO_FAILURE_DETECTED, zero vault reads
    m4, s4, a4, ov4 = _make_dataset_and_model(tmp_path, seed=45, n_rows=450, inject_fn="clean")
    ledger4 = VaultAccess(ledger_path=tmp_path / "ledger4.db")
    res4 = run_repair_pipeline(
        a4, m4, s4, run_id=104, app_settings=app1, verifier_token=ledger4, split_parquet_overrides=ov4
    )
    assert res4.status in {
        PipelineStatus.NO_FAILURE_DETECTED,
        PipelineStatus.NO_SAFE_REPAIR_ORIGINAL_KEPT,
    }
    assert res4.submitted_candidate_id is None
    assert len(ledger4.audit_log) == 0
    reports["S4"] = {
        "status": res4.status.value,
        "attempts": [],
        "stop_reason": res4.stop_reason,
        "ver": None,
    }

    # S5: subgroup label flip at 0.60 (unrecoverable) -> NO_SAFE_REPAIR_ORIGINAL_KEPT
    m5, s5, a5, ov5 = _make_dataset_and_model(tmp_path, seed=46, n_rows=450, inject_fn="flip60")
    ledger5 = VaultAccess(ledger_path=tmp_path / "ledger5.db")
    res5 = run_repair_pipeline(
        a5,
        m5,
        s5,
        run_id=105,
        app_settings=_app_settings(tmp_path, repair_max_attempts=1),
        verifier_token=ledger5,
        split_parquet_overrides=ov5,
    )
    assert res5.status == PipelineStatus.NO_SAFE_REPAIR_ORIGINAL_KEPT
    assert len(ledger5.audit_log) <= 1
    reports["S5"] = {
        "status": res5.status.value,
        "attempts": [(a.action_id, a.status.value, a.reward) for a in res5.attempts],
        "stop_reason": res5.stop_reason,
        "ver": res5.verification_result.model_dump() if res5.verification_result else None,
    }

    print("\n=== E2E S1-S5 REPORT ===")
    print(json.dumps(reports, indent=2))
    eng.dispose()


class _CrashingRepair(BaseRepair):
    @property
    def name(self) -> str:
        return "crashing_repair"

    @property
    def targets(self) -> tuple[FailureType, ...]:
        return (FailureType.SUBGROUP_DROP,)

    @property
    def required_level(self) -> AdapterLevel:
        return AdapterLevel.REFITTABLE

    @property
    def parameters(self) -> dict[str, dict[str, Any]]:
        return {}

    def _apply_impl(self, *args: Any, **kwargs: Any) -> RepairResult:
        raise RuntimeError("boom secret=my_api_key")


class _TimeoutRepair(BaseRepair):
    @property
    def name(self) -> str:
        return "timeout_repair"

    @property
    def targets(self) -> tuple[FailureType, ...]:
        return (FailureType.SUBGROUP_DROP,)

    @property
    def required_level(self) -> AdapterLevel:
        return AdapterLevel.REFITTABLE

    @property
    def parameters(self) -> dict[str, dict[str, Any]]:
        return {}

    def _apply_impl(self, *args: Any, **kwargs: Any) -> RepairResult:
        raise TimeoutError("timeout after 5.0s")


class _ScriptedChooser:
    """External Chooser-protocol object to verify plug-in chooser injection."""

    def __init__(self, script: list[str]) -> None:
        self._script = list(script)
        self.updates: list[tuple[str, float]] = []

    def select_action(
        self, context: ChooserContext, available: Sequence[ActionSpec]
    ) -> ChooserDecision:
        avail_ids = {s.action_id for s in available}
        while self._script:
            cand = self._script.pop(0)
            if cand in avail_ids:
                return ChooserDecision(selected_repair=cand, expected_reward=0.1)
        return ChooserDecision(selected_repair=STOP_ACTION_ID, expected_reward=0.0)

    def update(self, context: ChooserContext, action: str | ActionSpec, reward: float) -> None:
        aid = action.action_id if isinstance(action, ActionSpec) else action
        self.updates.append((aid, reward))


def test_e2e_s6_fault_injection_and_chooser_arms(tmp_path: Path) -> None:
    clear_pipeline_cache()
    m, s, a, ov = _make_dataset_and_model(tmp_path, seed=55, n_rows=450, inject_fn="underrep")

    # S6: one repair raises, one times out -> loop continues and finishes safely
    reg = RepairRegistry()
    reg.register(_CrashingRepair())
    reg.register(_TimeoutRepair())
    for r in DEFAULT_REGISTRY.list_all():
        reg.register(r)

    injected_chooser = _ScriptedChooser(["crashing_repair", "timeout_repair", STOP_ACTION_ID])
    s6_app = _app_settings(tmp_path, detector_min_group_size=10, repair_threshold_min_val_rows=10)
    res_s6 = run_repair_pipeline(
        a,
        m,
        s,
        run_id="s6_fault",
        app_settings=s6_app,
        chooser=injected_chooser,
        registry=reg,
        split_parquet_overrides=ov,
    )
    assert res_s6.status == PipelineStatus.NO_SAFE_REPAIR_ORIGINAL_KEPT
    assert [att.action_id for att in res_s6.attempts] == ["crashing_repair", "timeout_repair"]
    print("S6_ATTEMPTS:", [(att.action_id, att.status.value, att.reason) for att in res_s6.attempts])
    assert all(att.status == RepairStatus.FAILED for att in res_s6.attempts)
    assert "my_api_key" not in res_s6.attempts[0].reason
    assert len(injected_chooser.updates) == 2

    weights_path = SmartChooser(seed=42).save_version(tmp_path / "smart_arm.json")
    res_smart = run_repair_pipeline(
        a,
        m,
        s,
        run_id="arm_smart_loaded",
        app_settings=_app_settings(
            tmp_path,
            chooser_policy="smart",
            chooser_weights_path=weights_path,
            repair_max_attempts=1,
            detector_min_group_size=10,
            repair_threshold_min_val_rows=10,
        ),
        split_parquet_overrides=ov,
    )
    assert res_smart.chooser_used == "smart:linucb"


@pytest.mark.slow
def test_e2e_chooser_arms_slow(tmp_path: Path) -> None:
    """Exercise fallback playbook and random chooser arms in full pipeline."""
    clear_pipeline_cache()
    m, s, a, ov = _make_dataset_and_model(tmp_path, seed=55, n_rows=450, inject_fn="underrep")
    res_fallback = run_repair_pipeline(
        a,
        m,
        s,
        run_id="arm_smart_fallback_slow",
        app_settings=_app_settings(
            tmp_path,
            chooser_policy="smart",
            repair_max_attempts=1,
            detector_min_group_size=10,
            repair_threshold_min_val_rows=10,
        ),
        split_parquet_overrides=ov,
    )
    assert res_fallback.chooser_used == "fixed_playbook_fallback"

    res_rand = run_repair_pipeline(
        a,
        m,
        s,
        run_id="arm_random_slow",
        app_settings=_app_settings(
            tmp_path,
            chooser_policy="random",
            repair_max_attempts=1,
            detector_min_group_size=10,
            repair_threshold_min_val_rows=10,
        ),
        split_parquet_overrides=ov,
    )
    assert res_rand.chooser_used == "random"


@pytest.mark.slow
def test_e2e_s1_s2_s3_20k_playbook_and_smart(tmp_path: Path) -> None:
    """Re-run S1, S2, S3 at 20,000 rows with fixed_playbook and smart chooser across 3 seeds each."""
    clear_pipeline_cache()
    weights_path = SmartChooser(seed=42).save_version(tmp_path / "smart_20k.json")
    seeds = (42, 43, 44)
    scenarios = (
        ("S1_underrep", "underrep", False),
        ("S2_noise30", "noise30", False),
        ("S3_tilt_bb", "tilt", True),
    )

    summary_rows: list[dict[str, Any]] = []
    run_counter = 1000
    for sc_name, inject_fn, is_black_box in scenarios:
        for seed in seeds:
            ds_root = tmp_path / f"{sc_name}_{seed}"
            manifest, ds_settings, adapter_raw, ov = _make_dataset_and_model(
                ds_root, seed=seed, n_rows=20_000, inject_fn=inject_fn
            )
            adapter: ModelAdapter = (
                _BlackBoxWrapperAdapter(adapter_raw) if is_black_box else adapter_raw
            )
            for policy in ("fixed_playbook", "smart"):
                run_counter += 1
                ledger = VaultAccess(ledger_path=ds_root / f"ledger_{policy}.db")
                app_cfg = _app_settings(
                    ds_root / f"app_{policy}",
                    chooser_policy=policy,
                    chooser_weights_path=weights_path if policy == "smart" else None,
                    repair_max_attempts=3,
                    verifier_bootstrap_resamples=100,
                    detector_shap_max_rows=100,
                    detector_perm_max_rows=200,
                    detector_perm_repeats=2,
                )
                res = run_repair_pipeline(
                    adapter,
                    manifest,
                    ds_settings,
                    run_id=run_counter,
                    app_settings=app_cfg,
                    verifier_token=ledger,
                    split_parquet_overrides=ov,
                )
                assert len(ledger.audit_log) <= 1
                assert res.status in {
                    PipelineStatus.ACCEPTED_AWAITING_APPROVAL,
                    PipelineStatus.NO_SAFE_REPAIR_ORIGINAL_KEPT,
                    PipelineStatus.NO_FAILURE_DETECTED,
                }
                ver = res.verification_result
                summary_rows.append(
                    {
                        "scenario": sc_name,
                        "seed": seed,
                        "policy": policy,
                        "status": res.status.value,
                        "attempts": [
                            (a.action_id, a.status.value, round(a.reward, 4))
                            for a in res.attempts
                        ],
                        "stop_reason": res.stop_reason,
                        "verifier_accepted": ver.accepted if ver else None,
                        "targeted_gain": round(ver.targeted_gain, 4) if ver else None,
                        "harm_elsewhere": round(ver.harm_elsewhere, 4) if ver else None,
                        "ci": (
                            [round(ver.confidence_interval.lower, 4), round(ver.confidence_interval.upper, 4)]
                            if ver
                            else None
                        ),
                        "verifier_reason": ver.reason if ver else None,
                    }
                )

    print("\n=== E2E 20K S1-S3 REPORT ===")
    print(json.dumps(summary_rows, indent=2))
