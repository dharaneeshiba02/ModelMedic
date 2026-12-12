"""Tests for Group D (verifier/evaluator.py, critic.py, stop_rules.py) & Verifier Calibration."""

from __future__ import annotations

import json
import logging
import multiprocessing
import threading
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import pytest
import xgboost as xgb
from alembic.config import Config
from alembic.script import ScriptDirectory
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_digits
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from alembic import command
from modelmedic.adapters.base import ModelAdapter
from modelmedic.adapters.sklearn_adapter import SklearnAdapter
from modelmedic.data.io import ROW_ID_COL, ingest_to_parquet
from modelmedic.data.settings_loader import AppSettings, load_app_settings
from modelmedic.data.splits import (
    VaultAccess,
    VaultAlreadyUsedError,
    create_four_way_split,
    to_public_manifest,
)
from modelmedic.db.engine import build_alembic_config, get_engine, get_session
from modelmedic.db.repository import Repository
from modelmedic.injectors.noisy_labels import inject_noisy_labels
from modelmedic.injectors.subgroup_drop import inject_subgroup_underrepresented
from modelmedic.repairs.noise_repairs import DownweightNoiseRepair
from modelmedic.repairs.subgroup_repairs import GroupBalanceRepair, SubgroupReweightRepair
from modelmedic.types import (
    AdapterLevel,
    DatasetSettings,
    FailureType,
    Finding,
    ModelMetadata,
    RepairResult,
    RepairStatus,
    SplitManifest,
    SplitName,
    TaskType,
    VerificationResult,
)
from modelmedic.verifier import (
    StopReason,
    check_stop_rules,
    mark_run_awaiting_approval,
    record_approval,
    run_critic_checks,
    verify_repair,
)

# ---------------------------------------------------------------------------
# Helpers & Picklable Process Race Adapters/Worker
# ---------------------------------------------------------------------------


def _make_verifier_app_settings(tmp_path: Path, **overrides: Any) -> AppSettings:
    env_file = tmp_path / "verifier_app.env"
    env_file.write_text(
        "\n".join(
            [
                "MEMORY_LIMIT_MB=1024",
                f"DATA_DIR={(tmp_path / 'data').as_posix()}",
                f"MLFLOW_URI={(tmp_path / 'mlruns').as_posix()}",
                "DATABASE_URL=mysql+pymysql://alice:SuperSecretPw@localhost:3306/modelmedic",
                "N_JOBS=1",
                f"DETECTOR_MIN_GROUP_SIZE={overrides.get('detector_min_group_size', 30)}",
                f"VERIFIER_MIN_GAIN_MARGIN={overrides.get('verifier_min_gain_margin', 0.01)}",
                f"VERIFIER_MAX_HARM_TOLERANCE={overrides.get('verifier_max_harm_tolerance', 0.02)}",
                f"VERIFIER_BOOTSTRAP_RESAMPLES={overrides.get('verifier_bootstrap_resamples', 200)}",
                f"VERIFIER_HARM_MODE={overrides.get('verifier_harm_mode', 'point')}",
                f"STOP_TARGET_METRIC_VALUE={overrides.get('stop_target_metric_value', 0.95)}",
                f"STOP_PATIENCE={overrides.get('stop_patience', 3)}",
                f"STOP_TIME_CAP_SEC={overrides.get('stop_time_cap_sec', 1800.0)}",
                f"REPAIR_MAX_ATTEMPTS={overrides.get('repair_max_attempts', 10)}",
                f"REPAIR_ISOLATION={overrides.get('repair_isolation', 'inproc')}",
            ]
        ),
        encoding="utf-8",
    )
    return load_app_settings(env_file=env_file)


class _DeterministicRuleAdapter(ModelAdapter):
    """Picklable deterministic adapter for controlled Verifier unit & process concurrency tests."""

    def __init__(self, metadata: ModelMetadata, *, target_rule: str = "x0", bias: float = 0.0) -> None:
        super().__init__(metadata)
        self._classes = np.array([0, 1])
        self._target_rule = target_rule
        self._bias = bias

    @property
    def classes_(self) -> np.ndarray:
        return self._classes

    @property
    def n_features(self) -> int:
        return len(self.metadata.feature_names or ["x0", "x1", "group"])

    def predict_proba(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        df = X.to_pandas() if isinstance(X, pl.DataFrame) else X
        if self._target_rule == "always_one":
            p1 = np.full(len(df), 0.9, dtype=np.float64)
        elif self._target_rule == "always_zero":
            p1 = np.full(len(df), 0.1, dtype=np.float64)
        elif self._target_rule == "fix_group_b_only":
            g = df["group"].to_numpy()
            x0 = df["x0"].to_numpy(dtype=np.float64)
            logits = np.where(g == "B", 2.0 * x0, 2.0 * x0) + self._bias
            p1 = 1.0 / (1.0 + np.exp(-logits))
        elif self._target_rule == "fix_b_hurt_a":
            g = df["group"].to_numpy()
            x0 = df["x0"].to_numpy(dtype=np.float64)
            # Good on B, inverted on A -> huge harm elsewhere
            logits = np.where(g == "B", 3.0 * x0, -3.0 * x0)
            p1 = 1.0 / (1.0 + np.exp(-logits))
        elif self._target_rule == "broken_b":
            g = df["group"].to_numpy()
            x0 = df["x0"].to_numpy(dtype=np.float64)
            logits = np.where(g == "B", -2.0 * x0, 2.0 * x0)
            p1 = 1.0 / (1.0 + np.exp(-logits))
        else:
            x0 = df["x0"].to_numpy(dtype=np.float64)
            p1 = 1.0 / (1.0 + np.exp(-2.0 * x0 + self._bias))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        return self._classes[np.argmax(self.predict_proba(X), axis=1)]


def _process_race_worker(
    orig: ModelAdapter,
    cand: ModelAdapter,
    manifest: SplitManifest,
    settings: DatasetSettings,
    run_id: str,
    ledger_path_str: str,
    app_cfg: AppSettings,
    barrier: Any,
    out_path_str: str,
) -> None:
    vault_token = VaultAccess(ledger_path=Path(ledger_path_str))
    barrier.wait(timeout=15.0)
    res = verify_repair(
        orig,
        cand,
        manifest,
        settings,
        run_id=run_id,
        vault_access=vault_token,
        app_settings=app_cfg,
    )
    Path(out_path_str).write_text(res.model_dump_json(), encoding="utf-8")


def _make_subgroup_split_dataset(
    tmp_path: Path,
    *,
    n_rows: int = 1800,
    p_group_b: float = 0.25,
    seed: int = 42,
    tag: str = "sub",
) -> tuple[SplitManifest, DatasetSettings]:
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    group = rng.choice(["A", "B"], size=n_rows, p=[1.0 - p_group_b, p_group_b])
    y = (x0 > 0.0).astype(int)
    raw_df = pd.DataFrame({"x0": x0, "x1": x1, "group": group, "target": y})
    ds_dir = tmp_path / f"ds_{tag}_{seed}"
    ds_dir.mkdir(parents=True, exist_ok=True)
    pq_raw = ds_dir / "raw.parquet"
    raw_df.to_parquet(pq_raw, index=False)
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["group"],
        task_type=TaskType.CLASSIFICATION,
    )
    pq_path, _ = ingest_to_parquet(pq_raw, ds_dir / "ingested", settings=settings)
    manifest = create_four_way_split(pq_path, settings, ds_dir / "splits", seed=seed)
    return manifest, settings


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * float(np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _fit_calibration_adapter(
    train_df: pd.DataFrame,
    settings: DatasetSettings,
    family: str,
    seed: int,
) -> SklearnAdapter:
    excluded = {ROW_ID_COL, settings.target_column}
    if settings.id_column:
        excluded.add(settings.id_column)
    feat_cols = [c for c in train_df.columns if c not in excluded]
    X_tr = train_df[feat_cols]
    y_tr = train_df[settings.target_column].to_numpy()
    num_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(X_tr[c])]
    cat_cols = [c for c in feat_cols if c not in num_cols]
    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(("num", StandardScaler(), num_cols))
    if cat_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))
    pre = ColumnTransformer(transformers, remainder="drop")

    fam_meta: str = "sklearn"
    if family == "logreg":
        clf: Any = LogisticRegression(max_iter=350, random_state=seed)
    elif family == "random_forest":
        clf = RandomForestClassifier(n_estimators=25, max_depth=7, random_state=seed, n_jobs=1)
    elif family == "hist_gbm":
        clf = HistGradientBoostingClassifier(max_iter=40, max_depth=5, random_state=seed)
    elif family == "xgboost":
        fam_meta = "xgboost"
        clf = xgb.XGBClassifier(
            n_estimators=25, max_depth=4, learning_rate=0.1, random_state=seed, n_jobs=1, eval_metric="logloss"
        )
    elif family == "lightgbm":
        fam_meta = "lightgbm"
        clf = lgb.LGBMClassifier(
            n_estimators=25, max_depth=5, learning_rate=0.1, random_state=seed, n_jobs=1, verbose=-1
        )
    else:
        raise ValueError(f"Unknown model family {family}")

    pipe = Pipeline([("pre", pre), ("clf", clf)])
    pipe.fit(X_tr, y_tr)
    meta = ModelMetadata(
        model_family=fam_meta,  # type: ignore[arg-type]
        adapter_level=AdapterLevel.REFITTABLE,
        task_type=TaskType.CLASSIFICATION,
        feature_names=feat_cols,
    )
    return SklearnAdapter(pipe, meta)


def _load_train_val(manifest: SplitManifest) -> tuple[pd.DataFrame, pd.DataFrame]:
    pub = to_public_manifest(manifest)
    tr = (
        pl.scan_parquet(pub.parquet_path)
        .join(pl.scan_parquet(pub.train_idx_path), on=ROW_ID_COL, how="inner")
        .sort(ROW_ID_COL)
        .collect()
        .to_pandas()
    )
    va = (
        pl.scan_parquet(pub.parquet_path)
        .join(pl.scan_parquet(pub.val_idx_path), on=ROW_ID_COL, how="inner")
        .sort(ROW_ID_COL)
        .collect()
        .to_pandas()
    )
    return tr, va


def _build_calibration_dataset(
    ds_name: str,
    seed: int,
    root: Path,
    *,
    ratios: tuple[float, float, float, float] = (0.60, 0.15, 0.10, 0.15),
) -> tuple[SplitManifest, DatasetSettings]:
    ds_dir = root / f"{ds_name}_s{seed}_v{round(ratios[2] * 100)}"
    rng = np.random.default_rng(seed)
    if ds_name == "cal_synth_binary":
        n_rows = 1800
        x0 = rng.normal(size=n_rows)
        x1 = rng.normal(size=n_rows)
        x2 = rng.normal(size=n_rows)
        group = rng.choice(["A", "B"], size=n_rows, p=[0.74, 0.26])
        logit = np.where(group == "A", 1.2 * x0 + 0.9 * x1 + 0.2 * x2, -1.6 * x0 + 0.8 * x1 + 0.2 * x2)
        y = (logit + rng.normal(scale=0.35, size=n_rows) > 0.0).astype(int)
        df = pd.DataFrame({"x0": x0, "x1": x1, "x2": x2, "group": group, "target": y})
    elif ds_name == "cal_synth_income":
        n_rows = 1800
        x0 = rng.normal(size=n_rows)
        x1 = rng.normal(size=n_rows)
        x2 = rng.normal(size=n_rows)
        group = rng.choice(["A", "B"], size=n_rows, p=[0.74, 0.26])
        logit = np.where(group == "A", 0.9 * x0 + 1.1 * x1 - 0.3 * x2, -1.5 * x0 + 0.6 * x1 + 0.9 * x2)
        y = (logit + rng.normal(scale=0.35, size=n_rows) > 0.0).astype(int)
        df = pd.DataFrame({"x0": x0, "x1": x1, "x2": x2, "group": group, "target": y})
    elif ds_name == "cal_digits":
        digits = load_digits()
        X_full = digits.data.astype(np.float64)
        y_full = (digits.target % 2).astype(int)  # parity binary for uniform 2-class speed
        perm = rng.permutation(len(X_full))[:1600]
        X_sub = X_full[perm][:, :16]
        y_sub = y_full[perm]
        group = np.where(digits.target[perm] < 5, "A", "B")
        cols = {f"f{i}": X_sub[:, i] for i in range(X_sub.shape[1])}
        cols["group"] = group
        cols["target"] = y_sub
        df = pd.DataFrame(cols)
    else:
        raise ValueError(f"Unknown calibration dataset {ds_name}")

    ds_dir.mkdir(parents=True, exist_ok=True)
    raw_pq = ds_dir / "raw.parquet"
    df.to_parquet(raw_pq, index=False)
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["group"],
        task_type=TaskType.CLASSIFICATION,
    )
    pq_path, _ = ingest_to_parquet(raw_pq, ds_dir / "ingested", settings=settings)
    manifest = create_four_way_split(pq_path, settings, ds_dir / "splits", ratios=ratios, seed=seed)
    return manifest, settings


# ---------------------------------------------------------------------------
# Fast Tests: Single Read, Concurrency, Accept/Reject, Critic Veto, Stop Rules
# ---------------------------------------------------------------------------


def test_d_single_read_caching_and_thread_process_concurrency(tmp_path: Path) -> None:
    manifest, settings = _make_subgroup_split_dataset(tmp_path, n_rows=1800, p_group_b=0.25, seed=11)
    app_cfg = _make_verifier_app_settings(tmp_path, detector_min_group_size=30)
    ledger = tmp_path / "vault_ledger.db"
    vault_token = VaultAccess(ledger_path=ledger)

    meta = ModelMetadata(
        model_family="sklearn",
        adapter_level=AdapterLevel.BLACK_BOX,
        task_type=TaskType.CLASSIFICATION,
        feature_names=["x0", "x1", "group"],
    )
    orig = _DeterministicRuleAdapter(meta, target_rule="broken_b")
    cand = _DeterministicRuleAdapter(meta, target_rule="fix_group_b_only")
    finding = Finding(
        failure_type=FailureType.SUBGROUP_DROP,
        affected_group="group=B",
        evidence_numbers={"gap": 0.4},
        severity=0.4,
        sample_size=60,
        confidence_interval={"lower": 0.1, "upper": 0.6},
    )

    # 1. First read computes on VAULT; second call returns cached aggregate with ZERO extra read
    r1 = verify_repair(orig, cand, manifest, settings, run_id="run_seq_1", vault_access=vault_token, app_settings=app_cfg, finding=finding)
    r2 = verify_repair(orig, cand, manifest, settings, run_id="run_seq_1", vault_access=vault_token, app_settings=app_cfg, finding=finding)
    assert r1.accepted is True
    assert r1.cached is False
    assert r2.cached is True
    assert r2.targeted_gain == r1.targeted_gain
    assert r2.harm_elsewhere == r1.harm_elsewhere
    assert r2.confidence_interval == r1.confidence_interval
    assert sum(1 for e in vault_token.audit_log if e.run_id == "run_seq_1") == 1

    # 2. Thread concurrency race on the same run_id
    barrier = threading.Barrier(2)
    thread_results: list[VerificationResult] = []
    lock = threading.Lock()

    def _th_worker() -> None:
        tok = VaultAccess(ledger_path=ledger)
        barrier.wait(timeout=5.0)
        res = verify_repair(orig, cand, manifest, settings, run_id="run_th_race", vault_access=tok, app_settings=app_cfg, finding=finding)
        with lock:
            thread_results.append(res)

    t1 = threading.Thread(target=_th_worker)
    t2 = threading.Thread(target=_th_worker)
    t1.start()
    t2.start()
    t1.join(timeout=15.0)
    t2.join(timeout=15.0)
    assert len(thread_results) == 2
    assert sorted(r.cached for r in thread_results) == [False, True]
    assert thread_results[0].targeted_gain == thread_results[1].targeted_gain
    assert sum(1 for e in vault_token.audit_log if e.run_id == "run_th_race") == 1

    def _th_diff_or_same(cand_ad: ModelAdapter, out_list: list[VerificationResult]) -> None:
        tok = VaultAccess(ledger_path=ledger)
        barrier.wait(timeout=5.0)
        res = verify_repair(
            orig, cand_ad, manifest, settings, run_id="run_th_diff_race", vault_access=tok, app_settings=app_cfg, finding=finding
        )
        with lock:
            out_list.append(res)

    cand_alt = _DeterministicRuleAdapter(meta, target_rule="fix_group_b_only", bias=0.3)

    # Sequential different candidate for SAME run_id -> rejected without reading VAULT!
    audit_before_diff = len(vault_token.audit_log)
    r_diff = verify_repair(
        orig, cand_alt, manifest, settings, run_id="run_seq_1", vault_access=vault_token, app_settings=app_cfg, finding=finding
    )
    assert r_diff.accepted is False
    assert r_diff.cached is False
    assert "one vault verification per run: a different candidate was already verified in this run" in r_diff.reason
    assert len(vault_token.audit_log) == audit_before_diff

    # Different repair parameters for the same adapter -> different fingerprint -> rejected cleanly
    r_diff_params = verify_repair(
        orig,
        cand,
        manifest,
        settings,
        run_id="run_seq_1",
        vault_access=vault_token,
        app_settings=app_cfg,
        finding=finding,
        repair_name="subgroup_reweight",
        repair_parameters={"multiplier": 4.0},
    )
    assert r_diff_params.accepted is False
    assert "different candidate was already verified" in r_diff_params.reason
    assert len(vault_token.audit_log) == audit_before_diff

    # Thread concurrency race with TWO DIFFERENT candidates on the same run_id
    diff_thread_results: list[VerificationResult] = []
    td1 = threading.Thread(target=_th_diff_or_same, args=(cand, diff_thread_results))
    td2 = threading.Thread(target=_th_diff_or_same, args=(cand_alt, diff_thread_results))
    td1.start()
    td2.start()
    td1.join(timeout=15.0)
    td2.join(timeout=15.0)
    assert len(diff_thread_results) == 2
    assert sum(1 for e in vault_token.audit_log if e.run_id == "run_th_diff_race") == 1
    assert any("different candidate was already verified" in r.reason for r in diff_thread_results)

    # Restart simulation & diff-candidate process race moved to @pytest.mark.slow;
    # keep 2-process spawn race (p1/p2) in fast suite.
    ctx = multiprocessing.get_context("spawn")

    # 3. Cross-process concurrency race on the same run_id using spawn
    p_barrier = ctx.Barrier(2)
    out1 = tmp_path / "proc_res_1.json"
    out2 = tmp_path / "proc_res_2.json"
    p1 = ctx.Process(
        target=_process_race_worker,
        args=(orig, cand, manifest, settings, "run_proc_race", str(ledger), app_cfg, p_barrier, str(out1)),
    )
    p2 = ctx.Process(
        target=_process_race_worker,
        args=(orig, cand, manifest, settings, "run_proc_race", str(ledger), app_cfg, p_barrier, str(out2)),
    )
    p1.start()
    p2.start()
    p1.join(timeout=30.0)
    p2.join(timeout=30.0)
    try:
        assert p1.exitcode == 0 and p2.exitcode == 0
    finally:
        for p in (p1, p2):
            if p.is_alive():
                p.kill()
                p.join(timeout=2.0)
            p.close()

    pr1 = VerificationResult.model_validate_json(out1.read_text(encoding="utf-8"))
    pr2 = VerificationResult.model_validate_json(out2.read_text(encoding="utf-8"))
    assert sorted([pr1.cached, pr2.cached]) == [False, True]
    assert pr1.targeted_gain == pr2.targeted_gain
    assert pr1.accepted == pr2.accepted
    assert sum(1 for e in vault_token.audit_log if e.run_id == "run_proc_race") == 1

    # External raw VaultAccess read before verify_repair raises VaultAlreadyUsedError
    vault_token.authorize_read("ext_spent", row_count=5)
    with pytest.raises(VaultAlreadyUsedError):
        verify_repair(orig, cand, manifest, settings, run_id="ext_spent", vault_access=vault_token, app_settings=app_cfg)


def test_d_accept_reject_cases_and_critic_veto_without_vault_read(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    manifest, settings = _make_subgroup_split_dataset(tmp_path, n_rows=1800, p_group_b=0.25, seed=21)
    ledger = tmp_path / "vault_ledger.db"
    tok = VaultAccess(ledger_path=ledger)
    app_cfg = _make_verifier_app_settings(
        tmp_path,
        detector_min_group_size=30,
        verifier_min_gain_margin=0.05,
        verifier_max_harm_tolerance=0.02,
    )
    meta = ModelMetadata(
        model_family="sklearn",
        adapter_level=AdapterLevel.BLACK_BOX,
        task_type=TaskType.CLASSIFICATION,
        feature_names=["x0", "x1", "group"],
    )
    finding_b = Finding(
        failure_type=FailureType.SUBGROUP_DROP,
        affected_group="group=B",
        evidence_numbers={"gap": 0.4},
        severity=0.4,
        sample_size=60,
        confidence_interval={"lower": 0.1, "upper": 0.6},
    )

    orig = _DeterministicRuleAdapter(meta, target_rule="broken_b")

    # 1. Gain below margin (identical copy -> gain == 0.0 < 0.05)
    same_cand = _DeterministicRuleAdapter(meta, target_rule="broken_b")
    res_low = verify_repair(orig, same_cand, manifest, settings, run_id="r_low_gain", vault_access=tok, app_settings=app_cfg, finding=finding_b)
    assert res_low.accepted is False
    assert "original model is kept" in res_low.reason.lower()
    assert "margin" in res_low.reason.lower()

    # 2. Harm above tolerance (`fix_b_hurt_a`: improves B, ruins A -> harm_elsewhere >> 0.02)
    harmful = _DeterministicRuleAdapter(meta, target_rule="fix_b_hurt_a")
    res_harm = verify_repair(orig, harmful, manifest, settings, run_id="r_harm", vault_access=tok, app_settings=app_cfg, finding=finding_b)
    assert res_harm.accepted is False
    assert res_harm.harm_elsewhere > 0.02
    assert "harm elsewhere" in res_harm.reason.lower()
    assert "original model is kept" in res_harm.reason.lower()

    # 3. Bootstrap CI crossing zero (gain slightly >= margin=0.01, high disagreement noise on small flip)
    app_tight = _make_verifier_app_settings(tmp_path, detector_min_group_size=30, verifier_min_gain_margin=0.005)
    # Create an adapter that barely nudges threshold (+bias) so a few rows flip +/- with CI crossing 0
    orig_base = _DeterministicRuleAdapter(meta, target_rule="x0", bias=0.0)
    noisy_cand = _DeterministicRuleAdapter(meta, target_rule="x0", bias=0.25)
    res_ci = verify_repair(orig_base, noisy_cand, manifest, settings, run_id="r_ci_zero", vault_access=tok, app_settings=app_tight, finding=finding_b)
    assert res_ci.accepted is False
    assert res_ci.confidence_interval.lower <= 0.0
    assert "original model is kept" in res_ci.reason.lower()

    # 4. Tiny group (< detector_min_group_size) -> "insufficient vault evidence"
    app_high_min = _make_verifier_app_settings(tmp_path, detector_min_group_size=500)
    good_cand = _DeterministicRuleAdapter(meta, target_rule="fix_group_b_only")
    res_tiny = verify_repair(orig, good_cand, manifest, settings, run_id="r_tiny", vault_access=tok, app_settings=app_high_min, finding=finding_b)
    assert res_tiny.accepted is False
    assert "insufficient vault evidence" in res_tiny.reason.lower()
    assert "original model is kept" in res_tiny.reason.lower()

    # 5. Accept case (with secondary macro_f1 test too)
    res_ok = verify_repair(orig, good_cand, manifest, settings, run_id="r_accept", vault_access=tok, app_settings=app_cfg, finding=finding_b)
    assert res_ok.accepted is True
    assert res_ok.targeted_gain >= 0.05
    assert res_ok.confidence_interval.lower > 0.0
    assert res_ok.harm_elsewhere <= 0.02
    res_f1 = verify_repair(
        orig, good_cand, manifest, settings, run_id="r_accept_f1", vault_access=tok, app_settings=app_cfg, finding=finding_b, secondary_metric=True
    )
    assert res_f1.accepted is True
    assert res_f1.thresholds_used["secondary_metric_macro_f1"] == 1.0

    # Verify NO row-level vault data anywhere in VerificationResult, logs, DB/ledger, or exceptions
    with caplog.at_level(logging.DEBUG):
        verify_repair(orig, good_cand, manifest, settings, run_id="r_accept_logcheck", vault_access=tok, app_settings=app_cfg, finding=finding_b)
    dumped = res_ok.model_dump()
    assert all(isinstance(v, float) for v in dumped["vault_before"].values())
    assert all(isinstance(v, float) for v in dumped["vault_after"].values())
    assert "ROW_ID" not in json.dumps(dumped)
    assert caplog.text == ""
    _, _, stored_json = tok.get_verification_state("r_accept")
    assert stored_json is not None and "_mm_row_id" not in stored_json

    class _RaiseOnVaultCallAdapter(ModelAdapter):
        def __init__(self) -> None:
            super().__init__(meta)
            self._classes = np.array([0, 1])
            self._calls = 0

        @property
        def classes_(self) -> np.ndarray:
            return self._classes

        @property
        def n_features(self) -> int:
            return 3

        def predict_proba(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
            self._calls += 1
            if self._calls > 1:
                raise ValueError("LEAK_SENTINEL_ROW_VALUES_[123, 456]")
            return np.full((len(X), 2), 0.5)

        def predict(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
            return np.zeros(len(X), dtype=int)

    with pytest.raises(RuntimeError) as leak_exc:
        verify_repair(orig, _RaiseOnVaultCallAdapter(), manifest, settings, run_id="r_exc_leak", vault_access=tok, app_settings=app_cfg)
    assert "LEAK_SENTINEL" not in str(leak_exc.value)

    # 6. Critic vetoes MUST happen BEFORE VAULT is read (audit_log stays unchanged!)
    audit_count_before = len(tok.audit_log)

    # 6a. Candidate is original object
    veto_same = verify_repair(orig, orig, manifest, settings, run_id="r_veto_same", vault_access=tok, app_settings=app_cfg)
    assert veto_same.accepted is False
    assert "critic veto" in veto_same.reason.lower()

    # 6b. Claimed VALIDATION metrics in RepairResult mismatch independent recomputation
    fake_repair = RepairResult(
        repair_name="fake",
        candidate_adapter=good_cand,
        overall_val_metrics={"accuracy": 0.9999, "delta_accuracy": 0.50},
        time_cost_sec=0.1,
        status=RepairStatus.OK,
    )
    veto_mismatch = verify_repair(
        orig, good_cand, manifest, settings, run_id="r_veto_mismatch", vault_access=tok, app_settings=app_cfg, precheck_repair_result=fake_repair
    )
    assert veto_mismatch.accepted is False
    assert "mismatch" in veto_mismatch.reason.lower()

    # 6c. Bad probabilities (NaN / not summing to 1 / wrong shape)
    class _BadProbaAdapter(ModelAdapter):
        def __init__(self, mode: str) -> None:
            super().__init__(meta)
            self._mode = mode
            self._classes = np.array([0, 1])

        @property
        def classes_(self) -> np.ndarray:
            return self._classes

        @property
        def n_features(self) -> int:
            return 3

        def predict_proba(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
            n = len(X)
            if self._mode == "nan":
                arr = np.full((n, 2), np.nan)
                return arr
            if self._mode == "bad_sum":
                return np.full((n, 2), 0.7)
            return np.full((n, 3), 1.0 / 3.0)

        def predict(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
            return np.zeros(len(X), dtype=int)

    for mode in ("nan", "bad_sum", "bad_shape"):
        bad_rep = run_critic_checks(orig, _BadProbaAdapter(mode), manifest, settings, app_cfg)
        assert bad_rep.passed is False
        assert verify_repair(orig, _BadProbaAdapter(mode), manifest, settings, run_id=f"r_{mode}", vault_access=tok, app_settings=app_cfg).accepted is False

    # Confirm ZERO vault reads happened for any critic veto!
    assert len(tok.audit_log) == audit_count_before


def test_d_stop_rules_and_approval_db_and_alembic_single_head(tmp_path: Path) -> None:
    app_cfg = _make_verifier_app_settings(
        tmp_path,
        stop_target_metric_value=0.92,
        stop_patience=3,
        stop_time_cap_sec=100.0,
        repair_max_attempts=5,
    )
    assert app_cfg.stop_patience == 3

    def _ok_res(acc: float, delta: float) -> RepairResult:
        return RepairResult(
            repair_name="r",
            overall_val_metrics={"accuracy": acc, "delta_accuracy": delta},
            target_val_metrics={"accuracy": acc, "delta_accuracy": delta},
            time_cost_sec=1.0,
            status=RepairStatus.OK,
        )

    # 1. Target reached
    dec_t = check_stop_rules([_ok_res(0.93, 0.05)], elapsed_sec=10.0, app_settings=app_cfg)
    assert dec_t.should_stop is True
    assert dec_t.reason == StopReason.TARGET_REACHED

    # 2. Plateau over last N=3 attempts
    dec_cont = check_stop_rules([_ok_res(0.80, 0.03), _ok_res(0.79, 0.02)], elapsed_sec=10.0, app_settings=app_cfg)
    assert dec_cont.should_stop is False
    assert dec_cont.reason == StopReason.CONTINUE

    dec_plat = check_stop_rules(
        [_ok_res(0.80, 0.04), _ok_res(0.79, 0.03), _ok_res(0.78, 0.02), _ok_res(0.80, 0.04)],
        elapsed_sec=20.0,
        app_settings=app_cfg,
    )
    assert dec_plat.should_stop is True
    assert dec_plat.reason == StopReason.PLATEAU

    # 3. Hidden time cap exceeded -> only normalized time [0, 1] exposed
    dec_time = check_stop_rules([_ok_res(0.80, 0.02)], elapsed_sec=125.0, app_settings=app_cfg)
    assert dec_time.should_stop is True
    assert dec_time.reason == StopReason.TIME_CAP_EXCEEDED
    assert dec_time.normalized_time_used == 1.0

    # 4. Attempt budget exhausted & "no safe repair, original kept"
    dec_budget = check_stop_rules(
        [_ok_res(0.75, 0.01), _ok_res(0.76, 0.02), _ok_res(0.77, 0.03), _ok_res(0.78, 0.04), _ok_res(0.79, 0.05)],
        elapsed_sec=15.0,
        app_settings=app_cfg,
    )
    assert dec_budget.should_stop is True
    assert dec_budget.reason == StopReason.ATTEMPT_BUDGET_EXHAUSTED

    dec_no_safe = check_stop_rules(
        [_ok_res(0.70, 0.0), _ok_res(0.69, -0.01)],
        elapsed_sec=15.0,
        app_settings=app_cfg,
        candidate_pool_exhausted=True,
    )
    assert dec_no_safe.should_stop is True
    assert dec_no_safe.reason == StopReason.NO_SAFE_REPAIR
    assert dec_no_safe.run_status == "no_safe_repair"
    assert "original model is kept" in dec_no_safe.message.lower()

    # 5. Accepted repair -> awaiting_approval; human approval recorded separately via Alembic SQLite DB
    fake_ver = VerificationResult(
        accepted=True,
        reason="Accepted on vault evaluation.",
        targeted_gain=0.1,
        harm_elsewhere=0.0,
        confidence_interval={"lower": 0.03, "upper": 0.17},
        run_id="run_1",
        thresholds_used={"verifier_min_gain_margin": 0.01},
    )
    dec_await = check_stop_rules([_ok_res(0.85, 0.1)], elapsed_sec=12.0, app_settings=app_cfg, verification_result=fake_ver)
    assert dec_await.should_stop is True
    assert dec_await.reason == StopReason.AWAITING_APPROVAL
    assert dec_await.run_status == "awaiting_approval"

    db_url = f"sqlite:///{(tmp_path / 'approvals.db').as_posix()}"
    cfg: Config = build_alembic_config(db_url)
    script = ScriptDirectory.from_config(cfg)
    assert len(script.get_heads()) == 1
    command.upgrade(cfg, "head")
    eng = get_engine(db_url=db_url)
    try:
        with get_session(engine=eng) as session:
            repo = Repository(session)
            ds = repo.create_dataset("d", "upload", "data/d.parquet", 100, 3, {"target_column": "target"})
            mdl = repo.create_model("m", "sklearn", "refittable", "classification", "m.pkl", {}, dataset_id=ds.id)
            run = repo.create_run(ds.id, mdl.id, status="running")
            mark_run_awaiting_approval(repo, run.id, accepted_repair="subgroup_reweight", final_metrics={"accuracy": 0.88})
            assert run.status == "awaiting_approval"

            app_row = record_approval(repo, run.id, "approved", "alice", notes="Looks clean")
            assert app_row.decision == "approved"
            assert app_row.reviewer == "alice"
            assert run.status == "completed"
            assert repo.get_approval(run.id) is not None
    finally:
        eng.dispose()


def test_d2_harm_modes_and_small_group_exclusion(tmp_path: Path) -> None:
    # Build dataset with group A (majority), group B (target >= 30 vault rows), and tiny group C (< 30 vault rows)
    rng = np.random.default_rng(77)
    n_rows = 3000
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    group = rng.choice(["A", "B", "tiny"], size=n_rows, p=[0.68, 0.30, 0.02])
    y = (x0 > 0.0).astype(int)
    raw_df = pd.DataFrame({"x0": x0, "x1": x1, "group": group, "target": y})
    ds_dir = tmp_path / "ds_harm_modes"
    ds_dir.mkdir(parents=True, exist_ok=True)
    raw_pq = ds_dir / "raw.parquet"
    raw_df.to_parquet(raw_pq, index=False)
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["group"],
        task_type=TaskType.CLASSIFICATION,
    )
    pq_path, _ = ingest_to_parquet(raw_pq, ds_dir / "ingested", settings=settings)
    manifest = create_four_way_split(pq_path, settings, ds_dir / "splits", seed=77)
    tok = VaultAccess(ledger_path=tmp_path / "vault_ledger.db")

    class _HarmControlAdapter(ModelAdapter):
        def __init__(self, metadata: ModelMetadata, *, hurt_a_bias: float = 0.0, break_tiny: bool = False) -> None:
            super().__init__(metadata)
            self._classes = np.array([0, 1])
            self._hurt_a_bias = hurt_a_bias
            self._break_tiny = break_tiny

        @property
        def classes_(self) -> np.ndarray:
            return self._classes

        @property
        def n_features(self) -> int:
            return 3

        def predict_proba(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
            df = X.to_pandas() if isinstance(X, pl.DataFrame) else X
            g = df["group"].to_numpy()
            x0_arr = df["x0"].to_numpy(dtype=np.float64)
            logits = np.where(g == "B", 2.5 * x0_arr, 2.5 * x0_arr)
            if self._hurt_a_bias != 0.0:
                logits = np.where(g == "A", 2.5 * x0_arr + self._hurt_a_bias, logits)
            if self._break_tiny:
                # Predict negatively on positive tiny rows (~50% drop inside tiny < 30 rows, ~1% overall)
                logits = np.where((g == "tiny") & (x0_arr > 0.0), -2.5 * x0_arr, logits)
            p1 = 1.0 / (1.0 + np.exp(-logits))
            return np.column_stack([1.0 - p1, p1])

        def predict(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
            return self._classes[np.argmax(self.predict_proba(X), axis=1)]

    meta = ModelMetadata(
        model_family="sklearn",
        adapter_level=AdapterLevel.BLACK_BOX,
        task_type=TaskType.CLASSIFICATION,
        feature_names=["x0", "x1", "group"],
    )
    orig = _DeterministicRuleAdapter(meta, target_rule="broken_b")
    finding_b = Finding(
        failure_type=FailureType.SUBGROUP_DROP,
        affected_group="group=B",
        evidence_numbers={"gap": 0.4},
        severity=0.4,
        sample_size=60,
        confidence_interval={"lower": 0.1, "upper": 0.6},
    )

    # 1. Tiny group ("tiny" ~8 VAULT rows < 30) is completely destroyed, yet excluded & counted cleanly
    cand_break_tiny = _HarmControlAdapter(meta, break_tiny=True)
    app_point = _make_verifier_app_settings(tmp_path, detector_min_group_size=30, verifier_harm_mode="point")
    assert app_point.verifier_harm_mode == "point"
    res_excl = verify_repair(
        orig, cand_break_tiny, manifest, settings, run_id="r_excl_tiny", vault_access=tok, app_settings=app_point, finding=finding_b
    )
    assert res_excl.accepted is True
    assert res_excl.vault_after["other_groups_excluded_too_small"] == 1.0
    assert res_excl.thresholds_used["excluded_small_other_groups"] == 1.0
    assert "excluded 1 small other group" in res_excl.reason

    # 2. Moderate threshold shift on group A: point harm <= tol (accepted under "point"),
    #    while 95% paired bootstrap upper bound > tol (rejected under "upper_bound")!
    # Pick a bias that flips just 1-2 rows in A (point harm ~0.008 <= 0.02, bootstrap UB > 0.02).
    cand_borderline = _HarmControlAdapter(meta, hurt_a_bias=0.08, break_tiny=False)
    app_tight_point = _make_verifier_app_settings(
        tmp_path, detector_min_group_size=30, verifier_max_harm_tolerance=0.02, verifier_harm_mode="point"
    )
    app_tight_ub = _make_verifier_app_settings(
        tmp_path, detector_min_group_size=30, verifier_max_harm_tolerance=0.02, verifier_harm_mode="upper_bound"
    )
    res_pt = verify_repair(
        orig, cand_borderline, manifest, settings, run_id="r_mode_pt", vault_access=tok, app_settings=app_tight_point, finding=finding_b
    )
    res_ub = verify_repair(
        orig, cand_borderline, manifest, settings, run_id="r_mode_ub", vault_access=tok, app_settings=app_tight_ub, finding=finding_b
    )
    assert res_pt.harm_elsewhere <= 0.02
    assert res_pt.accepted is True
    assert res_ub.vault_after["harm_upper_bound"] > res_ub.harm_elsewhere
    assert res_ub.vault_after["harm_upper_bound"] > 0.02
    assert res_ub.accepted is False
    assert "upper bound" in res_ub.reason.lower()


def test_d_calibration_fast_smoke(tmp_path: Path) -> None:
    manifest, settings = _build_calibration_dataset("cal_synth_binary", seed=91, root=tmp_path)
    tr_df, _ = _load_train_val(manifest)
    orig = _fit_calibration_adapter(tr_df, settings, "random_forest", seed=91)
    retrain = _fit_calibration_adapter(tr_df, settings, "random_forest", seed=991)
    app_cfg = _make_verifier_app_settings(tmp_path, detector_min_group_size=30)
    tok = VaultAccess(ledger_path=tmp_path / "vault_ledger.db")

    # Different-seed retrain with no real change should be rejected
    r_ret = verify_repair(orig, retrain, manifest, settings, run_id="smoke_ret", vault_access=tok, app_settings=app_cfg)
    assert r_ret.accepted is False

    # Subgroup oversampling on severe underrepresentation should be accepted
    inj = inject_subgroup_underrepresented(manifest, settings, severity=0.80, seed=91, out_dir=tmp_path / "inj_sub")
    tr_u = pl.read_parquet(inj.split_parquet_overrides[SplitName.TRAIN]).to_pandas()
    broken_orig = _fit_calibration_adapter(tr_u, settings, "logreg", seed=91)
    res_rep = GroupBalanceRepair().apply(
        broken_orig,
        manifest,
        settings,
        target_group="group=B",
        parameters={"mode": "oversample"},
        split_parquet_overrides={SplitName.TRAIN: inj.split_parquet_overrides[SplitName.TRAIN]},
        app_settings=app_cfg,
        work_dir=tmp_path / "work_rep",
        seed=91,
        n_jobs=1,
    )
    assert res_rep.status == RepairStatus.OK
    assert res_rep.candidate_adapter is not None
    ver_rep = verify_repair(
        broken_orig,
        res_rep.candidate_adapter,
        manifest,
        settings,
        run_id="smoke_good_sub",
        vault_access=tok,
        app_settings=app_cfg,
        finding=Finding(
            failure_type=FailureType.SUBGROUP_DROP,
            affected_group="group=B",
            evidence_numbers={"gap": 0.2},
            severity=0.4,
            sample_size=50,
            confidence_interval={"lower": 0.05, "upper": 0.4},
        ),
    )
    assert ver_rep.targeted_gain >= 0.01

    # Smoke test 20% VAULT split + upper_bound harm mode
    m_20, s_20 = _build_calibration_dataset(
        "cal_synth_binary", seed=92, root=tmp_path, ratios=(0.50, 0.15, 0.20, 0.15)
    )
    assert m_20.row_counts[SplitName.VAULT.value] > manifest.row_counts[SplitName.VAULT.value]
    app_ub = _make_verifier_app_settings(tmp_path, detector_min_group_size=30, verifier_harm_mode="upper_bound")
    tr_20, _ = _load_train_val(m_20)
    o_20 = _fit_calibration_adapter(tr_20, s_20, "logreg", seed=92)
    c_20 = _fit_calibration_adapter(tr_20, s_20, "logreg", seed=992)
    v_20 = verify_repair(o_20, c_20, m_20, s_20, run_id="smoke_20_ub", vault_access=tok, app_settings=app_ub)
    assert v_20.thresholds_used["verifier_harm_mode_upper_bound"] == 1.0
    assert v_20.accepted is False


# ---------------------------------------------------------------------------
# Heavy Empirical Verifier Calibration, Winner's Curse & Power Studies (@pytest.mark.slow)
# ---------------------------------------------------------------------------


def _summarize_ver_outcomes(results: list[VerificationResult]) -> dict[str, Any]:
    n = len(results)
    acc_res = [r for r in results if r.accepted]
    k = len(acc_res)
    lo, hi = _wilson_ci(k, n)
    all_gains = [r.targeted_gain for r in results]
    all_harms = [r.harm_elsewhere for r in results]
    acc_gains = [r.targeted_gain for r in acc_res]
    acc_harms = [r.harm_elsewhere for r in acc_res]
    return {
        "n": n,
        "k": k,
        "rate": k / n if n > 0 else 0.0,
        "ci_lo": lo,
        "ci_hi": hi,
        "all_mean_gain": float(np.mean(all_gains)) if all_gains else 0.0,
        "all_mean_harm": float(np.mean(all_harms)) if all_harms else 0.0,
        "acc_mean_gain": float(np.mean(acc_gains)) if acc_gains else float("nan"),
        "acc_mean_harm": float(np.mean(acc_harms)) if acc_harms else float("nan"),
    }


def _fmt_tar_line(label: str, stats: dict[str, Any]) -> str:
    acc_g = f"{stats['acc_mean_gain']:+.4f}" if stats["k"] > 0 else "n/a"
    acc_h = f"{stats['acc_mean_harm']:.4f}" if stats["k"] > 0 else "n/a"
    return (
        f"{label}: {stats['k']}/{stats['n']} ({stats['rate']:.1%}, "
        f"Wilson [{stats['ci_lo']:.1%}, {stats['ci_hi']:.1%}]) | "
        f"ACCEPTED(gain={acc_g}, harm={acc_h}) | "
        f"ALL(gain={stats['all_mean_gain']:+.4f}, harm={stats['all_mean_harm']:.4f})"
    )


@pytest.mark.slow
def test_d_verifier_calibration_and_winners_curse(tmp_path: Path) -> None:
    app_point = _make_verifier_app_settings(tmp_path, detector_min_group_size=30, verifier_harm_mode="point")
    app_ub = _make_verifier_app_settings(tmp_path, detector_min_group_size=30, verifier_harm_mode="upper_bound")
    tok_pt = VaultAccess(ledger_path=tmp_path / "vault_ledger_point.db")
    tok_ub = VaultAccess(ledger_path=tmp_path / "vault_ledger_ub.db")
    datasets = ("cal_synth_binary", "cal_synth_income", "cal_digits")
    families = ("logreg", "random_forest", "hist_gbm", "xgboost", "lightgbm")

    # (1) FALSE ACCEPT RATE (>= 105 scenarios: 45 retrained diff seed + 30 cloned orig + 30 deliberately harmful)
    fa_by_mode: dict[str, dict[str, list[VerificationResult]]] = {
        "point": {"retrain": [], "cloned": [], "harmful": []},
        "upper_bound": {"retrain": [], "cloned": [], "harmful": []},
    }
    d2_trials: list[dict[str, Any]] = []

    def _rec_d2_trial(
        cat: str, mode: str, ds_name: str, mf: str, seed: int, vr: VerificationResult
    ) -> None:
        d2_trials.append({
            "category": cat,
            "harm_mode": mode,
            "dataset": ds_name,
            "model_family": mf,
            "seed": int(seed),
            "accepted": bool(vr.accepted),
            "targeted_gain": round(float(vr.targeted_gain), 6),
            "harm_elsewhere": round(float(vr.harm_elsewhere), 6),
        })

    for ds_idx, ds_name in enumerate(datasets):
        for seed in (101, 102, 103):
            manifest, settings = _build_calibration_dataset(ds_name, seed=seed, root=tmp_path / "cal_ds")
            tr_df, _ = _load_train_val(manifest)
            for mf in families:
                orig = _fit_calibration_adapter(tr_df, settings, mf, seed=seed)
                cand_ret = _fit_calibration_adapter(tr_df, settings, mf, seed=seed + 500)
                for mode_name, cfg, tok in (("point", app_point, tok_pt), ("upper_bound", app_ub, tok_ub)):
                    vr = verify_repair(
                        orig, cand_ret, manifest, settings, run_id=f"fa_ret_{ds_name}_{mf}_{seed}", vault_access=tok, app_settings=cfg
                    )
                    fa_by_mode[mode_name]["retrain"].append(vr)
                    _rec_d2_trial("fa_retrain", mode_name, ds_name, mf, seed, vr)

                if seed in (101, 102):
                    cand_same = _fit_calibration_adapter(tr_df, settings, mf, seed=seed)
                    inj_bad = inject_noisy_labels(
                        manifest, settings, severity=0.65, seed=seed + 77, out_dir=tmp_path / f"bad_{ds_idx}_{seed}_{mf}"
                    )
                    tr_bad = pl.read_parquet(inj_bad.split_parquet_overrides[SplitName.TRAIN]).to_pandas()
                    cand_bad = _fit_calibration_adapter(tr_bad, settings, mf, seed=seed)
                    for mode_name, cfg, tok in (("point", app_point, tok_pt), ("upper_bound", app_ub, tok_ub)):
                        vs = verify_repair(
                            orig, cand_same, manifest, settings, run_id=f"fa_same_{ds_name}_{mf}_{seed}", vault_access=tok, app_settings=cfg
                        )
                        vh = verify_repair(
                            orig, cand_bad, manifest, settings, run_id=f"fa_harm_{ds_name}_{mf}_{seed}", vault_access=tok, app_settings=cfg
                        )
                        fa_by_mode[mode_name]["cloned"].append(vs)
                        fa_by_mode[mode_name]["harmful"].append(vh)
                        _rec_d2_trial("fa_cloned", mode_name, ds_name, mf, seed, vs)
                        _rec_d2_trial("fa_harmful", mode_name, ds_name, mf, seed, vh)

    for mode_name in ("point", "upper_bound"):
        tot_res = fa_by_mode[mode_name]["retrain"] + fa_by_mode[mode_name]["cloned"] + fa_by_mode[mode_name]["harmful"]
        assert len(tot_res) >= 100
        # Each negative category must remain non-accepting; pooled zeroes could hide a failure.
        for negative_category in ("retrain", "cloned", "harmful"):
            assert sum(int(r.accepted) for r in fa_by_mode[mode_name][negative_category]) == 0

    # (2) TRUE ACCEPT RATE (>= 50 each) under BOTH harm modes, reporting ACCEPTED vs ALL mean gain/harm
    tar_noise_res: dict[str, list[VerificationResult]] = {"point": [], "upper_bound": []}
    tar_sub_res: dict[str, list[VerificationResult]] = {"point": [], "upper_bound": []}
    tar_rw_res: dict[str, list[VerificationResult]] = {"point": [], "upper_bound": []}
    dw_rep = DownweightNoiseRepair()
    gb_rep = GroupBalanceRepair()
    rw_rep = SubgroupReweightRepair()

    for ds_name in datasets:
        for seed in (301, 302, 303, 304):
            manifest, settings = _build_calibration_dataset(ds_name, seed=seed, root=tmp_path / "noise_ds")
            inj_n = inject_noisy_labels(
                manifest, settings, severity=0.30, seed=seed, out_dir=tmp_path / f"inj_n_{ds_name}_{seed}"
            )
            pub_ov_n = {SplitName.TRAIN: inj_n.split_parquet_overrides[SplitName.TRAIN]}
            tr_n = pl.read_parquet(pub_ov_n[SplitName.TRAIN]).to_pandas()
            for mf in families:
                if len(tar_noise_res["point"]) >= 55:
                    break
                orig_n = _fit_calibration_adapter(tr_n, settings, mf, seed=seed)
                rep_n = dw_rep.apply(
                    orig_n,
                    manifest,
                    settings,
                    parameters={"suspect_weight": 0.20},
                    split_parquet_overrides=pub_ov_n,
                    app_settings=app_point,
                    seed=seed,
                    n_jobs=1,
                )
                assert rep_n.status == RepairStatus.OK and rep_n.candidate_adapter is not None
                for mode_name, cfg, tok in (("point", app_point, tok_pt), ("upper_bound", app_ub, tok_ub)):
                    vn = verify_repair(
                        orig_n,
                        rep_n.candidate_adapter,
                        manifest,
                        settings,
                        run_id=f"tar_noise_{ds_name}_{mf}_{seed}",
                        vault_access=tok,
                        app_settings=cfg,
                    )
                    tar_noise_res[mode_name].append(vn)
                    _rec_d2_trial("tar_noise", mode_name, ds_name, mf, seed, vn)

    for ds_name in ("cal_synth_binary", "cal_synth_income"):
        for seed in (401, 402, 403, 404, 405, 406):
            manifest, settings = _build_calibration_dataset(ds_name, seed=seed, root=tmp_path / "sub_ds")
            inj_u = inject_subgroup_underrepresented(
                manifest, settings, severity=0.85, seed=seed, out_dir=tmp_path / f"inj_u_{ds_name}_{seed}"
            )
            raw_aff = str(inj_u.ground_truth.details["affected_subgroup"])
            aff = raw_aff if "=" in raw_aff else f"group={raw_aff}"
            pub_ov_u = {SplitName.TRAIN: inj_u.split_parquet_overrides[SplitName.TRAIN]}
            tr_u = pl.read_parquet(pub_ov_u[SplitName.TRAIN]).to_pandas()
            sub_finding = Finding(
                failure_type=FailureType.SUBGROUP_DROP,
                affected_group=aff,
                evidence_numbers={"gap": 0.25},
                severity=0.5,
                sample_size=50,
                confidence_interval={"lower": 0.05, "upper": 0.5},
            )
            for mf in families:
                if len(tar_sub_res["point"]) >= 55:
                    break
                orig_u = _fit_calibration_adapter(tr_u, settings, mf, seed=seed)
                rep_gb = gb_rep.apply(
                    orig_u,
                    manifest,
                    settings,
                    finding=sub_finding,
                    target_group=aff,
                    parameters={"mode": "oversample"},
                    split_parquet_overrides=pub_ov_u,
                    app_settings=app_point,
                    work_dir=tmp_path / f"w_gb_{ds_name}_{mf}_{seed}",
                    seed=seed,
                    n_jobs=1,
                )
                assert rep_gb.status == RepairStatus.OK and rep_gb.candidate_adapter is not None
                rep_rw = rw_rep.apply(
                    orig_u,
                    manifest,
                    settings,
                    finding=sub_finding,
                    target_group=aff,
                    parameters={"multiplier": 2.0},
                    split_parquet_overrides=pub_ov_u,
                    app_settings=app_point,
                    seed=seed,
                    n_jobs=1,
                )
                for mode_name, cfg, tok in (("point", app_point, tok_pt), ("upper_bound", app_ub, tok_ub)):
                    vs_gb = verify_repair(
                        orig_u,
                        rep_gb.candidate_adapter,
                        manifest,
                        settings,
                        run_id=f"tar_sub_{ds_name}_{mf}_{seed}",
                        vault_access=tok,
                        app_settings=cfg,
                        finding=sub_finding,
                    )
                    tar_sub_res[mode_name].append(vs_gb)
                    _rec_d2_trial("tar_subgroup", mode_name, ds_name, mf, seed, vs_gb)
                    if rep_rw.status == RepairStatus.OK and rep_rw.candidate_adapter is not None:
                        vs_rw = verify_repair(
                            orig_u,
                            rep_rw.candidate_adapter,
                            manifest,
                            settings,
                            run_id=f"tar_rw_{ds_name}_{mf}_{seed}",
                            vault_access=tok,
                            app_settings=cfg,
                            finding=sub_finding,
                        )
                        tar_rw_res[mode_name].append(vs_rw)

    assert len(tar_noise_res["point"]) >= 50
    assert len(tar_sub_res["point"]) >= 50

    # (3) WINNER'S CURSE TEST (>= 100 scenarios: 3 datasets x 4 stochastic families x 9 seeds = 108 scenarios)
    wc_val_gains: list[float] = []
    wc_res: dict[str, list[VerificationResult]] = {"point": [], "upper_bound": []}
    wc_families = ("random_forest", "hist_gbm", "xgboost", "lightgbm")
    for ds_name in datasets:
        for seed in range(201, 210):
            manifest, settings = _build_calibration_dataset(ds_name, seed=seed, root=tmp_path / "wc_ds")
            tr_df, va_df = _load_train_val(manifest)
            feat_cols = [c for c in tr_df.columns if c not in {ROW_ID_COL, settings.target_column}]
            y_va = va_df[settings.target_column].to_numpy()
            for mf in wc_families:
                orig = _fit_calibration_adapter(tr_df, settings, mf, seed=seed)
                base_va_acc = float(np.mean(y_va == orig.predict(va_df[feat_cols])))
                best_cand: SklearnAdapter | None = None
                best_va_acc = -1.0
                for k in range(1, 11):
                    c = _fit_calibration_adapter(tr_df, settings, mf, seed=seed * 100 + k)
                    acc_k = float(np.mean(y_va == c.predict(va_df[feat_cols])))
                    if acc_k > best_va_acc:
                        best_va_acc = acc_k
                        best_cand = c
                assert best_cand is not None
                wc_val_gains.append(best_va_acc - base_va_acc)
                for mode_name, cfg, tok in (("point", app_point, tok_pt), ("upper_bound", app_ub, tok_ub)):
                    vw = verify_repair(
                        orig,
                        best_cand,
                        manifest,
                        settings,
                        run_id=f"wc_{ds_name}_{mf}_{seed}",
                        vault_access=tok,
                        app_settings=cfg,
                    )
                    wc_res[mode_name].append(vw)
                    _rec_d2_trial("winners_curse", mode_name, ds_name, mf, seed, vw)

    assert len(wc_res["point"]) >= 100
    # Winner's Curse candidates were selected on VAL and must still never pass the VAULT gate.
    for mode_name in ("point", "upper_bound"):
        assert sum(int(r.accepted) for r in wc_res[mode_name]) == 0

    print("\n=== D2 Verifier Calibration Report (Point vs Upper Bound) ===")
    for mode_name in ("point", "upper_bound"):
        s_ret = _summarize_ver_outcomes(fa_by_mode[mode_name]["retrain"])
        s_cln = _summarize_ver_outcomes(fa_by_mode[mode_name]["cloned"])
        s_hrm = _summarize_ver_outcomes(fa_by_mode[mode_name]["harmful"])
        s_tot = _summarize_ver_outcomes(
            fa_by_mode[mode_name]["retrain"] + fa_by_mode[mode_name]["cloned"] + fa_by_mode[mode_name]["harmful"]
        )
        print(f"[Harm Mode: {mode_name}]")
        print(
            f"  [1] FAR total={s_tot['k']}/{s_tot['n']} ({s_tot['rate']:.1%}, Wilson [{s_tot['ci_lo']:.1%}, {s_tot['ci_hi']:.1%}]) | "
            f"retrain={s_ret['k']}/{s_ret['n']} ({s_ret['rate']:.1%}, [{s_ret['ci_lo']:.1%}, {s_ret['ci_hi']:.1%}]) | "
            f"cloned={s_cln['k']}/{s_cln['n']} | harmful={s_hrm['k']}/{s_hrm['n']}"
        )
        print("  [2] " + _fmt_tar_line("downweight_noise@30%", _summarize_ver_outcomes(tar_noise_res[mode_name])))
        print("  [2] " + _fmt_tar_line("group_balance(oversample)@underrep", _summarize_ver_outcomes(tar_sub_res[mode_name])))
        print("  [2] " + _fmt_tar_line("(cmp) subgroup_reweight@underrep", _summarize_ver_outcomes(tar_rw_res[mode_name])))
        s_wc = _summarize_ver_outcomes(wc_res[mode_name])
        print(
            f"  [3] Winner's Curse (best of 10 VAL seeds, n={s_wc['n']}): "
            f"FAR={s_wc['k']}/{s_wc['n']} ({s_wc['rate']:.1%}, Wilson [{s_wc['ci_lo']:.1%}, {s_wc['ci_hi']:.1%}]) | "
            f"mean_apparent_val_gain={float(np.mean(wc_val_gains)):+.4f}"
        )

    from modelmedic.benchmark.calibration_artifacts import write_calibration_artifact

    pt_fa_tot = _summarize_ver_outcomes(
        fa_by_mode["point"]["retrain"] + fa_by_mode["point"]["cloned"] + fa_by_mode["point"]["harmful"]
    )
    pt_wc = _summarize_ver_outcomes(wc_res["point"])
    pt_tn = _summarize_ver_outcomes(tar_noise_res["point"])
    pt_ts = _summarize_ver_outcomes(tar_sub_res["point"])
    write_calibration_artifact(
        "d2_verifier_calibration",
        categories={
            "false_accept": {"count": int(pt_fa_tot["k"]), "total": int(pt_fa_tot["n"]), "rate": round(float(pt_fa_tot["rate"]), 6)},
            "winners_curse": {"count": int(pt_wc["k"]), "total": int(pt_wc["n"]), "rate": round(float(pt_wc["rate"]), 6)},
            "tar_noise": {"count": int(pt_tn["k"]), "total": int(pt_tn["n"]), "rate": round(float(pt_tn["rate"]), 6)},
            "tar_subgroup": {"count": int(pt_ts["k"]), "total": int(pt_ts["n"]), "rate": round(float(pt_ts["rate"]), 6)},
        },
        trials=d2_trials,
        settings={
            "verifier_harm_mode": app_point.verifier_harm_mode,
            "verifier_bootstrap_resamples": int(app_point.verifier_bootstrap_resamples),
            "verifier_min_gain_margin": float(app_point.verifier_min_gain_margin),
            "verifier_max_harm_tolerance": float(app_point.verifier_max_harm_tolerance),
            "detector_min_group_size": int(app_point.detector_min_group_size),
        },
    )


@pytest.mark.slow
def test_d2_power_vs_vault_size(tmp_path: Path) -> None:
    app_point = _make_verifier_app_settings(tmp_path, detector_min_group_size=30, verifier_harm_mode="point")
    app_ub = _make_verifier_app_settings(tmp_path, detector_min_group_size=30, verifier_harm_mode="upper_bound")
    tok_pt = VaultAccess(ledger_path=tmp_path / "pwr_ledger_point.db")
    tok_ub = VaultAccess(ledger_path=tmp_path / "pwr_ledger_ub.db")
    dw_rep = DownweightNoiseRepair()
    gb_rep = GroupBalanceRepair()
    families = ("logreg", "random_forest", "hist_gbm", "xgboost", "lightgbm")

    ratio_configs: tuple[tuple[str, tuple[float, float, float, float]], ...] = (
        ("10%", (0.60, 0.15, 0.10, 0.15)),
        ("20%", (0.50, 0.15, 0.20, 0.15)),
        ("30%", (0.45, 0.15, 0.30, 0.10)),
    )

    print("\n=== D2 Power vs VAULT Size Report (10% / 20% / 30% VAULT, >=30 scenarios each) ===")
    pwr_summary_by_pct: dict[str, Any] = {}
    pwr_trials: list[dict[str, Any]] = []
    for label, ratios in ratio_configs:
        far_res: dict[str, list[VerificationResult]] = {"point": [], "upper_bound": []}
        tar_noise: dict[str, list[VerificationResult]] = {"point": [], "upper_bound": []}
        tar_sub: dict[str, list[VerificationResult]] = {"point": [], "upper_bound": []}
        vault_sizes: list[int] = []

        for ds_name in ("cal_synth_binary", "cal_synth_income"):
            for seed in (501, 502, 503):
                manifest, settings = _build_calibration_dataset(
                    ds_name, seed=seed, root=tmp_path / f"pwr_{label.strip('%')}", ratios=ratios
                )
                vault_sizes.append(manifest.row_counts[SplitName.VAULT.value])
                tr_df, _ = _load_train_val(manifest)

                inj_n = inject_noisy_labels(
                    manifest, settings, severity=0.30, seed=seed, out_dir=tmp_path / f"p_inj_n_{label}_{ds_name}_{seed}"
                )
                pub_ov_n = {SplitName.TRAIN: inj_n.split_parquet_overrides[SplitName.TRAIN]}
                tr_n = pl.read_parquet(pub_ov_n[SplitName.TRAIN]).to_pandas()

                inj_u = inject_subgroup_underrepresented(
                    manifest, settings, severity=0.85, seed=seed, out_dir=tmp_path / f"p_inj_u_{label}_{ds_name}_{seed}"
                )
                raw_aff = str(inj_u.ground_truth.details["affected_subgroup"])
                aff = raw_aff if "=" in raw_aff else f"group={raw_aff}"
                pub_ov_u = {SplitName.TRAIN: inj_u.split_parquet_overrides[SplitName.TRAIN]}
                tr_u = pl.read_parquet(pub_ov_u[SplitName.TRAIN]).to_pandas()
                sub_finding = Finding(
                    failure_type=FailureType.SUBGROUP_DROP,
                    affected_group=aff,
                    evidence_numbers={"gap": 0.25},
                    severity=0.5,
                    sample_size=50,
                    confidence_interval={"lower": 0.05, "upper": 0.5},
                )

                for mf in families:
                    # False accept (retrain with diff seed, 30 scenarios)
                    orig = _fit_calibration_adapter(tr_df, settings, mf, seed=seed)
                    cand_ret = _fit_calibration_adapter(tr_df, settings, mf, seed=seed + 500)

                    # True accept noise downweight (30 scenarios)
                    orig_n = _fit_calibration_adapter(tr_n, settings, mf, seed=seed)
                    rep_n = dw_rep.apply(
                        orig_n,
                        manifest,
                        settings,
                        parameters={"suspect_weight": 0.20},
                        split_parquet_overrides=pub_ov_n,
                        app_settings=app_point,
                        seed=seed,
                        n_jobs=1,
                    )
                    assert rep_n.status == RepairStatus.OK and rep_n.candidate_adapter is not None

                    # True accept subgroup oversample (30 scenarios)
                    orig_u = _fit_calibration_adapter(tr_u, settings, mf, seed=seed)
                    rep_gb = gb_rep.apply(
                        orig_u,
                        manifest,
                        settings,
                        finding=sub_finding,
                        target_group=aff,
                        parameters={"mode": "oversample"},
                        split_parquet_overrides=pub_ov_u,
                        app_settings=app_point,
                        work_dir=tmp_path / f"pw_gb_{label}_{ds_name}_{mf}_{seed}",
                        seed=seed,
                        n_jobs=1,
                    )
                    assert rep_gb.status == RepairStatus.OK and rep_gb.candidate_adapter is not None

                    for mode_name, cfg, tok in (("point", app_point, tok_pt), ("upper_bound", app_ub, tok_ub)):
                        v_far = verify_repair(
                            orig, cand_ret, manifest, settings, run_id=f"p_far_{label}_{ds_name}_{mf}_{seed}", vault_access=tok, app_settings=cfg
                        )
                        v_tn = verify_repair(
                            orig_n, rep_n.candidate_adapter, manifest, settings, run_id=f"p_tn_{label}_{ds_name}_{mf}_{seed}", vault_access=tok, app_settings=cfg
                        )
                        v_ts = verify_repair(
                            orig_u, rep_gb.candidate_adapter, manifest, settings, run_id=f"p_ts_{label}_{ds_name}_{mf}_{seed}", vault_access=tok, app_settings=cfg, finding=sub_finding
                        )
                        far_res[mode_name].append(v_far)
                        tar_noise[mode_name].append(v_tn)
                        tar_sub[mode_name].append(v_ts)
                        for cat_lbl, vr_item in (("far", v_far), ("tar_noise", v_tn), ("tar_subgroup", v_ts)):
                            pwr_trials.append({
                                "holdout_pct": label,
                                "category": cat_lbl,
                                "harm_mode": mode_name,
                                "dataset": ds_name,
                                "model_family": mf,
                                "seed": int(seed),
                                "accepted": bool(vr_item.accepted),
                                "targeted_gain": round(float(vr_item.targeted_gain), 6),
                                "harm_elsewhere": round(float(vr_item.harm_elsewhere), 6),
                            })

        assert len(far_res["point"]) == 30
        assert len(tar_noise["point"]) == 30
        assert len(tar_sub["point"]) == 30
        sf_pt = _summarize_ver_outcomes(far_res["point"])
        stn_pt = _summarize_ver_outcomes(tar_noise["point"])
        sts_pt = _summarize_ver_outcomes(tar_sub["point"])
        pwr_summary_by_pct[label] = {
            "split": "/".join(str(round(r * 100)) for r in ratios),
            "far_count": int(sf_pt["k"]),
            "far_total": int(sf_pt["n"]),
            "far_rate": round(float(sf_pt["rate"]), 6),
            "tar_noise_count": int(stn_pt["k"]),
            "tar_noise_total": int(stn_pt["n"]),
            "tar_noise_rate": round(float(stn_pt["rate"]), 6),
            "tar_subgroup_count": int(sts_pt["k"]),
            "tar_subgroup_total": int(sts_pt["n"]),
            "tar_subgroup_rate": round(float(sts_pt["rate"]), 6),
        }
        print(f"VAULT ratio={label} (ratios={ratios}, n_vault={vault_sizes[0]}):")
        for mode_name in ("point", "upper_bound"):
            sf = _summarize_ver_outcomes(far_res[mode_name])
            print(
                f"  [{mode_name}] FAR={sf['k']}/{sf['n']} ({sf['rate']:.1%}, Wilson [{sf['ci_lo']:.1%}, {sf['ci_hi']:.1%}])"
            )
            print("  [" + mode_name + "] " + _fmt_tar_line("noise_downweight@30%", _summarize_ver_outcomes(tar_noise[mode_name])))
            print("  [" + mode_name + "] " + _fmt_tar_line("group_oversample@underrep", _summarize_ver_outcomes(tar_sub[mode_name])))

    from modelmedic.benchmark.calibration_artifacts import write_calibration_artifact

    write_calibration_artifact(
        "d2_power_vs_vault_size",
        categories={"power_by_holdout": pwr_summary_by_pct},
        trials=pwr_trials,
        settings={
            "verifier_harm_mode": app_point.verifier_harm_mode,
            "verifier_bootstrap_resamples": int(app_point.verifier_bootstrap_resamples),
            "verifier_min_gain_margin": float(app_point.verifier_min_gain_margin),
            "verifier_max_harm_tolerance": float(app_point.verifier_max_harm_tolerance),
            "detector_min_group_size": int(app_point.detector_min_group_size),
        },
    )


@pytest.mark.slow
def test_d_process_restart_and_diff_candidate_race_slow(tmp_path: Path) -> None:
    """Process-restart persistence and two-different-candidate process race on VAULT ledger."""
    manifest, settings = _make_subgroup_split_dataset(tmp_path, n_rows=1800, p_group_b=0.25, seed=11)
    app_cfg = _make_verifier_app_settings(tmp_path, detector_min_group_size=30)
    ledger = tmp_path / "vault_ledger_slow.db"
    vault_token = VaultAccess(ledger_path=ledger)

    meta = ModelMetadata(
        model_family="sklearn",
        adapter_level=AdapterLevel.BLACK_BOX,
        task_type=TaskType.CLASSIFICATION,
        feature_names=["x0", "x1", "group"],
    )
    orig = _DeterministicRuleAdapter(meta, target_rule="broken_b")
    cand = _DeterministicRuleAdapter(meta, target_rule="fix_group_b_only")
    cand_alt = _DeterministicRuleAdapter(meta, target_rule="fix_group_b_only", bias=0.3)
    finding = Finding(
        failure_type=FailureType.SUBGROUP_DROP,
        affected_group="group=B",
        evidence_numbers={"gap": 0.4},
        severity=0.4,
        sample_size=60,
        confidence_interval={"lower": 0.1, "upper": 0.6},
    )
    r1 = verify_repair(
        orig, cand, manifest, settings, run_id="run_seq_slow", vault_access=vault_token, app_settings=app_cfg, finding=finding
    )

    ctx = multiprocessing.get_context("spawn")
    p_same_restart_out = tmp_path / "restart_same.json"
    p_diff_restart_out = tmp_path / "restart_diff.json"
    r_bar = ctx.Barrier(1)
    pr_same = ctx.Process(
        target=_process_race_worker,
        args=(orig, cand, manifest, settings, "run_seq_slow", str(ledger), app_cfg, r_bar, str(p_same_restart_out)),
    )
    pr_same.start()
    pr_same.join(timeout=30.0)
    assert pr_same.exitcode == 0
    pr_same.close()
    res_restart_same = VerificationResult.model_validate_json(p_same_restart_out.read_text(encoding="utf-8"))
    assert res_restart_same.cached is True
    assert res_restart_same.targeted_gain == r1.targeted_gain

    pr_diff = ctx.Process(
        target=_process_race_worker,
        args=(orig, cand_alt, manifest, settings, "run_seq_slow", str(ledger), app_cfg, r_bar, str(p_diff_restart_out)),
    )
    pr_diff.start()
    pr_diff.join(timeout=30.0)
    assert pr_diff.exitcode == 0
    pr_diff.close()
    res_restart_diff = VerificationResult.model_validate_json(p_diff_restart_out.read_text(encoding="utf-8"))
    assert res_restart_diff.accepted is False
    assert res_restart_diff.cached is False
    assert "different candidate was already verified" in res_restart_diff.reason
    assert sum(1 for e in vault_token.audit_log if e.run_id == "run_seq_slow") == 1

    p_diff_race_1 = tmp_path / "proc_diff_1.json"
    p_diff_race_2 = tmp_path / "proc_diff_2.json"
    pd_bar = ctx.Barrier(2)
    pd1 = ctx.Process(
        target=_process_race_worker,
        args=(orig, cand, manifest, settings, "run_proc_diff_race", str(ledger), app_cfg, pd_bar, str(p_diff_race_1)),
    )
    pd2 = ctx.Process(
        target=_process_race_worker,
        args=(orig, cand_alt, manifest, settings, "run_proc_diff_race", str(ledger), app_cfg, pd_bar, str(p_diff_race_2)),
    )
    pd1.start()
    pd2.start()
    pd1.join(timeout=30.0)
    pd2.join(timeout=30.0)
    assert pd1.exitcode == 0 and pd2.exitcode == 0
    pd1.close()
    pd2.close()
    pdr1 = VerificationResult.model_validate_json(p_diff_race_1.read_text(encoding="utf-8"))
    pdr2 = VerificationResult.model_validate_json(p_diff_race_2.read_text(encoding="utf-8"))
    assert sum(1 for e in vault_token.audit_log if e.run_id == "run_proc_diff_race") == 1
    assert any("different candidate was already verified" in x.reason for x in (pdr1, pdr2))
