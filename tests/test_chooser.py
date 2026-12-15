"""Fast unit and synthetic-bandit tests for Group E-a Smart Chooser core."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from modelmedic.chooser import (
    BANDIT_SCHEMA_VERSION,
    CONTEXT_FEATURE_NAMES,
    CONTEXT_FEATURE_VERSION,
    STOP_ACTION,
    STOP_ACTION_ID,
    ActionSpec,
    Chooser,
    FixedPlaybookBaseline,
    LLMOnlySlot,
    OracleBaseline,
    RandomBaseline,
    SmartChooser,
    TryEverythingBaseline,
    bandit_propose_then_llm_rerank,
    build_action_catalog,
    build_context_vector,
    compute_reward,
    context_to_llm_payload,
    filter_available_actions,
    llm_shortlist_then_bandit,
)
from modelmedic.data.settings_loader import AppSettings
from modelmedic.types import (
    AdapterLevel,
    ChooserContext,
    ConfidenceInterval,
    Diagnosis,
    FailureType,
    Finding,
    ModelMetadata,
    PublicSplitManifest,
    RepairResult,
    RepairStatus,
    SplitInfo,
    SplitName,
    TaskType,
)


def _sample_manifest(tmp_path: Path) -> PublicSplitManifest:
    return PublicSplitManifest(
        dataset_id="ds_test",
        parquet_path=tmp_path / "data.parquet",
        train_idx_path=tmp_path / "train.parquet",
        val_idx_path=tmp_path / "val.parquet",
        test_idx_path=tmp_path / "test.parquet",
        row_counts={"train": 1200, "validation": 300, "test": 300},
        ratios=(0.6, 0.15, 0.10, 0.15),
        seed=42,
        content_hash="abc123",
        splits={
            SplitName.TRAIN: SplitInfo(
                split_name=SplitName.TRAIN,
                row_count=1200,
                index_path=tmp_path / "train.parquet",
                class_counts={"0": 900, "1": 300},
            ),
            SplitName.VALIDATION: SplitInfo(
                split_name=SplitName.VALIDATION,
                row_count=300,
                index_path=tmp_path / "val.parquet",
                class_counts={"0": 225, "1": 75},
            ),
        },
    )


def _sample_metadata(
    *,
    family: Literal["sklearn", "xgboost", "lightgbm", "catboost", "mlp", "onnx"] = "xgboost",
    level: AdapterLevel = AdapterLevel.REFITTABLE,
) -> ModelMetadata:
    return ModelMetadata(
        model_family=family,
        adapter_level=level,
        task_type=TaskType.CLASSIFICATION,
        feature_names=[f"f{i}" for i in range(12)],
    )


def _make_finding(
    failure_type: FailureType,
    *,
    severity: float = 0.55,
    affected_group: str | None = None,
    conc_group: str | None = None,
    evidence_numbers: dict[str, float] | None = None,
) -> Finding:
    ev = evidence_numbers or {"severity": severity}
    return Finding(
        failure_type=failure_type,
        affected_group=affected_group,
        evidence_numbers=ev,
        severity=severity,
        sample_size=120,
        confidence_interval=ConfidenceInterval(lower=0.05, upper=0.45),
        suspect_concentration_group=conc_group,
    )


def test_chooser_source_has_no_vault_or_evaluator_imports() -> None:
    chooser_dir = Path(__file__).resolve().parents[1] / "src" / "modelmedic" / "chooser"
    for py_file in sorted(chooser_dir.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        if py_file.name == "grid.py":
            assert "SplitName.VAULT" not in src
            assert "vault_idx_path" not in src
            continue
        assert "vault" not in src.lower(), f"Vault word leaked into {py_file.name}"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("modelmedic.verifier"), (
                    f"Verifier import forbidden in {py_file.name}: {node.module}"
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("modelmedic.verifier")


def test_action_catalog_and_masking() -> None:
    catalog = build_action_catalog()
    ids = {spec.action_id for spec in catalog}
    expected_examples = {
        "downweight_noise@0.2",
        "drop_suspect_labels@1.0x",
        "subgroup_reweight@2.0",
        "group_balance_oversample",
        "importance_reweight@clip10",
        "threshold_postprocess",
        "resample_subgroup",
        STOP_ACTION_ID,
    }
    assert expected_examples <= ids

    # BLACK_BOX on DATA_SHIFT hides REFITTABLE importance_reweight and non-shift repairs, keeping threshold_postprocess + STOP
    shift_finding = _make_finding(
        FailureType.DATA_SHIFT,
        evidence_numbers={"max_psi": 0.8, "domain_auc": 0.91},
    )
    bb_avail, bb_masked = filter_available_actions(
        catalog,
        adapter_level=AdapterLevel.BLACK_BOX,
        findings=[shift_finding],
        tried_actions=["non_existent"],
    )
    bb_ids = [s.action_id for s in bb_avail]
    assert "threshold_postprocess" in bb_ids
    assert STOP_ACTION_ID in bb_ids
    assert "importance_reweight@clip10" in bb_masked
    assert "subgroup_reweight@2.0" in bb_masked

    # Already tried actions are excluded
    after_try, masked_2 = filter_available_actions(
        catalog,
        adapter_level=AdapterLevel.REFITTABLE,
        findings=[shift_finding],
        tried_actions=["threshold_postprocess", "importance_reweight@clip10"],
    )
    after_ids = {s.action_id for s in after_try}
    assert "threshold_postprocess" not in after_ids
    assert "importance_reweight@clip10" not in after_ids
    assert "importance_reweight@clip5" in after_ids
    assert STOP_ACTION_ID in after_ids
    assert "threshold_postprocess" in masked_2

    # Clean findings leave only STOP available
    clean_avail, _ = filter_available_actions(
        catalog,
        adapter_level=AdapterLevel.REFITTABLE,
        findings=[],
    )
    assert [s.action_id for s in clean_avail] == [STOP_ACTION_ID]


def test_build_context_vector_fixed_length_and_no_nan(tmp_path: Path) -> None:
    manifest = _sample_manifest(tmp_path)
    meta = _sample_metadata(family="lightgbm", level=AdapterLevel.REFITTABLE)

    sg_finding = _make_finding(
        FailureType.SUBGROUP_DROP,
        severity=0.42,
        affected_group="region=south",
        evidence_numbers={"group_size": 75.0, "metric_gap": 0.14},
    )
    noise_finding = _make_finding(
        FailureType.NOISY_LABELS,
        severity=0.22,
        conc_group="region=south",
        evidence_numbers={"estimated_noise_rate": 0.22, "suspect_group_concentration": 0.65},
    )
    diag = Diagnosis(findings=(sg_finding, noise_finding))

    ctx = build_context_vector(
        diag,
        meta,
        manifest,
        time_used=120.0,
        tried=("downweight_noise@0.2",),
    )
    assert CONTEXT_FEATURE_VERSION == "1.1"
    assert len(ctx.feature_vector) == len(CONTEXT_FEATURE_NAMES)
    assert np.all(np.isfinite(np.asarray(ctx.feature_vector)))
    assert ctx.failure_type == FailureType.SUBGROUP_DROP
    assert ctx.affected_group_size == 75
    assert ctx.n_features == 12
    assert ctx.class_imbalance == pytest.approx(1.0 - 300.0 / 900.0, abs=1e-5)

    # Check clean diagnosis still produces exact fixed length
    clean_ctx = build_context_vector(Diagnosis(findings=()), meta, manifest, time_used=0.0, tried=())
    assert len(clean_ctx.feature_vector) == len(CONTEXT_FEATURE_NAMES)
    assert clean_ctx.severity == 0.0


def test_compute_reward_harm_time_clip_and_stop() -> None:
    settings = AppSettings(
        memory_limit_mb=512,
        mlflow_uri="sqlite:///mlflow.db",
        DATABASE_URL="mysql+pymysql://test:test@localhost:3306/modelmedic",
        chooser_harm_weight=1.0,
        chooser_time_weight=0.05,
        chooser_time_ref_sec=30.0,
        chooser_reward_clip=1.0,
        detector_min_group_size=30,
    )
    finding = _make_finding(FailureType.SUBGROUP_DROP, affected_group="region=south")

    # STOP always yields 0.0
    assert compute_reward(action=STOP_ACTION, app_settings=settings, targeted_gain=0.9) == 0.0
    assert compute_reward(action="STOP", app_settings=settings) == 0.0

    # Other group below detector_min_group_size (15 < 30) is ignored; larger group (-0.04 drop) is counted!
    res = RepairResult(
        repair_name="subgroup_reweight",
        target_val_metrics={"delta_accuracy": 0.12},
        overall_val_metrics={"delta_accuracy": -0.01},
        per_group_val_metrics={
            "region=south": {"delta_accuracy": 0.12, "val_size": 80.0},
            "region=tiny": {"delta_accuracy": -0.40, "val_size": 15.0},
            "region=north": {"delta_accuracy": -0.04, "val_size": 100.0},
        },
        time_cost_sec=15.0,
        status=RepairStatus.OK,
    )
    rew = compute_reward(
        action="subgroup_reweight@2.0",
        repair_result=res,
        finding=finding,
        app_settings=settings,
    )
    # 0.12 - 1.0 * 0.04 - 0.05 * (15 / 30) = 0.08 - 0.025 = 0.055
    assert rew == pytest.approx(0.055, abs=1e-6)

    # Clipping check
    clipped_hi = compute_reward(
        action="group_balance_oversample",
        targeted_gain=5.0,
        harm_elsewhere=0.0,
        time_cost_sec=0.0,
        app_settings=settings,
    )
    clipped_lo = compute_reward(
        action="group_balance_oversample",
        targeted_gain=-2.0,
        harm_elsewhere=3.0,
        time_cost_sec=60.0,
        app_settings=settings,
    )
    assert clipped_hi == 1.0
    assert clipped_lo == -1.0

    # Failed repair pays time penalty only
    failed_res = RepairResult(
        repair_name="drop_suspect_labels",
        time_cost_sec=30.0,
        status=RepairStatus.FAILED,
        reason="timeout after 30.0s",
    )
    assert compute_reward(
        action="drop_suspect_labels@1.0x",
        repair_result=failed_res,
        app_settings=settings,
    ) == pytest.approx(-0.05, abs=1e-6)


@pytest.mark.parametrize("algorithm", ["linucb", "thompson_sampling"])
def test_smart_chooser_learns_context_beats_random_and_saves(
    tmp_path: Path, algorithm: Literal["linucb", "thompson_sampling"]
) -> None:
    # Two-arm synthetic contextual bandit:
    # Feature index 1 (>0) prefers action A (+0.6) over B (-0.4); feature index 2 (>0) prefers B (+0.6) over A (-0.4).
    arm_a = ActionSpec(
        action_id="arm_a",
        repair_name="arm_a",
        targets=(FailureType.SUBGROUP_DROP,),
        required_level=AdapterLevel.REFITTABLE,
    )
    arm_b = ActionSpec(
        action_id="arm_b",
        repair_name="arm_b",
        targets=(FailureType.NOISY_LABELS,),
        required_level=AdapterLevel.REFITTABLE,
    )
    actions = [arm_a, arm_b, STOP_ACTION]
    action_ids = [s.action_id for s in actions]

    def make_ctx(kind: int) -> ChooserContext:
        vec = [1.0, 1.0 if kind == 0 else 0.0, 1.0 if kind == 1 else 0.0, 0.2]
        return ChooserContext(
            failure_type=FailureType.SUBGROUP_DROP if kind == 0 else FailureType.NOISY_LABELS,
            severity=0.5,
            affected_group_size=50,
            model_family="sklearn",
            adapter_level=AdapterLevel.REFITTABLE,
            log_rows=3.0,
            n_features=4,
            class_imbalance=0.1,
            time_used_sec=0.0,
            feature_vector=tuple(vec),
        )

    def oracle_reward(kind: int, aid: str) -> float:
        if aid == STOP_ACTION_ID:
            return 0.0
        if kind == 0:
            return 0.6 if aid == "arm_a" else -0.4
        return 0.6 if aid == "arm_b" else -0.4

    bandit = SmartChooser(
        action_ids=action_ids,
        feature_dim=4,
        algorithm=algorithm,
        alpha=0.5,
        ridge_lambda=1.0,
        thompson_noise_std=0.05,
        seed=123,
    )
    rand = RandomBaseline(seed=123)
    assert isinstance(bandit, Chooser)
    assert isinstance(rand, Chooser)

    rng = np.random.default_rng(7)
    early_regrets: list[float] = []
    late_regrets: list[float] = []
    bandit_total = 0.0
    rand_total = 0.0

    for step in range(120):
        kind = int(rng.integers(0, 2))
        ctx = make_ctx(kind)
        best_r = 0.6

        b_dec = bandit.select_action(ctx, actions)
        r_b = oracle_reward(kind, b_dec.selected_repair)
        bandit.update(ctx, b_dec.selected_repair, r_b)
        bandit_total += r_b

        rand_dec = rand.select_action(ctx, actions)
        rand_total += oracle_reward(kind, rand_dec.selected_repair)

        regret = best_r - r_b
        if step < 30:
            early_regrets.append(regret)
        elif step >= 90:
            late_regrets.append(regret)

    assert bandit_total > rand_total + 20.0
    assert float(np.mean(late_regrets)) < float(np.mean(early_regrets))

    # Determinism check with identical seed + logs
    saved_path = bandit.save_version(tmp_path / f"{algorithm}.json", metadata={"note": "test"})
    loaded = SmartChooser.load_version(saved_path)
    raw_json = json.loads(saved_path.read_text(encoding="utf-8"))
    assert raw_json["schema_version"] == BANDIT_SCHEMA_VERSION
    assert raw_json["algorithm"] == algorithm

    ctx0 = make_ctx(0)
    assert bandit.select_action(ctx0, actions) == loaded.select_action(ctx0, actions)

    # Mask enforcement: mask arm_a -> picks arm_b or STOP, never arm_a
    masked_dec = loaded.select_action(ctx0, [arm_b, STOP_ACTION])
    assert masked_dec.selected_repair != "arm_a"

    # fit_from_logs matches online updates + creates deterministic SHA256
    logs = [(make_ctx(i % 2), "arm_a" if i % 2 == 0 else "arm_b", 0.6) for i in range(10)]
    c1 = SmartChooser(action_ids=action_ids, feature_dim=4, algorithm="linucb", alpha=0.2, seed=9)
    c2 = SmartChooser(action_ids=action_ids, feature_dim=4, algorithm="linucb", alpha=0.2, seed=9)
    info1 = c1.fit_from_logs(logs)
    info2 = c2.fit_from_logs(logs)
    assert info1["training_data_sha256"] == info2["training_data_sha256"]
    assert len(info1["training_data_sha256"]) == 64
    assert c1.select_action(make_ctx(0), actions) == c2.select_action(make_ctx(0), actions)


def test_smart_chooser_chooses_stop_when_all_arms_negative() -> None:
    arm_bad = ActionSpec(
        action_id="bad_arm",
        repair_name="bad_arm",
        targets=(FailureType.DATA_SHIFT,),
        required_level=AdapterLevel.BLACK_BOX,
    )
    actions = [arm_bad, STOP_ACTION]
    ctx = ChooserContext(
        failure_type=FailureType.DATA_SHIFT,
        severity=0.4,
        affected_group_size=0,
        model_family="sklearn",
        adapter_level=AdapterLevel.BLACK_BOX,
        log_rows=3.0,
        n_features=3,
        class_imbalance=0.1,
        time_used_sec=0.0,
        feature_vector=(1.0, 0.4, 0.1),
    )

    chooser = SmartChooser(
        action_ids=["bad_arm", STOP_ACTION_ID],
        feature_dim=3,
        algorithm="linucb",
        alpha=0.1,
        ridge_lambda=1.0,
        seed=42,
    )
    for _ in range(15):
        chooser.update(ctx, "bad_arm", -0.5)

    dec = chooser.select_action(ctx, actions)
    assert dec.selected_repair == STOP_ACTION_ID
    assert dec.expected_reward == 0.0
    assert dec.arm_scores["bad_arm"] < 0.0


def test_baselines_and_playbook_and_llm_interface(tmp_path: Path) -> None:
    manifest = _sample_manifest(tmp_path)
    meta = _sample_metadata(family="sklearn", level=AdapterLevel.REFITTABLE)
    catalog = build_action_catalog()

    # 1. FixedPlaybookBaseline across all failure modes
    playbook = FixedPlaybookBaseline()
    assert isinstance(playbook, Chooser)

    # noisy_labels -> downweight_noise then drop_suspect_labels
    nf = _make_finding(FailureType.NOISY_LABELS, severity=0.25, evidence_numbers={"estimated_noise_rate": 0.25})
    ctx_noise = build_context_vector(Diagnosis(findings=(nf,)), meta, manifest, 0.0, tried=())
    avail_noise, _ = filter_available_actions(catalog, adapter_level=AdapterLevel.REFITTABLE, findings=[nf])
    assert playbook.select_action(ctx_noise, avail_noise).selected_repair.startswith("downweight_noise")
    avail_noise2, _ = filter_available_actions(
        catalog,
        adapter_level=AdapterLevel.REFITTABLE,
        findings=[nf],
        tried_actions=["downweight_noise@0.2", "downweight_noise@0.1", "downweight_noise@0.5"],
    )
    assert playbook.select_action(ctx_noise, avail_noise2).selected_repair.startswith("drop_suspect_labels")

    # subgroup_drop WITH noise concentration -> resample_subgroup
    sg_conc = _make_finding(FailureType.SUBGROUP_DROP, severity=0.4, affected_group="g=A", evidence_numbers={"group_size": 50.0})
    nf_conc = _make_finding(FailureType.NOISY_LABELS, severity=0.2, conc_group="g=A", evidence_numbers={"estimated_noise_rate": 0.2, "suspect_group_concentration": 0.7})
    ctx_sg_conc = build_context_vector(Diagnosis(findings=(sg_conc, nf_conc)), meta, manifest, 0.0, tried=())
    avail_sg, _ = filter_available_actions(catalog, adapter_level=AdapterLevel.REFITTABLE, findings=[sg_conc])
    assert playbook.select_action(ctx_sg_conc, avail_sg).selected_repair == "resample_subgroup"

    # subgroup_drop WITHOUT noise concentration -> group_balance_oversample
    ctx_sg_clean = build_context_vector(Diagnosis(findings=(sg_conc,)), meta, manifest, 0.0, tried=())
    assert playbook.select_action(ctx_sg_clean, avail_sg).selected_repair == "group_balance_oversample"

    # data_shift -> threshold_postprocess then importance_reweight
    sf = _make_finding(FailureType.DATA_SHIFT, severity=0.6, evidence_numbers={"max_psi": 0.7, "domain_auc": 0.85})
    ctx_shift = build_context_vector(Diagnosis(findings=(sf,)), meta, manifest, 0.0, tried=())
    avail_shift, _ = filter_available_actions(catalog, adapter_level=AdapterLevel.REFITTABLE, findings=[sf])
    assert playbook.select_action(ctx_shift, avail_shift).selected_repair == "threshold_postprocess"
    avail_shift2, _ = filter_available_actions(
        catalog, adapter_level=AdapterLevel.REFITTABLE, findings=[sf], tried_actions=["threshold_postprocess"]
    )
    assert playbook.select_action(ctx_shift, avail_shift2).selected_repair == "importance_reweight@clip10"

    # clean -> STOP
    ctx_clean = build_context_vector(Diagnosis(findings=()), meta, manifest, 0.0, tried=())
    avail_clean, _ = filter_available_actions(catalog, adapter_level=AdapterLevel.REFITTABLE, findings=[])
    assert playbook.select_action(ctx_clean, avail_clean).selected_repair == STOP_ACTION_ID

    # 2. TryEverythingBaseline: cheapest-first & respects budget
    try_all = TryEverythingBaseline(time_budget_sec=50.0)
    assert try_all.select_action(ctx_shift, avail_shift).selected_repair == "threshold_postprocess"
    ctx_over_budget = build_context_vector(Diagnosis(findings=(sf,)), meta, manifest, 55.0, tried=())
    assert try_all.select_action(ctx_over_budget, avail_shift).selected_repair == STOP_ACTION_ID

    # 3. OracleBaseline
    oracle = OracleBaseline({"importance_reweight@clip5": 0.45, "threshold_postprocess": 0.1})
    assert oracle.select_action(ctx_shift, avail_shift).selected_repair == "importance_reweight@clip5"

    # 4. RandomBaseline determinism
    r1 = RandomBaseline(seed=77)
    r2 = RandomBaseline(seed=77)
    assert r1.select_action(ctx_shift, avail_shift) == r2.select_action(ctx_shift, avail_shift)

    # 5. LLM payload guard, LLMOnlySlot (offline + fake callable), and both hybrid arms
    diag_shift = Diagnosis(findings=(sf,))
    payload = context_to_llm_payload(ctx_shift, diag_shift, candidate_actions=avail_shift, budget_sec=300.0)
    assert payload["schema_version"] == "1.0"
    assert "vault" not in json.dumps(payload).lower()

    offline_llm = LLMOnlySlot()
    assert offline_llm.select_action(ctx_shift, avail_shift).selected_repair == "unavailable"

    fake_llm = LLMOnlySlot(
        selector_fn=lambda _p, cands: next((c.action_id for c in cands if c.action_id == "importance_reweight@clip20"), STOP_ACTION_ID),
        diagnosis=diag_shift,
    )
    assert fake_llm.select_action(ctx_shift, avail_shift).selected_repair == "importance_reweight@clip20"

    bandit = SmartChooser(seed=42)
    h1 = llm_shortlist_then_bandit(
        bandit,
        ctx_shift,
        avail_shift,
        llm_shortlist_fn=lambda _p, _c: ["importance_reweight@clip5"],
        diagnosis=diag_shift,
    )
    assert h1.selected_repair in {"importance_reweight@clip5", STOP_ACTION_ID}

    h2 = bandit_propose_then_llm_rerank(
        bandit,
        ctx_shift,
        avail_shift,
        top_k=2,
        llm_rerank_fn=lambda _p, top: top[-1][0].action_id,
        diagnosis=diag_shift,
    )
    assert h2.selected_repair in {s.action_id for s in avail_shift}


def test_f2_representation_playbook_and_version_rejection(tmp_path: Path) -> None:
    """Verify FixedPlaybook routes underrepresented group before shift, and v1.0 artifacts are rejected."""
    from modelmedic.chooser.context import get_context_feature_value

    manifest = _sample_manifest(tmp_path)
    meta = _sample_metadata(family="sklearn", level=AdapterLevel.REFITTABLE)
    catalog = build_action_catalog()
    playbook = FixedPlaybookBaseline()

    # Even when DATA_SHIFT has higher severity than SUBGROUP_DROP, underrepresented group
    # routes to group_balance_oversample -> subgroup_reweight before any shift repair.
    sf_high = _make_finding(FailureType.DATA_SHIFT, severity=0.8)
    sg_underrep = _make_finding(
        FailureType.SUBGROUP_DROP,
        severity=0.4,
        affected_group="group=B",
        evidence_numbers={
            "group_size": 80.0,
            "train_share": 0.05,
            "val_share": 0.35,
            "representation_ratio": 0.142857,
            "underrepresented_in_training": 1.0,
        },
    )
    diag = Diagnosis(
        findings=(sf_high, sg_underrep),
        structured_evidence={
            "has_underrepresented_group": True,
            "min_representation_ratio": 0.142857,
            "shift_explained_by_group_composition": True,
        },
    )
    ctx = build_context_vector(diag, meta, manifest, 0.0, tried=())
    assert get_context_feature_value(ctx, "subgroup_underrepresented") == 1.0
    assert get_context_feature_value(ctx, "shift_explained_by_group_composition") == 1.0

    avail1, _ = filter_available_actions(catalog, adapter_level=AdapterLevel.REFITTABLE, findings=[sf_high, sg_underrep])
    assert playbook.select_action(ctx, avail1).selected_repair == "group_balance_oversample"

    avail2, _ = filter_available_actions(
        catalog,
        adapter_level=AdapterLevel.REFITTABLE,
        findings=[sf_high, sg_underrep],
        tried_actions=["group_balance_oversample"],
    )
    assert playbook.select_action(ctx, avail2).selected_repair.startswith("subgroup_reweight")

    # Old v1.0 saved artifact with mismatched feature_version / feature_dim is clearly rejected
    v1_path = SmartChooser(seed=7).save_version(tmp_path / "v1_old.json")
    raw = json.loads(v1_path.read_text(encoding="utf-8"))
    raw["feature_version"] = "1.0"
    raw["feature_dim"] = len(raw["feature_names"]) - 3
    raw["feature_names"] = raw["feature_names"][:-3]
    v1_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="incompatible with current '1.1'"):
        SmartChooser.load_version(v1_path)


def test_fixed_playbook_v2_diversifies_3_attempt_queues(tmp_path: Path) -> None:
    """Verify FixedPlaybookV2Baseline spreads 3 attempts across repair families without altering FixedPlaybookBaseline."""
    from modelmedic.chooser import FixedPlaybookV2Baseline

    catalog = build_action_catalog()
    meta = _sample_metadata(family="sklearn", level=AdapterLevel.REFITTABLE)
    manifest = _sample_manifest(tmp_path)
    v1 = FixedPlaybookBaseline()
    v2 = FixedPlaybookV2Baseline()

    nf = _make_finding(FailureType.NOISY_LABELS, severity=0.25, evidence_numbers={"estimated_noise_rate": 0.25})
    ctx_n = build_context_vector(Diagnosis(findings=(nf,)), meta, manifest, 0.0, tried=())
    avail_n1, _ = filter_available_actions(
        catalog, adapter_level=AdapterLevel.REFITTABLE, findings=[nf], tried_actions=["downweight_noise@0.2"]
    )
    assert v1.select_action(ctx_n, avail_n1).selected_repair == "downweight_noise@0.1"
    assert v2.select_action(ctx_n, avail_n1).selected_repair == "drop_suspect_labels@1.0x"

    sg_conc = _make_finding(
        FailureType.SUBGROUP_DROP, severity=0.4, affected_group="g=A", evidence_numbers={"group_size": 50.0}
    )
    nf_conc = _make_finding(
        FailureType.NOISY_LABELS,
        severity=0.2,
        conc_group="g=A",
        evidence_numbers={"estimated_noise_rate": 0.2, "suspect_group_concentration": 0.7},
    )
    ctx_sg = build_context_vector(Diagnosis(findings=(sg_conc, nf_conc)), meta, manifest, 0.0, tried=())
    avail_sg2, _ = filter_available_actions(
        catalog, adapter_level=AdapterLevel.REFITTABLE, findings=[sg_conc, nf_conc], tried_actions=["resample_subgroup"]
    )
    assert v2.select_action(ctx_sg, avail_sg2).selected_repair == "threshold_postprocess"
