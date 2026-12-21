"""End-to-end ModelMedic repair pipeline (`run_repair_pipeline`).

Why isolation rules apply here:
    Operates strictly on `PublicSplitManifest` (TRAIN and VALIDATION) across detection,
    diagnostics, chooser selection, repair execution, and pre-verification Critic checks.
    Final holdout verification is delegated exclusively to `verify_repair` once per `run_id`.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow

from modelmedic.adapters.base import ModelAdapter
from modelmedic.api.event_bus import EventBus
from modelmedic.chooser import (
    STOP_ACTION_ID,
    ActionSpec,
    Chooser,
    FixedPlaybookBaseline,
    FixedPlaybookV2Baseline,
    RandomBaseline,
    SmartChooser,
    build_action_catalog,
    build_context_vector,
    compute_reward,
    filter_available_actions,
    select_best_candidate,
)
from modelmedic.data.settings_loader import AppSettings
from modelmedic.data.splits import to_public_manifest, verify_split_integrity
from modelmedic.db.repository import Repository
from modelmedic.detectors.noise_detector import inspect_noisy_labels
from modelmedic.detectors.shift_detector import detect_data_shift
from modelmedic.detectors.subgroup_detector import detect_subgroup_drop
from modelmedic.diagnostics import run_diagnostics
from modelmedic.repairs.registry import DEFAULT_REGISTRY, RepairRegistry
from modelmedic.repairs.runner import RepairRunState, execute_repair, redact_sensitive_text
from modelmedic.types import (
    DatasetSettings,
    Diagnosis,
    Finding,
    PipelineAttempt,
    PipelineResult,
    PipelineStatus,
    RepairResult,
    RepairStatus,
    RunEventType,
    SplitManifest,
    SplitName,
    VerificationResult,
)
from modelmedic.verifier import (
    check_stop_rules,
    compute_candidate_fingerprint,
    mark_run_awaiting_approval,
    run_critic_checks,
    verify_repair,
)

# Process-local idempotency cache for runs executed without a DB Repository (or string run_id).
_PIPELINE_RUN_CACHE: dict[str, tuple[str, PipelineResult]] = {}


def clear_pipeline_cache(run_id: int | str | None = None) -> None:
    """Clear stored pipeline idempotency cache (used in tests)."""
    if run_id is None:
        _PIPELINE_RUN_CACHE.clear()
        return
    _PIPELINE_RUN_CACHE.pop(str(run_id).strip(), None)


def _compute_input_fingerprint(
    manifest: SplitManifest,
    adapter: ModelAdapter,
    settings: DatasetSettings,
    chooser_tag: str,
    app_settings: AppSettings,
    seed: int,
) -> str:
    settings_dump = app_settings.model_dump(mode="json")
    pipeline_settings = {
        key: value
        for key, value in settings_dump.items()
        if key.startswith(("detector_", "repair_", "verifier_", "chooser_", "stop_"))
        or key in {"random_seed", "n_jobs", "memory_limit_mb", "split_ratios"}
    }
    weights_path = app_settings.chooser_weights_path
    weights_hash = (
        hashlib.sha256(weights_path.read_bytes()).hexdigest()
        if weights_path is not None and weights_path.is_file()
        else None
    )
    payload = {
        "manifest_hash": manifest.content_hash,
        "candidate_fingerprint": compute_candidate_fingerprint(adapter),
        "target_column": settings.target_column,
        "sensitive_columns": list(settings.sensitive_columns),
        "task_type": settings.task_type.value,
        "positive_label": settings.positive_label,
        "id_column": settings.id_column,
        "chooser": chooser_tag,
        "chooser_weights_hash": weights_hash,
        "pipeline_settings": pipeline_settings,
        "seed": seed,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _resolve_chooser(
    chooser: Chooser | None,
    app_settings: AppSettings,
    repo: Repository | None,
    seed: int,
) -> tuple[Chooser, str, str | None]:
    if chooser is not None:
        return chooser, f"injected:{type(chooser).__name__}", None

    policy = app_settings.chooser_policy
    if policy == "fixed_playbook":
        return FixedPlaybookBaseline(), "fixed_playbook", None
    if policy == "fixed_playbook_v2":
        return FixedPlaybookV2Baseline(), "fixed_playbook_v2", None
    if policy == "random":
        return RandomBaseline(seed=seed), "random", None

    # policy == "smart": load explicit weights_path, DB latest version, or newest JSON under data_dir
    candidate_paths: list[Path] = []
    if app_settings.chooser_weights_path is not None:
        candidate_paths.append(app_settings.chooser_weights_path)
    if repo is not None:
        for ver in reversed(repo.list_chooser_versions()):
            candidate_paths.append(Path(ver.weights_path))
    versions_dir = app_settings.data_dir / "chooser_versions"
    if versions_dir.exists():
        candidate_paths.extend(
            sorted(versions_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        )

    for w_path in candidate_paths:
        if w_path.exists():
            try:
                loaded = SmartChooser.load_version(w_path, app_settings=app_settings)
                return loaded, f"smart:{loaded.algorithm}", None
            except Exception:
                continue

    return (
        FixedPlaybookBaseline(),
        "fixed_playbook_fallback",
        "No saved SmartChooser version found; fell back to FixedPlaybookBaseline.",
    )


def _ensure_db_run(
    repo: Repository,
    run_id: int,
    manifest: SplitManifest,
    adapter: ModelAdapter,
    settings: DatasetSettings,
    *,
    dataset_id: int | None,
    model_id: int | None,
    scenario_id: int | None,
) -> int:
    existing = repo.get_run(run_id)
    if existing is not None:
        if existing.started_at is None:
            existing.started_at = datetime.now(UTC)
        existing.status = "running"
        repo.session.flush()
        return existing.id

    from sqlalchemy import select

    from modelmedic.db.models import Dataset, Run

    resolved_ds_id = dataset_id
    if resolved_ds_id is None:
        existing_ds = repo.session.scalar(
            select(Dataset).where(Dataset.name == manifest.dataset_id)
        )
        if existing_ds is not None:
            resolved_ds_id = existing_ds.id
        else:
            ds = repo.create_dataset(
                name=manifest.dataset_id,
                source="upload",
                parquet_path=str(manifest.parquet_path),
                row_count=sum(manifest.row_counts.values()),
                col_count=len(adapter.metadata.feature_names or []) or 1,
                settings_json=settings.model_dump(mode="json"),
            )
            resolved_ds_id = ds.id

    resolved_model_id = model_id
    if resolved_model_id is None:
        mod = repo.create_model(
            name=f"{adapter.metadata.model_family}_{adapter.capability_level.value}",
            model_family=adapter.metadata.model_family,
            adapter_level=adapter.capability_level.value,
            task_type=settings.task_type.value,
            artifact_path=str(adapter.metadata.source_path or "in_memory"),
            library_versions_json=dict(adapter.metadata.library_versions),
            dataset_id=resolved_ds_id,
        )
        resolved_model_id = mod.id

    run = Run(
        id=run_id,
        dataset_id=resolved_ds_id,
        model_id=resolved_model_id,
        scenario_id=scenario_id,
        topology="parallel_critic",
        status="running",
        started_at=datetime.now(UTC),
    )
    repo.session.add(run)
    repo.session.flush()
    return run.id


def _log_mlflow_summary(
    *,
    app_settings: AppSettings,
    run_key: str,
    result: PipelineResult,
) -> str | None:
    try:
        mlflow.set_tracking_uri(app_settings.mlflow_uri)
        mlflow.set_experiment("modelmedic_pipeline")
        with mlflow.start_run(run_name=f"pipeline_{run_key}") as active:
            mlflow.log_params(
                {
                    "run_id": run_key,
                    "status": result.status.value,
                    "chooser_used": result.chooser_used,
                    "submitted_candidate": result.submitted_candidate_id or "none",
                }
            )
            mlflow.log_metrics(
                {
                    "n_findings": float(len(result.findings)),
                    "n_attempts": float(len(result.attempts)),
                    "total_time_sec": float(result.total_time_sec),
                    "accepted": 1.0 if result.status == PipelineStatus.ACCEPTED_AWAITING_APPROVAL else 0.0,
                    "targeted_gain": (
                        float(result.verification_result.targeted_gain)
                        if result.verification_result is not None
                        else 0.0
                    ),
                }
            )
            return str(active.info.run_id)
    except Exception:
        return None


def run_repair_pipeline(
    adapter: ModelAdapter,
    manifest: SplitManifest,
    settings: DatasetSettings,
    *,
    run_id: int | str,
    app_settings: AppSettings | None = None,
    chooser: Chooser | None = None,
    repo: Repository | None = None,
    event_bus: EventBus | None = None,
    verifier_token: Any | None = None,
    split_parquet_overrides: dict[SplitName, Path] | None = None,
    registry: RepairRegistry = DEFAULT_REGISTRY,
    dataset_id: int | None = None,
    model_id: int | None = None,
    scenario_id: int | None = None,
    seed: int | None = None,
) -> PipelineResult:
    """Execute the full S1-S6 ModelMedic repair pipeline and return `PipelineResult`."""
    run_key = str(run_id).strip()
    if not run_key:
        raise ValueError("A non-empty run_id is required by run_repair_pipeline.")

    resolved_app = app_settings or AppSettings(
        data_dir=Path("data"),
        memory_limit_mb=512,
        mlflow_uri="sqlite:///mlflow.db",
        DATABASE_URL="mysql+pymysql://test:test@localhost:3306/modelmedic",
    )
    resolved_seed = seed if seed is not None else resolved_app.random_seed
    active_chooser, chooser_used, fallback_note = _resolve_chooser(
        chooser, resolved_app, repo, resolved_seed
    )
    input_fp = _compute_input_fingerprint(
        manifest, adapter, settings, chooser_used, resolved_app, resolved_seed
    )

    # Idempotency check BEFORE any detector/repair/holdout work
    int_run_id: int | None = int(run_key) if run_key.isdigit() else None
    if repo is not None and int_run_id is not None:
        existing_run = repo.get_run(int_run_id)
        if (
            existing_run is not None
            and isinstance(existing_run.final_metrics_json, dict)
            and "_pipeline_result" in existing_run.final_metrics_json
        ):
            stored_fp = existing_run.final_metrics_json.get("_input_fingerprint")
            if stored_fp == input_fp:
                return PipelineResult.model_validate(existing_run.final_metrics_json["_pipeline_result"])

    if run_key in _PIPELINE_RUN_CACHE:
        cached_fp, cached_res = _PIPELINE_RUN_CACHE[run_key]
        if cached_fp == input_fp:
            return cached_res
        _PIPELINE_RUN_CACHE.pop(run_key, None)

    t_start = time.perf_counter()
    if repo is not None and int_run_id is not None:
        _ensure_db_run(
            repo,
            int_run_id,
            manifest,
            adapter,
            settings,
            dataset_id=dataset_id,
            model_id=model_id,
            scenario_id=scenario_id,
        )

    seq_counter = 0
    bus_persists_steps = event_bus is not None and event_bus.engine is not None

    def _emit(
        agent: str,
        event_type: RunEventType,
        status_text: str,
        *,
        payload: dict[str, Any] | None = None,
        progress: dict[str, int] | None = None,
        duration_ms: int | None = None,
    ) -> None:
        nonlocal seq_counter
        seq_counter += 1
        clean_text = redact_sensitive_text(status_text, app_settings=resolved_app)
        clean_payload = payload or {}
        if event_bus is not None and int_run_id is not None:
            event_bus.emit(
                int_run_id,
                agent,
                event_type,
                clean_text,
                progress=progress,
                payload=clean_payload,
            )
        if repo is not None and int_run_id is not None and not bus_persists_steps:
            repo.append_step(
                run_id=int_run_id,
                seq_no=seq_counter,
                agent_name=agent,
                event_type=event_type.value,
                status_text=clean_text,
                payload_json=clean_payload,
                duration_ms=duration_ms,
            )

    def _finalize(
        *,
        status: PipelineStatus,
        findings: tuple[Finding, ...] = (),
        diagnosis_summary: dict[str, Any] | None = None,
        attempts: tuple[PipelineAttempt, ...] = (),
        submitted_candidate_id: str | None = None,
        verification_result: VerificationResult | None = None,
        stop_reason: str = "",
        best_candidate_adapter: Any = None,
    ) -> PipelineResult:
        total_sec = round(time.perf_counter() - t_start, 6)
        res = PipelineResult(
            run_id=run_key,
            status=status,
            findings=findings,
            diagnosis_summary=diagnosis_summary or {},
            attempts=attempts,
            submitted_candidate_id=submitted_candidate_id,
            verification_result=verification_result,
            stop_reason=redact_sensitive_text(stop_reason, app_settings=resolved_app),
            total_time_sec=total_sec,
            chooser_used=chooser_used,
            mlflow_run_id=None,
            best_candidate_adapter=best_candidate_adapter,
        )
        mlf_id = _log_mlflow_summary(app_settings=resolved_app, run_key=run_key, result=res)
        if mlf_id is not None:
            res = res.model_copy(update={"mlflow_run_id": mlf_id})

        terminal_event = (
            RunEventType.RUN_FAILED if status == PipelineStatus.FAILED else RunEventType.RUN_FINISHED
        )
        _emit(
            "pipeline",
            terminal_event,
            f"Pipeline finished with status={status.value}: {res.stop_reason}",
            payload={
                "status": status.value,
                "submitted_candidate_id": submitted_candidate_id,
                "stop_reason": res.stop_reason,
                "total_time_sec": total_sec,
            },
        )

        if repo is not None and int_run_id is not None:
            run_row = repo.get_run(int_run_id)
            if run_row is not None:
                if status == PipelineStatus.ACCEPTED_AWAITING_APPROVAL:
                    mark_run_awaiting_approval(
                        repo,
                        int_run_id,
                        accepted_repair=submitted_candidate_id or "accepted",
                        final_metrics={
                            "targeted_gain": (
                                float(verification_result.targeted_gain)
                                if verification_result is not None
                                else 0.0
                            ),
                            "harm_elsewhere": (
                                float(verification_result.harm_elsewhere)
                                if verification_result is not None
                                else 0.0
                            ),
                        },
                    )
                elif status == PipelineStatus.NO_FAILURE_DETECTED:
                    run_row.status = "completed"
                elif status == PipelineStatus.FAILED:
                    run_row.status = "failed"
                else:
                    run_row.status = "no_safe_repair"

                run_row.mlflow_run_id = mlf_id
                run_row.finished_at = datetime.now(UTC)
                run_row.final_metrics_json = {
                    **(run_row.final_metrics_json or {}),
                    "_input_fingerprint": input_fp,
                    "_pipeline_result": res.model_dump(mode="json"),
                }
                repo.session.flush()

        _PIPELINE_RUN_CACHE[run_key] = (input_fp, res)
        return res

    _emit("pipeline", RunEventType.RUN_STARTED, f"Started repair pipeline for run {run_key}.")

    try:
        # Stage 1: Verify split integrity (public manifest only for non-Verifier stages)
        if not verify_split_integrity(manifest):
            return _finalize(
                status=PipelineStatus.FAILED,
                stop_reason="Split manifest integrity check failed.",
            )

        pub_manifest = to_public_manifest(manifest)
        public_overrides = {
            k: v
            for k, v in (split_parquet_overrides or {}).items()
            if k in {SplitName.TRAIN, SplitName.VALIDATION}
        }

        # Stage 2: Run detectors on TRAIN + VALIDATION
        findings_list: list[Finding] = []
        sg_f = detect_subgroup_drop(
            adapter,
            pub_manifest,
            settings,
            app_settings=resolved_app,
            split_parquet_overrides=public_overrides,
            seed=resolved_seed,
        )
        if sg_f is not None:
            findings_list.append(sg_f)

        noise_res = inspect_noisy_labels(
            adapter,
            pub_manifest,
            settings,
            app_settings=resolved_app,
            split_parquet_overrides=public_overrides,
            seed=resolved_seed,
        )
        if noise_res.finding is not None:
            findings_list.append(noise_res.finding)

        shift_f = detect_data_shift(
            pub_manifest,
            settings,
            app_settings=resolved_app,
            split_parquet_overrides=public_overrides,
            seed=resolved_seed,
        )
        if shift_f is not None:
            findings_list.append(shift_f)

        findings_list.sort(key=lambda f: f.severity, reverse=True)
        findings_tuple = tuple(findings_list)
        _emit(
            "detectors",
            RunEventType.DETECTOR_RESULT,
            f"Detectors completed: {len(findings_tuple)} finding(s).",
            payload={
                "n_findings": len(findings_tuple),
                "failure_types": [f.failure_type.value for f in findings_tuple],
            },
        )

        if not findings_tuple:
            _emit(
                "stop_rules",
                RunEventType.STOP_TRIGGERED,
                "No failures detected; original model is kept.",
            )
            return _finalize(
                status=PipelineStatus.NO_FAILURE_DETECTED,
                findings=(),
                diagnosis_summary={"n_findings": 0, "status": "clean"},
                stop_reason="No failure detected on VALIDATION/TRAIN.",
            )

        # Stage 3: Diagnostics
        diagnosis: Diagnosis = run_diagnostics(
            adapter,
            pub_manifest,
            settings,
            findings=findings_tuple,
            app_settings=resolved_app,
            split_parquet_overrides=public_overrides,
            seed=resolved_seed,
        )
        diag_summary = {
            "n_findings": len(diagnosis.findings),
            "primary_failure": diagnosis.findings[0].failure_type.value,
            "top_features": list(diagnosis.feature_importance.keys())[:5],
            "n_groups": len(diagnosis.per_group_metrics),
        }
        _emit(
            "diagnostics",
            RunEventType.DIAGNOSTIC_RESULT,
            f"Diagnostics completed for {diag_summary['primary_failure']}.",
            payload=diag_summary,
        )

        # Stage 4: Repair loop
        run_state = RepairRunState()
        catalog = build_action_catalog(registry)
        tried_actions: list[str] = []
        repair_history: list[RepairResult] = []
        attempts: list[PipelineAttempt] = []
        candidates: list[tuple[ActionSpec, RepairResult, float]] = []
        loop_stop_reason = "attempt_budget_exhausted"

        for attempt_idx in range(resolved_app.repair_max_attempts):
            available, masked = filter_available_actions(
                catalog,
                adapter=adapter,
                findings=diagnosis.findings,
                tried_actions=tried_actions,
                registry=registry,
            )
            ctx = build_context_vector(
                diagnosis,
                adapter.metadata,
                pub_manifest,
                time_used=time.perf_counter() - t_start,
                tried=tried_actions,
                settings=resolved_app,
            )
            decision = active_chooser.select_action(ctx, available)
            _emit(
                "chooser",
                RunEventType.CHOOSER_SELECTED,
                fallback_note or f"Chooser ({chooser_used}) selected '{decision.selected_repair}'.",
                payload={
                    "selected_repair": decision.selected_repair,
                    "chooser_used": chooser_used,
                    "expected_reward": decision.expected_reward,
                    "masked_count": len(masked),
                },
                progress={"current": attempt_idx + 1, "total": resolved_app.repair_max_attempts},
            )

            if decision.selected_repair in {STOP_ACTION_ID, "unavailable"}:
                loop_stop_reason = (
                    "Chooser selected STOP."
                    if decision.selected_repair == STOP_ACTION_ID
                    else "Chooser returned unavailable."
                )
                _emit("stop_rules", RunEventType.STOP_TRIGGERED, loop_stop_reason)
                break

            spec = next((s for s in available if s.action_id == decision.selected_repair), None)
            if spec is None or spec.is_stop:
                loop_stop_reason = "No actionable repair selected."
                break

            primary_f = diagnosis.findings[0]
            target_failure = (
                primary_f.failure_type if primary_f.failure_type in spec.targets else spec.targets[0]
            )
            matching_f = next(
                (f for f in diagnosis.findings if f.failure_type == target_failure), primary_f
            )
            repair_action = spec.to_repair_action(target_failure)

            _emit(
                "repair",
                RunEventType.REPAIR_STARTED,
                f"Executing repair '{spec.action_id}'.",
                payload={"action_id": spec.action_id, "repair_name": repair_action.repair_name},
            )
            try:
                repair_res = execute_repair(
                    repair_action,
                    adapter,
                    manifest,
                    settings,
                    run_id=None,
                    app_settings=resolved_app,
                    run_state=run_state,
                    split_parquet_overrides=public_overrides,
                    finding=matching_f,
                    diagnosis=diagnosis,
                    seed=resolved_seed,
                    registry=registry,
                )
            except Exception as exc:
                repair_res = RepairResult(
                    repair_name=repair_action.repair_name,
                    time_cost_sec=0.0,
                    status=RepairStatus.FAILED,
                    reason=redact_sensitive_text(
                        f"Repair crashed safely ({type(exc).__name__}): {exc}",
                        app_settings=resolved_app,
                    ),
                )

            reward = compute_reward(
                action=spec,
                repair_result=repair_res,
                finding=matching_f,
                app_settings=resolved_app,
            )
            active_chooser.update(ctx, spec, reward)

            tried_actions.append(spec.action_id)
            repair_history.append(repair_res)
            val_t_delta = float(repair_res.target_val_metrics.get("delta_accuracy", 0.0))
            val_o_delta = float(repair_res.overall_val_metrics.get("delta_accuracy", 0.0))
            attempts.append(
                PipelineAttempt(
                    action_id=spec.action_id,
                    repair_name=repair_res.repair_name,
                    status=repair_res.status,
                    time_cost_sec=repair_res.time_cost_sec,
                    reward=reward,
                    val_targeted_delta=val_t_delta,
                    val_overall_delta=val_o_delta,
                    reason=redact_sensitive_text(repair_res.reason, app_settings=resolved_app),
                )
            )
            if repair_res.status == RepairStatus.OK and repair_res.candidate_adapter is not None:
                candidates.append((spec, repair_res, reward))

            _emit(
                "repair",
                RunEventType.REPAIR_ATTEMPT_RESULT,
                f"Repair '{spec.action_id}' finished: status={repair_res.status.value}, reward={reward:+.4f}.",
                payload={
                    "action_id": spec.action_id,
                    "status": repair_res.status.value,
                    "reward": reward,
                    "val_targeted_delta": val_t_delta,
                    "val_overall_delta": val_o_delta,
                    "time_cost_sec": repair_res.time_cost_sec,
                },
                duration_ms=round(repair_res.time_cost_sec * 1000),
            )

            remaining_non_stop = [
                s for s in available if not s.is_stop and s.action_id != spec.action_id
            ]
            stop_dec = check_stop_rules(
                repair_history,
                elapsed_sec=time.perf_counter() - t_start,
                app_settings=resolved_app,
                candidate_pool_exhausted=(len(remaining_non_stop) == 0),
            )
            if stop_dec.should_stop:
                loop_stop_reason = stop_dec.message
                _emit("stop_rules", RunEventType.STOP_TRIGGERED, stop_dec.message)
                break

        # Stage 5: Pick best VALIDATION candidate that beats original, Critic, then 1x verify_repair
        improving = [
            item
            for item in candidates
            if item[1].target_val_metrics.get("delta_accuracy", 0.0) > 0.0
            or item[1].overall_val_metrics.get("delta_accuracy", 0.0) > 0.0
        ]
        if not improving:
            return _finalize(
                status=PipelineStatus.NO_SAFE_REPAIR_ORIGINAL_KEPT,
                findings=findings_tuple,
                diagnosis_summary=diag_summary,
                attempts=tuple(attempts),
                submitted_candidate_id=None,
                verification_result=None,
                stop_reason=(
                    f"{loop_stop_reason} No candidate beat original on VALIDATION; original kept."
                ),
            )

        best_spec, best_res, _ = select_best_candidate(
            improving,
            findings=diagnosis.findings,
            app_settings=resolved_app,
        )
        best_cand = best_res.candidate_adapter
        assert best_cand is not None
        best_target_f = next(
            (f for f in diagnosis.findings if f.failure_type in best_spec.targets),
            diagnosis.findings[0],
        )
        # Only SUBGROUP_DROP.affected_group (or NOISY_LABELS.suspect_concentration_group) is a subgroup;
        # DATA_SHIFT.affected_group lists feature names and must not be passed as a subgroup mask.
        if best_target_f.failure_type == best_target_f.failure_type.SUBGROUP_DROP:
            resolved_target_group = best_target_f.affected_group
            verify_finding: Finding | None = best_target_f
        elif best_target_f.failure_type == best_target_f.failure_type.NOISY_LABELS:
            resolved_target_group = best_target_f.suspect_concentration_group
            verify_finding = best_target_f
        else:
            resolved_target_group = None
            verify_finding = None

        critic_report = run_critic_checks(
            original_adapter=adapter,
            candidate_adapter=best_cand,
            manifest=pub_manifest,
            settings=settings,
            app_settings=resolved_app,
            repair_result=best_res,
            finding=verify_finding,
            target_group=resolved_target_group,
            split_parquet_overrides=public_overrides,
        )
        if not critic_report.passed:
            _emit(
                "critic",
                RunEventType.STOP_TRIGGERED,
                f"Critic vetoed candidate '{best_spec.action_id}': {critic_report.reason}",
            )
            return _finalize(
                status=PipelineStatus.CRITIC_VETO,
                findings=findings_tuple,
                diagnosis_summary=diag_summary,
                attempts=tuple(attempts),
                submitted_candidate_id=best_spec.action_id,
                verification_result=None,
                stop_reason=critic_report.reason,
            )

        ver = verify_repair(
            original_adapter=adapter,
            candidate_adapter=best_cand,
            manifest=manifest,
            settings=settings,
            run_id=run_key,
            verifier_token=verifier_token,
            app_settings=resolved_app,
            finding=verify_finding,
            target_group=resolved_target_group,
            repair_name=best_spec.repair_name,
            repair_parameters=best_spec.parameters,
            precheck_repair_result=best_res,
            split_parquet_overrides=split_parquet_overrides,
            use_critic=False,
        )
        _emit(
            "verifier",
            RunEventType.VERIFIER_RESULT,
            ver.reason,
            payload={
                "accepted": ver.accepted,
                "targeted_gain": ver.targeted_gain,
                "harm_elsewhere": ver.harm_elsewhere,
                "cached": ver.cached,
            },
        )

        final_status = (
            PipelineStatus.ACCEPTED_AWAITING_APPROVAL
            if ver.accepted
            else PipelineStatus.NO_SAFE_REPAIR_ORIGINAL_KEPT
        )
        return _finalize(
            status=final_status,
            findings=findings_tuple,
            diagnosis_summary=diag_summary,
            attempts=tuple(attempts),
            submitted_candidate_id=best_spec.action_id,
            verification_result=ver,
            stop_reason=ver.reason,
            best_candidate_adapter=best_cand,
        )

    except Exception as exc:
        safe_msg = redact_sensitive_text(
            f"Pipeline failed safely ({type(exc).__name__}): {exc}", app_settings=resolved_app
        )
        return _finalize(status=PipelineStatus.FAILED, stop_reason=safe_msg)
