"""Thin LangGraph agent nodes delegating all ML work to existing ModelMedic modules."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from modelmedic.agents.events import AgentEventEmitter
from modelmedic.agents.state import AgentWorkflowState
from modelmedic.chooser import (
    STOP_ACTION_ID,
    ActionSpec,
    build_action_catalog,
    build_context_vector,
    compute_reward,
    filter_available_actions,
    select_best_candidate,
)
from modelmedic.data.settings_loader import AppSettings
from modelmedic.detectors import detect_data_shift, detect_subgroup_drop, inspect_noisy_labels
from modelmedic.diagnostics import run_diagnostics
from modelmedic.llm import GroundedExplainResult, build_evidence_block, explain_run
from modelmedic.llm.client import LLMClient
from modelmedic.pipeline.run_loop import _PIPELINE_RUN_CACHE, redact_sensitive_text
from modelmedic.repairs.base import load_repair_splits
from modelmedic.repairs.runner import RepairRunState, execute_repair
from modelmedic.types import (
    Diagnosis,
    Finding,
    PipelineAttempt,
    PipelineResult,
    PipelineStatus,
    RepairResult,
    RepairStatus,
    RunEventType,
)
from modelmedic.verifier import check_stop_rules, run_critic_checks, verify_repair


def _emitter(state: AgentWorkflowState) -> AgentEventEmitter:
    return state["emitter"]


def inspector_node(state: AgentWorkflowState) -> dict[str, Any]:
    """Run subgroup, noise, and shift detectors on TRAIN/VALIDATION only."""
    em = _emitter(state)
    t0 = time.perf_counter()
    em.emit("Inspector", RunEventType.DETECTOR_PROGRESS, "started", "Running detectors on VALIDATION.")

    pub = state["pub_manifest"]
    ds_settings = state["settings"]
    app_settings = state["app_settings"]
    pub_ov = state["public_overrides"]
    seed = state["seed"]
    adapter = state["adapter"]

    findings: list[Finding] = []
    sg_f = detect_subgroup_drop(
        adapter,
        pub,
        ds_settings,
        app_settings=app_settings,
        split_parquet_overrides=pub_ov,
        seed=seed,
    )
    if sg_f is not None:
        findings.append(sg_f)
    em.emit(
        "Inspector",
        RunEventType.DETECTOR_PROGRESS,
        "started",
        "Detector subgroup complete.",
        progress={"current": 1, "total": 3},
        payload={"detected": sg_f is not None},
    )

    noise_res = inspect_noisy_labels(
        adapter,
        pub,
        ds_settings,
        app_settings=app_settings,
        split_parquet_overrides=pub_ov,
        seed=seed,
    )
    if noise_res.finding is not None:
        findings.append(noise_res.finding)
    em.emit(
        "Inspector",
        RunEventType.DETECTOR_PROGRESS,
        "started",
        "Detector noise complete.",
        progress={"current": 2, "total": 3},
        payload={"detected": noise_res.finding is not None},
    )

    shift_f = detect_data_shift(
        pub,
        ds_settings,
        app_settings=app_settings,
        split_parquet_overrides=pub_ov,
        seed=seed,
    )
    if shift_f is not None:
        findings.append(shift_f)
    em.emit(
        "Inspector",
        RunEventType.DETECTOR_PROGRESS,
        "succeeded",
        "Detector shift complete.",
        progress={"current": 3, "total": 3},
        payload={"detected": shift_f is not None},
    )

    findings.sort(key=lambda f: f.severity, reverse=True)
    em.emit(
        "Inspector",
        RunEventType.DETECTOR_RESULT,
        "succeeded",
        f"Inspector found {len(findings)} failure(s).",
        payload={"n_findings": len(findings)},
        duration_ms=int((time.perf_counter() - t0) * 1000),
    )
    return {"findings": findings}


def investigator_node(state: AgentWorkflowState) -> dict[str, Any]:
    """Run diagnostics on VALIDATION for active findings."""
    em = _emitter(state)
    findings = state.get("findings", [])
    if not findings:
        em.emit("Investigator", RunEventType.DIAGNOSTIC_RESULT, "succeeded", "No failures; diagnostics skipped.")
        return {"diagnosis": None, "diag_summary": {"n_findings": 0, "status": "clean"}}

    t0 = time.perf_counter()
    em.emit("Investigator", RunEventType.DIAGNOSTIC_RESULT, "started", "Running root-cause diagnostics.")
    diag: Diagnosis = run_diagnostics(
        state["adapter"],
        state["pub_manifest"],
        state["settings"],
        findings=tuple(findings),
        app_settings=state["app_settings"],
        split_parquet_overrides=state["public_overrides"],
        seed=state["seed"],
    )
    diag_summary: dict[str, Any] = {
        "n_findings": len(diag.findings),
        "primary_failure": diag.findings[0].failure_type.value,
        "top_features": list(diag.feature_importance.keys())[:5],
        "n_groups": len(diag.per_group_metrics),
    }
    em.emit(
        "Investigator",
        RunEventType.DIAGNOSTIC_RESULT,
        "succeeded",
        f"Diagnostics completed for {diag_summary['primary_failure']}.",
        payload=diag_summary,
        duration_ms=int((time.perf_counter() - t0) * 1000),
    )
    return {"diagnosis": diag, "diag_summary": diag_summary}


def strategist_node(state: AgentWorkflowState) -> dict[str, Any]:
    """Read Chooser's selected ActionSpec and explain it; never selects or reranks repairs."""
    em = _emitter(state)
    findings = state.get("findings", [])
    diag = state.get("diagnosis")
    if not findings or diag is None:
        em.emit("Strategist", RunEventType.CHOOSER_SELECTED, "succeeded", "No repair needed.")
        return {"selected_spec": None, "strategist_explanation": "No failures detected."}

    catalog = build_action_catalog(state["registry"])
    available, _ = filter_available_actions(
        catalog,
        adapter=state["adapter"],
        findings=diag.findings,
        tried_actions=(),
        registry=state["registry"],
    )
    ctx = build_context_vector(
        diag,
        state["adapter"].metadata,
        state["pub_manifest"],
        time_used=max(0.0, time.perf_counter() - state["t_start"]),
        tried=(),
        settings=state["app_settings"],
    )
    decision = state["chooser"].select_action(ctx, available)
    chosen_spec = next((s for s in available if s.action_id == decision.selected_repair), None)

    # Explain-only: Strategist explains the chooser's choice; chosen_spec is never altered.
    ev = build_evidence_block(
        run_id=state["run_id"],
        status="CHOOSER_SELECTED",
        findings=tuple(f"{f.failure_type.value}:{f.severity:.4f}" for f in findings),
        diagnosis_summary=str(state.get("diag_summary", {}).get("primary_failure", "")),
        submitted_repair=decision.selected_repair,
    )
    explanation = explain_run(
        ev,
        f"Why was {decision.selected_repair} selected?",
        settings=state["app_settings"],
    ).text
    em.emit(
        "Strategist",
        RunEventType.CHOOSER_SELECTED,
        "succeeded",
        f"Chooser selected '{decision.selected_repair}'.",
        payload={"action_id": decision.selected_repair, "chooser": state["chooser_used"]},
    )
    return {"selected_spec": chosen_spec, "strategist_explanation": explanation}


def fixer_node(state: AgentWorkflowState) -> dict[str, Any]:
    """Execute bounded repair attempts on TRAIN/VALIDATION and pick best VALIDATION candidate."""
    em = _emitter(state)
    findings = state.get("findings", [])
    diag = state.get("diagnosis")
    first_spec = state.get("selected_spec")
    if not findings or diag is None or first_spec is None or first_spec.is_stop:
        return {"attempts": [], "candidates": [], "best_spec": None, "best_res": None}

    app_settings = state["app_settings"]
    catalog = build_action_catalog(state["registry"])
    max_attempts = max(1, app_settings.repair_max_attempts)
    run_state = RepairRunState()
    tried_ids: list[str] = []
    repair_history: list[RepairResult] = []
    attempts: list[PipelineAttempt] = []
    candidates: list[tuple[ActionSpec, RepairResult, float]] = []

    for idx in range(1, max_attempts + 1):
        ctx = build_context_vector(
            diag,
            state["adapter"].metadata,
            state["pub_manifest"],
            time_used=max(0.0, time.perf_counter() - state["t_start"]),
            tried=tried_ids,
            settings=app_settings,
        )
        avail, _ = filter_available_actions(
            catalog,
            adapter=state["adapter"],
            findings=diag.findings,
            tried_actions=tried_ids,
            registry=state["registry"],
        )
        if idx == 1:
            spec = first_spec
        else:
            decision = state["chooser"].select_action(ctx, avail)
            if decision.selected_repair in {STOP_ACTION_ID, "unavailable"}:
                em.emit("Fixer", RunEventType.STOP_TRIGGERED, "succeeded", "Chooser selected STOP.")
                break
            found = next((s for s in avail if s.action_id == decision.selected_repair), None)
            if found is None or found.is_stop:
                break
            spec = found

        if spec.action_id == STOP_ACTION_ID or spec.is_stop:
            em.emit("Fixer", RunEventType.STOP_TRIGGERED, "succeeded", "Chooser selected STOP.")
            break

        primary_f = diag.findings[0]
        target_failure = (
            primary_f.failure_type if primary_f.failure_type in spec.targets else spec.targets[0]
        )
        matching_f = next((f for f in diag.findings if f.failure_type == target_failure), primary_f)
        repair_action = spec.to_repair_action(target_failure)

        tried_ids.append(spec.action_id)
        em.emit(
            "Fixer",
            RunEventType.REPAIR_STARTED,
            "started",
            f"Executing repair '{spec.action_id}' ({idx}/{max_attempts}).",
            progress={"current": idx, "total": max_attempts},
        )
        try:
            res = execute_repair(
                repair_action,
                state["adapter"],
                state["manifest"],
                state["settings"],
                run_id=None,
                app_settings=app_settings,
                run_state=run_state,
                split_parquet_overrides=state["public_overrides"],
                finding=matching_f,
                diagnosis=diag,
                seed=state["seed"],
                registry=state["registry"],
            )
        except Exception as exc:
            res = RepairResult(
                repair_name=repair_action.repair_name,
                time_cost_sec=0.0,
                status=RepairStatus.FAILED,
                reason=redact_sensitive_text(
                    f"Repair crashed safely ({type(exc).__name__}): {exc}",
                    app_settings=app_settings,
                ),
            )

        rew = compute_reward(
            action=spec,
            repair_result=res,
            finding=matching_f,
            app_settings=app_settings,
        )
        state["chooser"].update(ctx, spec, rew)
        repair_history.append(res)
        val_t_delta = float(res.target_val_metrics.get("delta_accuracy", 0.0))
        val_o_delta = float(res.overall_val_metrics.get("delta_accuracy", 0.0))
        attempts.append(
            PipelineAttempt(
                action_id=spec.action_id,
                repair_name=res.repair_name,
                status=res.status,
                time_cost_sec=res.time_cost_sec,
                reward=rew,
                val_targeted_delta=val_t_delta,
                val_overall_delta=val_o_delta,
                reason=redact_sensitive_text(res.reason, app_settings=app_settings),
            )
        )
        if res.status == RepairStatus.OK and res.candidate_adapter is not None:
            candidates.append((spec, res, rew))

        em.emit(
            "Fixer",
            RunEventType.REPAIR_ATTEMPT_RESULT,
            "succeeded" if res.status == RepairStatus.OK else "failed",
            f"Repair '{spec.action_id}' -> {res.status.value} (reward={rew:+.4f}).",
            payload={"reward": round(rew, 6)},
        )

        remaining_non_stop = [s for s in avail if not s.is_stop and s.action_id != spec.action_id]
        stop_dec = check_stop_rules(
            repair_history,
            elapsed_sec=time.perf_counter() - state["t_start"],
            app_settings=app_settings,
            candidate_pool_exhausted=(len(remaining_non_stop) == 0),
        )
        if stop_dec.should_stop:
            em.emit("Fixer", RunEventType.STOP_TRIGGERED, "succeeded", stop_dec.message)
            break

    improving = [
        item
        for item in candidates
        if item[1].target_val_metrics.get("delta_accuracy", 0.0) > 0.0
        or item[1].overall_val_metrics.get("delta_accuracy", 0.0) > 0.0
    ]
    if not improving:
        return {"attempts": attempts, "candidates": candidates, "best_spec": None, "best_res": None}

    best_spec, best_res, _ = select_best_candidate(
        improving,
        findings=diag.findings,
        app_settings=app_settings,
    )
    best_target_f = next(
        (f for f in diag.findings if f.failure_type in best_spec.targets),
        diag.findings[0],
    )
    if best_target_f.failure_type == best_target_f.failure_type.SUBGROUP_DROP:
        resolved_group = best_target_f.affected_group
        verify_finding: Finding | None = best_target_f
    elif best_target_f.failure_type == best_target_f.failure_type.NOISY_LABELS:
        resolved_group = best_target_f.suspect_concentration_group
        verify_finding = best_target_f
    else:
        resolved_group = None
        verify_finding = None

    return {
        "attempts": attempts,
        "candidates": candidates,
        "best_spec": best_spec,
        "best_res": best_res,
        "verify_finding": verify_finding,
        "resolved_target_group": resolved_group,
    }


def critic_node(state: AgentWorkflowState) -> dict[str, Any]:
    """Run deterministic Critic checks on VALIDATION before any holdout read."""
    em = _emitter(state)
    best_res = state.get("best_res")
    best_spec = state.get("best_spec")
    if best_res is None or best_res.candidate_adapter is None or best_spec is None:
        return {"critic_passed": True, "critic_reason": "no_candidate"}

    report = run_critic_checks(
        original_adapter=state["adapter"],
        candidate_adapter=best_res.candidate_adapter,
        manifest=state["pub_manifest"],
        settings=state["settings"],
        app_settings=state["app_settings"],
        repair_result=best_res,
        finding=state.get("verify_finding"),
        target_group=state.get("resolved_target_group"),
        split_parquet_overrides=state["public_overrides"],
    )
    em.emit(
        "Critic",
        RunEventType.STOP_TRIGGERED if not report.passed else RunEventType.DIAGNOSTIC_RESULT,
        "succeeded" if report.passed else "failed",
        f"Critic {'passed' if report.passed else 'vetoed'}: {report.reason}",
        payload={"critic_passed": report.passed},
    )
    return {"critic_passed": report.passed, "critic_reason": report.reason}


def secondary_validation_node(state: AgentWorkflowState) -> dict[str, Any]:
    """Validation-only non-target group harm + finite-prediction check for `parallel_critic`."""
    em = _emitter(state)
    best_res = state.get("best_res")
    if best_res is None or best_res.candidate_adapter is None:
        return {"secondary_val_passed": True, "secondary_val_reason": "no_candidate"}

    _, val_df, _ = load_repair_splits(
        state["pub_manifest"],
        state["settings"],
        split_parquet_overrides=state["public_overrides"],
        max_rows=state["app_settings"].repair_sample_rows,
        seed=state["seed"],
    )
    meta_feats = best_res.candidate_adapter.metadata.feature_names
    feat_cols = (
        [c for c in meta_feats if c in val_df.columns]
        if meta_feats
        else [c for c in val_df.columns if c not in {"_mm_row_id", state["settings"].target_column}]
    )
    cand_preds = np.asarray(best_res.candidate_adapter.predict(val_df[feat_cols]))
    orig_preds = np.asarray(state["adapter"].predict(val_df[feat_cols]))
    if len(cand_preds) != len(val_df) or np.any(np.isnan(cand_preds.astype(float))):
        reason = "Invalid or non-finite candidate predictions on VALIDATION."
        em.emit("Critic", RunEventType.STOP_TRIGGERED, "failed", reason, payload={"secondary_val_passed": False})
        return {"secondary_val_passed": False, "secondary_val_reason": reason}

    y_val = val_df[state["settings"].target_column].to_numpy()
    target_group = state.get("resolved_target_group")
    tol = state["app_settings"].verifier_max_harm_tolerance
    min_n = state["app_settings"].detector_min_group_size
    worst_drop = 0.0
    worst_grp = ""
    for col in state["settings"].sensitive_columns:
        if col not in val_df.columns:
            continue
        col_vals = val_df[col].astype(str)
        for gval in col_vals.unique():
            gkey = f"{col}={gval}"
            if target_group and gkey == target_group:
                continue
            mask = (col_vals == gval).to_numpy()
            if int(np.sum(mask)) < min_n:
                continue
            drop = float(np.mean(y_val[mask] == orig_preds[mask]) - np.mean(y_val[mask] == cand_preds[mask]))
            if drop > worst_drop:
                worst_drop = drop
                worst_grp = gkey

    ok = worst_drop <= tol
    reason = (
        f"Validation non-target harm check passed (max_drop={worst_drop:.4f} <= {tol:.4f})."
        if ok
        else f"Validation non-target harm veto on {worst_grp} (drop={worst_drop:.4f} > {tol:.4f})."
    )
    em.emit(
        "Critic",
        RunEventType.DIAGNOSTIC_RESULT if ok else RunEventType.STOP_TRIGGERED,
        "succeeded" if ok else "failed",
        reason,
        payload={"secondary_val_passed": ok, "val_non_target_max_drop": round(worst_drop, 6)},
    )
    return {"secondary_val_passed": ok, "secondary_val_reason": reason}


def verifier_node(state: AgentWorkflowState) -> dict[str, Any]:
    """Deterministic Verifier node (no LLM); skips holdout read on Critic veto or no candidate."""
    em = _emitter(state)
    findings = state.get("findings", [])
    attempts = tuple(state.get("attempts", []))
    diag_summary = state.get("diag_summary", {})
    best_spec = state.get("best_spec")
    best_res = state.get("best_res")
    critic_passed = state.get("critic_passed", True)
    sec_passed = state.get("secondary_val_passed", True)

    def _finalize(
        *,
        status: PipelineStatus,
        submitted_id: str | None = None,
        ver: Any = None,
        stop_reason: str = "",
    ) -> dict[str, Any]:
        elapsed = round(time.perf_counter() - state["t_start"], 4)
        res = PipelineResult(
            run_id=state["run_id"],
            status=status,
            findings=tuple(findings),
            diagnosis_summary=diag_summary,
            attempts=attempts,
            submitted_candidate_id=submitted_id,
            verification_result=ver,
            stop_reason=stop_reason,
            total_time_sec=elapsed,
            chooser_used=state["chooser_used"],
        )
        em.emit(
            "Verifier",
            RunEventType.RUN_FINISHED,
            "succeeded",
            f"Run finished with status {status.value}.",
            payload={"elapsed_sec": elapsed},
        )
        repo = state.get("repo")
        int_run_id = state.get("int_run_id")
        if repo is not None and int_run_id is not None:
            run_row = repo.get_run(int_run_id)
            if run_row is not None:
                if status == PipelineStatus.ACCEPTED_AWAITING_APPROVAL:
                    run_row.status = "awaiting_approval"
                elif status == PipelineStatus.NO_FAILURE_DETECTED:
                    run_row.status = "completed"
                elif status == PipelineStatus.FAILED:
                    run_row.status = "failed"
                else:
                    run_row.status = "no_safe_repair"
                run_row.accepted_repair = submitted_id if (ver is not None and ver.accepted) else None
                run_row.final_metrics_json = {
                    "_input_fingerprint": state["input_fp"],
                    "_pipeline_result": res.model_dump(mode="json"),
                }
        _PIPELINE_RUN_CACHE[state["run_id"]] = (state["input_fp"], res)
        return {"verification_result": ver, "pipeline_result": res}

    if not findings:
        return _finalize(
            status=PipelineStatus.NO_FAILURE_DETECTED,
            stop_reason="No failure detected on VALIDATION; original model kept.",
        )

    if best_res is None or best_res.candidate_adapter is None or best_spec is None:
        return _finalize(
            status=PipelineStatus.NO_SAFE_REPAIR_ORIGINAL_KEPT,
            stop_reason="No candidate beat original on VALIDATION; original kept.",
        )

    if not (critic_passed and sec_passed):
        reason = (
            state.get("critic_reason", "Critic veto")
            if not critic_passed
            else state.get("secondary_val_reason", "Critic veto")
        )
        return _finalize(
            status=PipelineStatus.CRITIC_VETO,
            submitted_id=best_spec.action_id,
            stop_reason=reason,
        )

    em.emit("Verifier", RunEventType.VERIFIER_RESULT, "started", "Running deterministic verification.")
    ver = verify_repair(
        original_adapter=state["adapter"],
        candidate_adapter=best_res.candidate_adapter,
        manifest=state["manifest"],
        settings=state["settings"],
        run_id=state["run_id"],
        verifier_token=state.get("verifier_token"),
        app_settings=state["app_settings"],
        finding=state.get("verify_finding"),
        target_group=state.get("resolved_target_group"),
        repair_name=best_spec.repair_name,
        repair_parameters=best_spec.parameters,
        precheck_repair_result=best_res,
        split_parquet_overrides=state.get("split_parquet_overrides"),
        use_critic=False,
    )
    em.emit(
        "Verifier",
        RunEventType.VERIFIER_RESULT,
        "succeeded",
        ver.reason,
        payload={
            "accepted": ver.accepted,
            "targeted_gain": ver.targeted_gain,
            "harm_elsewhere": ver.harm_elsewhere,
        },
    )
    final_status = (
        PipelineStatus.ACCEPTED_AWAITING_APPROVAL
        if ver.accepted
        else PipelineStatus.NO_SAFE_REPAIR_ORIGINAL_KEPT
    )
    return _finalize(
        status=final_status,
        submitted_id=best_spec.action_id,
        ver=ver,
        stop_reason=ver.reason,
    )


def chat_assistant_answer(
    result: PipelineResult,
    question: str,
    *,
    app_settings: AppSettings | None = None,
    client: LLMClient | None = None,
    fake_response: str | None = None,
) -> GroundedExplainResult:
    """Out-of-band Chat Assistant answering questions from saved `PipelineResult` evidence only."""
    ver = result.verification_result
    ev = build_evidence_block(
        run_id=result.run_id,
        status=result.status.value,
        findings=tuple(f"{f.failure_type.value}:{f.severity:.4f}" for f in result.findings),
        diagnosis_summary=str(result.diagnosis_summary.get("primary_failure", "")),
        repairs_tried=tuple(f"{a.action_id}:{a.status.value}" for a in result.attempts),
        submitted_repair=result.submitted_candidate_id,
        accepted=ver.accepted if ver is not None else False,
        targeted_gain=ver.targeted_gain if ver is not None else None,
        harm_elsewhere=ver.harm_elsewhere if ver is not None else None,
        ci_low=ver.confidence_interval.lower if (ver is not None and ver.confidence_interval is not None) else None,
        ci_high=ver.confidence_interval.upper if (ver is not None and ver.confidence_interval is not None) else None,
        verification_reason=ver.reason if ver is not None else result.stop_reason,
    )
    return explain_run(
        ev,
        question,
        settings=app_settings,
        client=client,
        fake_response=fake_response,
    )
