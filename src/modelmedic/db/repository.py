"""M1 Repository layer: dataset, model, scenario, run, step, and append-only audit_log."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from modelmedic.db.models import (
    Approval,
    AuditLog,
    BenchmarkRunResult,
    ChatMessage,
    ChooserVersion,
    Dataset,
    ModelRecord,
    Run,
    Scenario,
    Step,
)


class Repository:
    """Thin data-access layer for Milestone 1 entities."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def create_dataset(
        self,
        name: str,
        source: str,
        parquet_path: str,
        row_count: int,
        col_count: int,
        settings_json: dict[str, Any],
    ) -> Dataset:
        ds = Dataset(
            name=name,
            source=source,
            parquet_path=parquet_path,
            row_count=row_count,
            col_count=col_count,
            settings_json=settings_json,
        )
        self.session.add(ds)
        self.session.flush()
        return ds

    def get_dataset(self, dataset_id: int) -> Dataset | None:
        return self.session.get(Dataset, dataset_id)

    def get_dataset_by_name(self, name: str) -> Dataset | None:
        return self.session.scalars(select(Dataset).where(Dataset.name == name)).first()

    def get_or_create_dataset(
        self,
        name: str,
        source: str,
        parquet_path: str,
        row_count: int,
        col_count: int,
        settings_json: dict[str, Any],
    ) -> Dataset:
        existing = self.get_dataset_by_name(name)
        if existing is not None:
            return existing
        return self.create_dataset(
            name=name,
            source=source,
            parquet_path=parquet_path,
            row_count=row_count,
            col_count=col_count,
            settings_json=settings_json,
        )

    def create_model(
        self,
        name: str,
        model_family: str,
        adapter_level: str,
        task_type: str,
        artifact_path: str,
        library_versions_json: dict[str, Any],
        dataset_id: int | None = None,
        preprocessor_path: str | None = None,
    ) -> ModelRecord:
        model = ModelRecord(
            dataset_id=dataset_id,
            name=name,
            model_family=model_family,
            adapter_level=adapter_level,
            task_type=task_type,
            artifact_path=artifact_path,
            preprocessor_path=preprocessor_path,
            library_versions_json=library_versions_json,
        )
        self.session.add(model)
        self.session.flush()
        return model

    def get_model(self, model_id: int) -> ModelRecord | None:
        return self.session.get(ModelRecord, model_id)

    def get_or_create_model(
        self,
        name: str,
        model_family: str,
        adapter_level: str,
        task_type: str,
        artifact_path: str,
        library_versions_json: dict[str, Any],
        dataset_id: int | None = None,
        preprocessor_path: str | None = None,
    ) -> ModelRecord:
        existing = self.session.scalars(
            select(ModelRecord).where(
                ModelRecord.dataset_id == dataset_id,
                ModelRecord.name == name,
                ModelRecord.artifact_path == artifact_path,
            )
        ).first()
        if existing is not None:
            return existing
        return self.create_model(
            name=name,
            model_family=model_family,
            adapter_level=adapter_level,
            task_type=task_type,
            artifact_path=artifact_path,
            library_versions_json=library_versions_json,
            dataset_id=dataset_id,
            preprocessor_path=preprocessor_path,
        )

    def create_scenario(
        self,
        dataset_id: int,
        model_id: int,
        failure_type: str,
        severity: float,
        seed: int,
        dataset_rows: int,
        ground_truth_json: dict[str, Any],
    ) -> Scenario:
        scen = Scenario(
            dataset_id=dataset_id,
            model_id=model_id,
            failure_type=failure_type,
            severity=severity,
            seed=seed,
            dataset_rows=dataset_rows,
            ground_truth_json=ground_truth_json,
        )
        self.session.add(scen)
        self.session.flush()
        return scen

    def get_scenario(self, scenario_id: int) -> Scenario | None:
        return self.session.get(Scenario, scenario_id)

    def create_run(
        self,
        dataset_id: int,
        model_id: int,
        status: str = "queued",
        scenario_id: int | None = None,
        topology: str = "parallel_critic",
        original_metrics_json: dict[str, Any] | None = None,
        mlflow_run_id: str | None = None,
    ) -> Run:
        run = Run(
            dataset_id=dataset_id,
            model_id=model_id,
            scenario_id=scenario_id,
            topology=topology,
            status=status,
            original_metrics_json=original_metrics_json,
            mlflow_run_id=mlflow_run_id,
        )
        self.session.add(run)
        self.session.flush()
        return run

    def get_run(self, run_id: int) -> Run | None:
        return self.session.get(Run, run_id)

    def append_step(
        self,
        run_id: int,
        seq_no: int,
        agent_name: str,
        event_type: str,
        status_text: str,
        payload_json: dict[str, Any],
        duration_ms: int | None = None,
    ) -> Step:
        step = Step(
            run_id=run_id,
            seq_no=seq_no,
            agent_name=agent_name,
            event_type=event_type,
            status_text=status_text,
            payload_json=payload_json,
            duration_ms=duration_ms,
        )
        self.session.add(step)
        self.session.flush()
        return step

    def list_steps(self, run_id: int) -> list[Step]:
        stmt = select(Step).where(Step.run_id == run_id).order_by(Step.seq_no.asc())
        return list(self.session.scalars(stmt).all())

    def append_audit_log(
        self,
        actor: str,
        action: str,
        entity_type: str,
        details_json: dict[str, Any],
        entity_id: int | None = None,
    ) -> AuditLog:
        """Append-only audit log writer (no update/delete operations exist)."""
        entry = AuditLog(
            actor=actor,
            action=action,
            entity_type=entity_type,
            entity_id=entity_id,
            details_json=details_json,
        )
        self.session.add(entry)
        self.session.flush()
        return entry

    def list_audit_logs(
        self, entity_type: str | None = None, entity_id: int | None = None
    ) -> list[AuditLog]:
        stmt = select(AuditLog).order_by(AuditLog.id.asc())
        if entity_type is not None:
            stmt = stmt.where(AuditLog.entity_type == entity_type)
        if entity_id is not None:
            stmt = stmt.where(AuditLog.entity_id == entity_id)
        return list(self.session.scalars(stmt).all())

    def get_approvals_for_runs(self, run_ids: list[int]) -> dict[int, Approval]:
        if not run_ids:
            return {}
        rows = self.session.scalars(select(Approval).where(Approval.run_id.in_(run_ids))).all()
        return {row.run_id: row for row in rows}

    def record_approval(
        self,
        run_id: int,
        decision: str,
        reviewer: str,
        notes: str | None = None,
    ) -> Approval:
        """Store or update human approval decision for a run (separate from Verifier acceptance)."""
        norm_decision = decision.strip().lower()
        if norm_decision not in {"approved", "rejected"}:
            raise ValueError(f"Approval decision must be 'approved' or 'rejected', got {decision!r}.")
        clean_reviewer = reviewer.strip()
        if not clean_reviewer:
            raise ValueError("Reviewer must be non-empty.")

        run = self.get_run(run_id)
        if run is None:
            raise ValueError(f"Run id={run_id} not found.")

        existing = self.session.scalar(select(Approval).where(Approval.run_id == run_id))
        now = datetime.now(UTC)
        if existing is not None:
            existing.decision = norm_decision
            existing.reviewer = clean_reviewer
            existing.notes = notes
            existing.decided_at = now
            approval = existing
        else:
            approval = Approval(
                run_id=run_id,
                decision=norm_decision,
                reviewer=clean_reviewer,
                notes=notes,
                decided_at=now,
            )
            self.session.add(approval)

        run.status = "completed" if norm_decision == "approved" else "no_safe_repair"
        if run.finished_at is None:
            run.finished_at = now
        self.session.flush()
        self.append_audit_log(
            actor=clean_reviewer,
            action=f"human_{norm_decision}",
            entity_type="run",
            entity_id=run_id,
            details_json={"decision": norm_decision, "has_notes": bool(notes)},
        )
        return approval

    def get_approval(self, run_id: int) -> Approval | None:
        return self.session.scalar(select(Approval).where(Approval.run_id == run_id))

    def save_chooser_version(
        self,
        *,
        algorithm: str,
        train_filter_json: dict[str, Any],
        weights_path: str,
        eval_metrics_json: dict[str, Any],
        trained_on_rows: int,
    ) -> ChooserVersion:
        """Persist a trained SmartChooser version artifact reference to `chooser_versions`."""
        record = ChooserVersion(
            algorithm=algorithm,
            train_filter_json=train_filter_json,
            weights_path=weights_path,
            eval_metrics_json=eval_metrics_json,
            trained_on_rows=trained_on_rows,
        )
        self.session.add(record)
        self.session.flush()
        return record

    def get_chooser_version(self, version_id: int) -> ChooserVersion | None:
        return self.session.get(ChooserVersion, version_id)

    def list_chooser_versions(self, *, algorithm: str | None = None) -> list[ChooserVersion]:
        stmt = select(ChooserVersion).order_by(ChooserVersion.id.asc())
        if algorithm is not None:
            stmt = stmt.where(ChooserVersion.algorithm == algorithm)
        return list(self.session.scalars(stmt))

    def save_benchmark_run_results(
        self,
        *,
        benchmark_id: str,
        rows: list[dict[str, Any]],
    ) -> int:
        """Persist aggregate benchmark run records (idempotent per benchmark_id+scenario_id+policy)."""
        existing = {
            (r.scenario_id, r.policy)
            for r in self.session.scalars(
                select(BenchmarkRunResult).where(BenchmarkRunResult.benchmark_id == benchmark_id)
            )
        }
        inserted = 0
        for row in rows:
            sc_id = str(row["scenario_id"])
            pol = str(row["policy"])
            if (sc_id, pol) in existing:
                continue
            rec = BenchmarkRunResult(
                benchmark_id=benchmark_id,
                scenario_id=sc_id,
                family=str(row.get("failure_family", row.get("family", ""))),
                model=str(row.get("model_family", row.get("model", ""))),
                dataset=str(row.get("dataset_name", row.get("dataset", ""))),
                policy=pol,
                status=str(row.get("final_status", row.get("status", ""))),
                accepted=bool(row.get("accepted", False)),
                verifier_gain=float(row.get("verifier_gain", 0.0)),
                verifier_harm=float(row.get("verifier_harm", 0.0)),
                final_gain=float(row.get("final_gain", 0.0)),
                test_overall_gain=float(row.get("test_overall_gain", 0.0)),
                test_weak_group_gain=float(row.get("test_weak_group_gain", 0.0)),
                attempts_count=int(row.get("attempts_count", 0)),
                time_sec=float(row.get("time_sec", 0.0)),
            )
            self.session.add(rec)
            existing.add((sc_id, pol))
            inserted += 1
        self.session.flush()
        return inserted

    def list_benchmark_run_results(
        self, *, benchmark_id: str | None = None
    ) -> list[BenchmarkRunResult]:
        stmt = select(BenchmarkRunResult).order_by(BenchmarkRunResult.id.asc())
        if benchmark_id is not None:
            stmt = stmt.where(BenchmarkRunResult.benchmark_id == benchmark_id)
        return list(self.session.scalars(stmt))

    def list_runs(self, *, limit: int = 20, offset: int = 0) -> tuple[list[Run], int]:
        total = self.session.scalar(select(func.count()).select_from(Run)) or 0
        stmt = select(Run).order_by(Run.id.desc()).limit(limit).offset(offset)
        return list(self.session.scalars(stmt)), total

    def list_models(self, *, limit: int = 20, offset: int = 0) -> tuple[list[ModelRecord], int]:
        total = self.session.scalar(select(func.count()).select_from(ModelRecord)) or 0
        stmt = select(ModelRecord).order_by(ModelRecord.id.desc()).limit(limit).offset(offset)
        return list(self.session.scalars(stmt)), total

    def save_chat_message(
        self,
        *,
        run_id: int,
        role: str,
        provider: str | None,
        content: str,
        numbers_verified: bool,
    ) -> ChatMessage:
        msg = ChatMessage(
            run_id=run_id,
            role=role,
            provider=provider,
            content=content,
            numbers_verified=numbers_verified,
        )
        self.session.add(msg)
        self.session.flush()
        return msg

    def list_chat_messages(
        self, run_id: int, *, limit: int = 50, offset: int = 0
    ) -> tuple[list[ChatMessage], int]:
        total = (
            self.session.scalar(
                select(func.count()).select_from(ChatMessage).where(ChatMessage.run_id == run_id)
            )
            or 0
        )
        stmt = (
            select(ChatMessage)
            .where(ChatMessage.run_id == run_id)
            .order_by(ChatMessage.id.asc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.scalars(stmt)), total

    def list_benchmark_run_results_paginated(
        self, *, benchmark_id: str | None = None, limit: int = 50, offset: int = 0
    ) -> tuple[list[BenchmarkRunResult], int]:
        count_stmt = select(func.count()).select_from(BenchmarkRunResult)
        stmt = select(BenchmarkRunResult).order_by(BenchmarkRunResult.id.asc())
        if benchmark_id is not None:
            count_stmt = count_stmt.where(BenchmarkRunResult.benchmark_id == benchmark_id)
            stmt = stmt.where(BenchmarkRunResult.benchmark_id == benchmark_id)
        total = self.session.scalar(count_stmt) or 0
        return list(self.session.scalars(stmt.limit(limit).offset(offset))), total
