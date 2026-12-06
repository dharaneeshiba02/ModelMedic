"""SQLAlchemy 2.x ORM models matching PLAN.md §4 (portable across MySQL 8 and SQLite)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# BIGINT AUTO_INCREMENT on MySQL 8; INTEGER PRIMARY KEY AUTOINCREMENT on SQLite
PKBigInt = BigInteger().with_variant(Integer, "sqlite")


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Declarative base for all ModelMedic database tables."""


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(PKBigInt, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    source: Mapped[str] = mapped_column(
        Enum("upload", "openml", "uci", "sklearn", name="dataset_source_enum", native_enum=False),
        nullable=False,
    )
    parquet_path: Mapped[str] = mapped_column(String(512), nullable=False)
    row_count: Mapped[int] = mapped_column(BigInteger, nullable=False)
    col_count: Mapped[int] = mapped_column(Integer, nullable=False)
    settings_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class ModelRecord(Base):
    __tablename__ = "models"
    __table_args__ = (
        Index("idx_models_dataset_created", "dataset_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(PKBigInt, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int | None] = mapped_column(
        PKBigInt, ForeignKey("datasets.id"), nullable=True
    )
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    model_family: Mapped[str] = mapped_column(
        Enum(
            "sklearn",
            "xgboost",
            "lightgbm",
            "catboost",
            "mlp",
            "onnx",
            name="model_family_enum",
            native_enum=False,
        ),
        nullable=False,
    )
    adapter_level: Mapped[str] = mapped_column(
        Enum("black_box", "refittable", name="adapter_level_enum", native_enum=False),
        nullable=False,
    )
    task_type: Mapped[str] = mapped_column(
        Enum("classification", "regression", name="task_type_enum", native_enum=False),
        nullable=False,
    )
    artifact_path: Mapped[str] = mapped_column(String(512), nullable=False)
    preprocessor_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    library_versions_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class Scenario(Base):
    __tablename__ = "scenarios"
    __table_args__ = (
        UniqueConstraint(
            "dataset_id", "model_id", "failure_type", "severity", "seed", name="uq_scenario"
        ),
        Index("idx_scenarios_filter", "failure_type", "dataset_id", "model_id"),
        Index("idx_scenarios_dataset_created", "dataset_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(PKBigInt, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        PKBigInt, ForeignKey("datasets.id"), nullable=False
    )
    model_id: Mapped[int] = mapped_column(
        PKBigInt, ForeignKey("models.id"), nullable=False
    )
    failure_type: Mapped[str] = mapped_column(
        Enum(
            "subgroup_drop",
            "noisy_labels",
            "data_shift",
            "calibration",
            "missing_data",
            "shortcut",
            name="failure_type_enum",
            native_enum=False,
        ),
        nullable=False,
    )
    severity: Mapped[float] = mapped_column(Numeric(4, 3), nullable=False)
    seed: Mapped[int] = mapped_column(Integer, nullable=False)
    dataset_rows: Mapped[int] = mapped_column(BigInteger, nullable=False)
    ground_truth_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class Run(Base):
    __tablename__ = "runs"
    __table_args__ = (
        Index("idx_runs_status_created", "status", "created_at"),
        Index("idx_runs_dataset_created", "dataset_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(PKBigInt, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        PKBigInt, ForeignKey("datasets.id"), nullable=False
    )
    model_id: Mapped[int] = mapped_column(
        PKBigInt, ForeignKey("models.id"), nullable=False
    )
    scenario_id: Mapped[int | None] = mapped_column(
        PKBigInt, ForeignKey("scenarios.id"), nullable=True
    )
    topology: Mapped[str] = mapped_column(
        Enum("plain_loop", "sequential_6", "parallel_critic", name="topology_enum", native_enum=False),
        nullable=False,
        default="parallel_critic",
    )
    status: Mapped[str] = mapped_column(
        Enum(
            "queued",
            "running",
            "awaiting_approval",
            "completed",
            "no_safe_repair",
            "failed",
            name="run_status_enum",
            native_enum=False,
        ),
        nullable=False,
    )
    original_metrics_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    final_metrics_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    accepted_repair: Mapped[str | None] = mapped_column(String(64), nullable=True)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class Step(Base):
    __tablename__ = "steps"
    __table_args__ = (
        UniqueConstraint("run_id", "seq_no", name="uq_run_seq"),
        Index("idx_steps_run_event", "run_id", "event_type"),
        Index("idx_steps_run_created", "run_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(PKBigInt, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(
        PKBigInt, ForeignKey("runs.id", ondelete="CASCADE"), nullable=False
    )
    seq_no: Mapped[int] = mapped_column(Integer, nullable=False)
    agent_name: Mapped[str] = mapped_column(String(32), nullable=False)
    event_type: Mapped[str] = mapped_column(String(48), nullable=False)
    status_text: Mapped[str] = mapped_column(String(255), nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class BenchmarkResult(Base):
    __tablename__ = "benchmark_results"
    __table_args__ = (
        UniqueConstraint("scenario_id", "action", name="uq_scenario_action"),
        Index("idx_bench_chooser_read", "dataset_id", "model_family", "action"),
        Index("idx_bench_scenario", "scenario_id"),
    )

    id: Mapped[int] = mapped_column(PKBigInt, primary_key=True, autoincrement=True)
    scenario_id: Mapped[int] = mapped_column(
        PKBigInt, ForeignKey("scenarios.id"), nullable=False
    )
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    model_family: Mapped[str] = mapped_column(String(32), nullable=False)
    dataset_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    context_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    metrics_before_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    metrics_after_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    problem_gain: Mapped[float] = mapped_column(Float, nullable=False)
    harm_elsewhere: Mapped[float] = mapped_column(Float, nullable=False)
    duration_sec: Mapped[float] = mapped_column(Float, nullable=False)
    reward: Mapped[float] = mapped_column(Float, nullable=False)
    accepted: Mapped[bool] = mapped_column(Boolean, nullable=False)
    reject_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class BenchmarkRunResult(Base):
    __tablename__ = "benchmark_run_results"
    __table_args__ = (
        UniqueConstraint("benchmark_id", "scenario_id", "policy", name="uq_bench_run_key"),
        Index("idx_bench_run_id", "benchmark_id"),
        Index("idx_bench_run_pol", "policy", "family", "model"),
    )

    id: Mapped[int] = mapped_column(PKBigInt, primary_key=True, autoincrement=True)
    benchmark_id: Mapped[str] = mapped_column(String(64), nullable=False)
    scenario_id: Mapped[str] = mapped_column(String(160), nullable=False)
    family: Mapped[str] = mapped_column(String(32), nullable=False)
    model: Mapped[str] = mapped_column(String(32), nullable=False)
    dataset: Mapped[str] = mapped_column(String(64), nullable=False)
    policy: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(48), nullable=False)
    accepted: Mapped[bool] = mapped_column(Boolean, nullable=False)
    verifier_gain: Mapped[float] = mapped_column(Float, nullable=False)
    verifier_harm: Mapped[float] = mapped_column(Float, nullable=False)
    final_gain: Mapped[float] = mapped_column(Float, nullable=False)
    test_overall_gain: Mapped[float] = mapped_column(Float, nullable=False)
    test_weak_group_gain: Mapped[float] = mapped_column(Float, nullable=False)
    attempts_count: Mapped[int] = mapped_column(Integer, nullable=False)
    time_sec: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class ChooserVersion(Base):
    __tablename__ = "chooser_versions"

    id: Mapped[int] = mapped_column(PKBigInt, primary_key=True, autoincrement=True)
    algorithm: Mapped[str] = mapped_column(
        Enum("linucb", "thompson_sampling", name="chooser_algo_enum", native_enum=False),
        nullable=False,
    )
    train_filter_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    weights_path: Mapped[str] = mapped_column(String(512), nullable=False)
    eval_metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    trained_on_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    __table_args__ = (
        Index("idx_chat_run", "run_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(PKBigInt, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(
        PKBigInt, ForeignKey("runs.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[str] = mapped_column(
        Enum("user", "assistant", "system", name="chat_role_enum", native_enum=False),
        nullable=False,
    )
    provider: Mapped[str | None] = mapped_column(String(32), nullable=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    numbers_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class Approval(Base):
    __tablename__ = "approvals"

    id: Mapped[int] = mapped_column(PKBigInt, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(
        PKBigInt, ForeignKey("runs.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    decision: Mapped[str] = mapped_column(
        Enum("approved", "rejected", name="approval_decision_enum", native_enum=False),
        nullable=False,
    )
    reviewer: Mapped[str] = mapped_column(String(64), nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    decided_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class AuditLog(Base):
    __tablename__ = "audit_log"
    __table_args__ = (
        Index("idx_audit_entity", "entity_type", "entity_id"),
        Index("idx_audit_created", "created_at"),
    )

    id: Mapped[int] = mapped_column(PKBigInt, primary_key=True, autoincrement=True)
    actor: Mapped[str] = mapped_column(String(64), nullable=False)
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(32), nullable=False)
    entity_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    details_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
