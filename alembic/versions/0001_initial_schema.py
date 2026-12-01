"""Initial ModelMedic (RECLAIM) schema: 10 tables for MySQL 8 and SQLite.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-01
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

PK_BIGINT = sa.BigInteger().with_variant(sa.Integer, "sqlite")


def upgrade() -> None:
    op.create_table(
        "datasets",
        sa.Column("id", PK_BIGINT, primary_key=True, autoincrement=True),
        sa.Column("name", sa.String(128), nullable=False, unique=True),
        sa.Column(
            "source",
            sa.Enum("upload", "openml", "uci", "sklearn", name="dataset_source_enum", native_enum=False),
            nullable=False,
        ),
        sa.Column("parquet_path", sa.String(512), nullable=False),
        sa.Column("row_count", sa.BigInteger(), nullable=False),
        sa.Column("col_count", sa.Integer(), nullable=False),
        sa.Column("settings_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "models",
        sa.Column("id", PK_BIGINT, primary_key=True, autoincrement=True),
        sa.Column("dataset_id", PK_BIGINT, sa.ForeignKey("datasets.id"), nullable=True),
        sa.Column("name", sa.String(128), nullable=False),
        sa.Column(
            "model_family",
            sa.Enum(
                "sklearn", "xgboost", "lightgbm", "catboost", "mlp", "onnx",
                name="model_family_enum", native_enum=False,
            ),
            nullable=False,
        ),
        sa.Column(
            "adapter_level",
            sa.Enum("black_box", "refittable", name="adapter_level_enum", native_enum=False),
            nullable=False,
        ),
        sa.Column(
            "task_type",
            sa.Enum("classification", "regression", name="task_type_enum", native_enum=False),
            nullable=False,
        ),
        sa.Column("artifact_path", sa.String(512), nullable=False),
        sa.Column("preprocessor_path", sa.String(512), nullable=True),
        sa.Column("library_versions_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("idx_models_dataset_created", "models", ["dataset_id", "created_at"])

    op.create_table(
        "scenarios",
        sa.Column("id", PK_BIGINT, primary_key=True, autoincrement=True),
        sa.Column("dataset_id", PK_BIGINT, sa.ForeignKey("datasets.id"), nullable=False),
        sa.Column("model_id", PK_BIGINT, sa.ForeignKey("models.id"), nullable=False),
        sa.Column(
            "failure_type",
            sa.Enum(
                "subgroup_drop", "noisy_labels", "data_shift",
                "calibration", "missing_data", "shortcut",
                name="failure_type_enum", native_enum=False,
            ),
            nullable=False,
        ),
        sa.Column("severity", sa.Numeric(4, 3), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("dataset_rows", sa.BigInteger(), nullable=False),
        sa.Column("ground_truth_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "dataset_id", "model_id", "failure_type", "severity", "seed", name="uq_scenario"
        ),
    )
    op.create_index("idx_scenarios_filter", "scenarios", ["failure_type", "dataset_id", "model_id"])
    op.create_index("idx_scenarios_dataset_created", "scenarios", ["dataset_id", "created_at"])

    op.create_table(
        "runs",
        sa.Column("id", PK_BIGINT, primary_key=True, autoincrement=True),
        sa.Column("dataset_id", PK_BIGINT, sa.ForeignKey("datasets.id"), nullable=False),
        sa.Column("model_id", PK_BIGINT, sa.ForeignKey("models.id"), nullable=False),
        sa.Column("scenario_id", PK_BIGINT, sa.ForeignKey("scenarios.id"), nullable=True),
        sa.Column(
            "topology",
            sa.Enum("plain_loop", "sequential_6", "parallel_critic", name="topology_enum", native_enum=False),
            nullable=False,
        ),
        sa.Column(
            "status",
            sa.Enum(
                "queued", "running", "awaiting_approval", "completed", "no_safe_repair", "failed",
                name="run_status_enum", native_enum=False,
            ),
            nullable=False,
        ),
        sa.Column("original_metrics_json", sa.JSON(), nullable=True),
        sa.Column("final_metrics_json", sa.JSON(), nullable=True),
        sa.Column("accepted_repair", sa.String(64), nullable=True),
        sa.Column("mlflow_run_id", sa.String(64), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("idx_runs_status_created", "runs", ["status", "created_at"])
    op.create_index("idx_runs_dataset_created", "runs", ["dataset_id", "created_at"])

    op.create_table(
        "steps",
        sa.Column("id", PK_BIGINT, primary_key=True, autoincrement=True),
        sa.Column("run_id", PK_BIGINT, sa.ForeignKey("runs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("seq_no", sa.Integer(), nullable=False),
        sa.Column("agent_name", sa.String(32), nullable=False),
        sa.Column("event_type", sa.String(48), nullable=False),
        sa.Column("status_text", sa.String(255), nullable=False),
        sa.Column("payload_json", sa.JSON(), nullable=False),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("run_id", "seq_no", name="uq_run_seq"),
    )
    op.create_index("idx_steps_run_event", "steps", ["run_id", "event_type"])
    op.create_index("idx_steps_run_created", "steps", ["run_id", "created_at"])

    op.create_table(
        "benchmark_results",
        sa.Column("id", PK_BIGINT, primary_key=True, autoincrement=True),
        sa.Column("scenario_id", PK_BIGINT, sa.ForeignKey("scenarios.id"), nullable=False),
        sa.Column("action", sa.String(64), nullable=False),
        sa.Column("model_family", sa.String(32), nullable=False),
        sa.Column("dataset_id", sa.BigInteger(), nullable=False),
        sa.Column("context_json", sa.JSON(), nullable=False),
        sa.Column("metrics_before_json", sa.JSON(), nullable=False),
        sa.Column("metrics_after_json", sa.JSON(), nullable=False),
        sa.Column("problem_gain", sa.Float(), nullable=False),
        sa.Column("harm_elsewhere", sa.Float(), nullable=False),
        sa.Column("duration_sec", sa.Float(), nullable=False),
        sa.Column("reward", sa.Float(), nullable=False),
        sa.Column("accepted", sa.Boolean(), nullable=False),
        sa.Column("reject_reason", sa.String(255), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("scenario_id", "action", name="uq_scenario_action"),
    )
    op.create_index("idx_bench_chooser_read", "benchmark_results", ["dataset_id", "model_family", "action"])
    op.create_index("idx_bench_scenario", "benchmark_results", ["scenario_id"])

    op.create_table(
        "chooser_versions",
        sa.Column("id", PK_BIGINT, primary_key=True, autoincrement=True),
        sa.Column(
            "algorithm",
            sa.Enum("linucb", "thompson_sampling", name="chooser_algo_enum", native_enum=False),
            nullable=False,
        ),
        sa.Column("train_filter_json", sa.JSON(), nullable=False),
        sa.Column("weights_path", sa.String(512), nullable=False),
        sa.Column("eval_metrics_json", sa.JSON(), nullable=False),
        sa.Column("trained_on_rows", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "chat_messages",
        sa.Column("id", PK_BIGINT, primary_key=True, autoincrement=True),
        sa.Column("run_id", PK_BIGINT, sa.ForeignKey("runs.id", ondelete="CASCADE"), nullable=False),
        sa.Column(
            "role",
            sa.Enum("user", "assistant", "system", name="chat_role_enum", native_enum=False),
            nullable=False,
        ),
        sa.Column("provider", sa.String(32), nullable=True),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("numbers_verified", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("idx_chat_run", "chat_messages", ["run_id", "created_at"])

    op.create_table(
        "approvals",
        sa.Column("id", PK_BIGINT, primary_key=True, autoincrement=True),
        sa.Column(
            "run_id", PK_BIGINT, sa.ForeignKey("runs.id", ondelete="CASCADE"), nullable=False, unique=True
        ),
        sa.Column(
            "decision",
            sa.Enum("approved", "rejected", name="approval_decision_enum", native_enum=False),
            nullable=False,
        ),
        sa.Column("reviewer", sa.String(64), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "audit_log",
        sa.Column("id", PK_BIGINT, primary_key=True, autoincrement=True),
        sa.Column("actor", sa.String(64), nullable=False),
        sa.Column("action", sa.String(64), nullable=False),
        sa.Column("entity_type", sa.String(32), nullable=False),
        sa.Column("entity_id", sa.BigInteger(), nullable=True),
        sa.Column("details_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("idx_audit_entity", "audit_log", ["entity_type", "entity_id"])
    op.create_index("idx_audit_created", "audit_log", ["created_at"])


def downgrade() -> None:
    op.drop_table("audit_log")
    op.drop_table("approvals")
    op.drop_table("chat_messages")
    op.drop_table("chooser_versions")
    op.drop_table("benchmark_results")
    op.drop_table("steps")
    op.drop_table("runs")
    op.drop_table("scenarios")
    op.drop_table("models")
    op.drop_table("datasets")
